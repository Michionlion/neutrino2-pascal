// Windows only. Each event goes to a new hidden console with one process.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "console_stop.h"
#include <cstdio>
#include <string>

static std::atomic<bool> requested{false}, returned{false};
static constexpr int Drained = 42;

static BOOL WINAPI observe(DWORD event) {
    const BOOL handled = console_stop<requested>(event);
    returned = true;
    return handled;
}

static int simulate_listener(const std::string& mode) {
    DWORD pid = 0;
    if (GetConsoleProcessList(&pid, 1) != 1 || pid != GetCurrentProcessId()) return 10;
    HWND window = GetConsoleWindow();
    wchar_t cls[64] = {};
    if (!window || IsWindowVisible(window) || !GetClassNameW(window, cls, 64) ||
        std::wstring(cls) != L"ConsoleWindowClass") return 11;
    if (!SetConsoleCtrlHandler(nullptr, FALSE) || !SetConsoleCtrlHandler(observe, TRUE)) return 12;
    if (mode == "close") {
        if (!PostMessageW(window, WM_CLOSE, 0, 0)) return 13;
    } else if (mode == "break" || mode == "ctrl-c") {
        if (!GenerateConsoleCtrlEvent(mode == "break" ? CTRL_BREAK_EVENT : CTRL_C_EVENT, 0)) return 14;
    } else return 15;

    for (int i = 0; i < 300 && !requested; ++i) Sleep(10);
    if (!requested) return 16;
    Sleep(200);    // stand in for the listener poll, joins and final cache saves
    if (returned != (mode != "close")) return 17;
    if (console_stop<requested>(CTRL_C_EVENT)) return 18;  // second interrupt
    return Drained;
}

int main(int argc, char** argv) {
    if (argc == 2) return simulate_listener(argv[1]);
    wchar_t exe[MAX_PATH];
    const DWORD len = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    if (!len || len >= MAX_PATH) return 1;
    for (auto mode : { L"ctrl-c", L"break", L"close" }) {
        STARTUPINFOW si = {};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        PROCESS_INFORMATION pi = {};
        std::wstring cmd = L"\"" + std::wstring(exe) + L"\" " + mode;
        if (!CreateProcessW(exe, cmd.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE,
                            nullptr, nullptr, &si, &pi)) return 2;
        CloseHandle(pi.hThread);
        DWORD code = 0;
        if (WaitForSingleObject(pi.hProcess, 8000) != WAIT_OBJECT_0) {
            TerminateProcess(pi.hProcess, 19);
            WaitForSingleObject(pi.hProcess, 1000);
        }
        GetExitCodeProcess(pi.hProcess, &code);
        CloseHandle(pi.hProcess);
        if (code != Drained) {
            fprintf(stderr, "FAIL %ls, child exit 0x%08lx (11 requires a hidden native console)\n", mode, code);
            return 3;
        }
        printf("PASS %ls, listener drained\n", mode);
    }
}
