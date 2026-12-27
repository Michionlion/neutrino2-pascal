#pragma once
#ifdef _WIN32
#include <windows.h>
#include <atomic>

// Multi-slot servers save live caches on the listener thread. Unlike Ctrl+C
// and Break, returning from a close handler lets Windows terminate the process
// immediately. Keep that handler alive until main exits or Windows enforces
// its shutdown timeout. A second interrupt still selects the default handler.
template<std::atomic<bool>& requested>
BOOL WINAPI console_stop(DWORD event) {
    if (requested.exchange(true)) return FALSE;
    if (event == CTRL_CLOSE_EVENT || event == CTRL_LOGOFF_EVENT || event == CTRL_SHUTDOWN_EVENT)
        Sleep(INFINITE);
    return TRUE;
}
#endif
