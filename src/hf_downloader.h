#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winhttp.h>
#include <bcrypt.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>

// Zero-dependency Windows native WinHTTP downloader + BCrypt SHA-256 verifier
// Auto-downloads Neutrino-2 weights (~4.51 GiB) directly from HuggingFace with resume support!
namespace HfDownloader {

static constexpr const char* MODEL_URL =
    "https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-mac.weights";
static constexpr const char* MODEL_SHA256 =
    "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2";
static constexpr uint64_t MODEL_BYTES = 4841920896ULL;

static std::wstring to_wide(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n);
    return w;
}

static std::string sha256_file(const std::string& path) {
    BCRYPT_ALG_HANDLE hAlg = nullptr;
    BCRYPT_HASH_HANDLE hHash = nullptr;
    if (BCryptOpenAlgorithmProvider(&hAlg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0)
        throw std::runtime_error("BCryptOpenAlgorithmProvider failed");
    DWORD obj_len = 0, res_len = 0;
    BCryptGetProperty(hAlg, BCRYPT_OBJECT_LENGTH, (PUCHAR)&obj_len, sizeof(obj_len), &res_len, 0);
    std::vector<uint8_t> hash_obj(obj_len);
    if (BCryptCreateHash(hAlg, &hHash, hash_obj.data(), obj_len, nullptr, 0, 0) != 0) {
        BCryptCloseAlgorithmProvider(hAlg, 0);
        throw std::runtime_error("BCryptCreateHash failed");
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        BCryptDestroyHash(hHash); BCryptCloseAlgorithmProvider(hAlg, 0);
        throw std::runtime_error("Cannot open file for SHA-256: " + path);
    }
    std::vector<uint8_t> buf(4 << 20);
    while (f) {
        f.read(reinterpret_cast<char*>(buf.data()), buf.size());
        std::streamsize got = f.gcount();
        if (got > 0) BCryptHashData(hHash, buf.data(), (ULONG)got, 0);
    }
    uint8_t digest[32] = {};
    BCryptFinishHash(hHash, digest, 32, 0);
    BCryptDestroyHash(hHash);
    BCryptCloseAlgorithmProvider(hAlg, 0);
    char hex[65] = {};
    for (int i = 0; i < 32; ++i) snprintf(hex + i * 2, 3, "%02x", digest[i]);
    return std::string(hex);
}

static void download_file(const std::string& url, const std::string& dest_path, uint64_t expected_size = 0) {
    std::string part_path = dest_path + ".part";
    uint64_t existing = 0;
    {
        std::ifstream fi(part_path, std::ios::binary | std::ios::ate);
        if (fi) existing = (uint64_t)fi.tellg();
    }

    std::wstring wurl = to_wide(url);
    URL_COMPONENTS uc = {};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256] = {}, path_buf[2048] = {};
    uc.lpszHostName = host; uc.dwHostNameLength = 256;
    uc.lpszUrlPath = path_buf; uc.dwUrlPathLength = 2048;
    if (!WinHttpCrackUrl(wurl.c_str(), 0, 0, &uc))
        throw std::runtime_error("Invalid URL: " + url);

    HINTERNET hSession = WinHttpOpen(L"Neutrino2-Pascal/1.0",
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) throw std::runtime_error("WinHttpOpen failed");
    WinHttpSetTimeouts(hSession, 15000, 30000, 30000, 60000);

    HINTERNET hConnect = WinHttpConnect(hSession, uc.lpszHostName, uc.nPort, 0);
    if (!hConnect) { WinHttpCloseHandle(hSession); throw std::runtime_error("WinHttpConnect failed"); }

    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hReq = WinHttpOpenRequest(hConnect, L"GET", uc.lpszUrlPath, nullptr,
        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hReq) {
        WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        throw std::runtime_error("WinHttpOpenRequest failed");
    }

    if (existing > 0) {
        wchar_t hdr[128];
        swprintf(hdr, 128, L"Range: bytes=%llu-\r\n", (unsigned long long)existing);
        WinHttpAddRequestHeaders(hReq, hdr, (DWORD)-1, WINHTTP_ADDREQ_FLAG_ADD);
    }

    if (!WinHttpSendRequest(hReq, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(hReq, nullptr)) {
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        throw std::runtime_error("HTTP request failed while downloading weights.");
    }

    DWORD status = 0, slen = sizeof(status);
    WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &slen, WINHTTP_NO_HEADER_INDEX);
    if (status != 200 && status != 206) {
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        throw std::runtime_error("HTTP status " + std::to_string(status) + " downloading weights.");
    }
    if (status == 200) existing = 0; // Server ignored Range -> start fresh

    wchar_t cl_buf[64] = {};
    DWORD cl_len = sizeof(cl_buf);
    uint64_t total_size = expected_size;
    if (WinHttpQueryHeaders(hReq, WINHTTP_QUERY_CONTENT_LENGTH, nullptr, cl_buf, &cl_len, nullptr)) {
        uint64_t rem = _wcstoui64(cl_buf, nullptr, 10);
        if (rem > 0) total_size = existing + rem;
    }

    std::ofstream fo(part_path, std::ios::binary | (existing > 0 ? std::ios::app : std::ios::trunc));
    if (!fo) {
        WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
        throw std::runtime_error("Cannot open output file: " + part_path);
    }

    printf("[download] %s -> %s (%.2f GiB)%s\n",
           url.c_str(), dest_path.c_str(), total_size / 1073741824.0,
           existing > 0 ? " [resuming]" : "");
    std::vector<char> chunk(1 << 20);
    uint64_t written = existing;
    uint64_t session_bytes = 0;
    auto t_start = std::chrono::steady_clock::now();
    auto t_last = t_start;

    for (;;) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hReq, &avail)) break;
        if (avail == 0) break;
        DWORD to_read = (avail < chunk.size()) ? avail : (DWORD)chunk.size();
        DWORD got = 0;
        if (!WinHttpReadData(hReq, chunk.data(), to_read, &got) || got == 0) break;
        fo.write(chunk.data(), got);
        written += got;
        session_bytes += got;
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - t_last).count() >= 0.4) {
            double dt = std::chrono::duration<double>(now - t_start).count();
            double mbs = (dt > 0.05) ? (session_bytes / 1048576.0 / dt) : 0.0;
            double pct = (total_size > 0) ? (100.0 * written / total_size) : 0.0;
            double eta = (mbs > 0.1 && total_size > written) ? ((total_size - written) / 1048576.0 / mbs) : 0.0;
            printf("\r  %.1f%%  (%.2f / %.2f GiB)  %.1f MB/s  ETA %.0fs   ",
                   pct, written / 1073741824.0, total_size / 1073741824.0, mbs, eta);
            fflush(stdout);
            t_last = now;
        }
    }
    fo.close();
    WinHttpCloseHandle(hReq); WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession);
    printf("\r  100.0%% (%.2f GiB) — Download complete!                         \n", written / 1073741824.0);

    if (expected_size > 0 && written != expected_size) {
        throw std::runtime_error("Incomplete download (" + std::to_string(written) + " / " + std::to_string(expected_size) + " bytes). Re-run to resume.");
    }
    if (!MoveFileExA(part_path.c_str(), dest_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        throw std::runtime_error("Failed to rename downloaded file to " + dest_path);
    }
}

} // namespace HfDownloader
