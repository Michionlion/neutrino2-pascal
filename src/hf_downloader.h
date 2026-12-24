#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winhttp.h>
#include <bcrypt.h>
#else
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>

// Zero-dependency cross-platform HuggingFace downloader + SHA-256 verifier
// Windows: native WinHTTP + BCrypt | Linux: resumable curl (execvp) + built-in SHA-256
namespace HfDownloader {

static constexpr const char* MODEL_URL =
    "https://huggingface.co/FermionResearch/Neutrino-2/resolve/main/neutrino-2-mac.weights";
static constexpr const char* MODEL_SHA256 =
    "08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2";
static constexpr uint64_t MODEL_BYTES = 4841920896ULL;

#ifdef _WIN32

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
    if (status == 200) existing = 0;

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

#else

// Built-in standalone SHA-256 (FIPS 180-4, zero external OpenSSL dependency on Linux!)
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64] = {};
    size_t blen = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t* p) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)p[i*4] << 24) | ((uint32_t)p[i*4+1] << 16)
                 | ((uint32_t)p[i*4+2] << 8) | (uint32_t)p[i*4+3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }

    void update(const uint8_t* data, size_t len) {
        total_bits += (uint64_t)len * 8ULL;
        size_t i = 0;
        if (blen > 0) {
            while (i < len && blen < 64) buf[blen++] = data[i++];
            if (blen == 64) { compress(buf); blen = 0; }
        }
        while (i + 64 <= len) { compress(data + i); i += 64; }
        while (i < len) buf[blen++] = data[i++];
    }

    std::string final_hex() {
        buf[blen++] = 0x80;
        if (blen > 56) {
            while (blen < 64) buf[blen++] = 0;
            compress(buf);
            blen = 0;
        }
        while (blen < 56) buf[blen++] = 0;
        for (int i = 7; i >= 0; --i) buf[blen++] = (uint8_t)((total_bits >> (i * 8)) & 0xFFu);
        compress(buf);
        char hex[65] = {};
        for (int i = 0; i < 8; ++i) snprintf(hex + i * 8, 9, "%08x", h[i]);
        return std::string(hex);
    }
};

static std::string sha256_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file for SHA-256: " + path);
    Sha256 sha;
    std::vector<uint8_t> buf(4 << 20);
    while (f) {
        f.read(reinterpret_cast<char*>(buf.data()), buf.size());
        std::streamsize got = f.gcount();
        if (got > 0) sha.update(buf.data(), (size_t)got);
    }
    return sha.final_hex();
}

static void download_file(const std::string& url, const std::string& dest_path, uint64_t expected_size = 0) {
    std::string part_path = dest_path + ".part";
    printf("[download] %s -> %s (%.2f GiB)\n",
           url.c_str(), dest_path.c_str(), expected_size / 1073741824.0);
    fflush(stdout);

    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork() failed while launching curl.");
    if (pid == 0) {
        const char* argv[] = {
            "curl", "-L", "-C", "-", "--fail", "--progress-bar",
            "-o", part_path.c_str(), url.c_str(), nullptr
        };
        execvp("curl", const_cast<char* const*>(argv));
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("curl download failed (ensure curl is installed and re-run to resume).");
    }

    std::ifstream fi(part_path, std::ios::binary | std::ios::ate);
    uint64_t written = fi ? (uint64_t)fi.tellg() : 0;
    fi.close();
    if (expected_size > 0 && written != expected_size) {
        throw std::runtime_error("Incomplete download (" + std::to_string(written) + " / " + std::to_string(expected_size) + " bytes). Re-run to resume.");
    }
    if (rename(part_path.c_str(), dest_path.c_str()) != 0) {
        throw std::runtime_error("Failed to rename downloaded file to " + dest_path);
    }
}

#endif

} // namespace HfDownloader
