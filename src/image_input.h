#pragma once
// Pictures in requests: from a base64 data URL to pixels, sizes and token IDs. The encoder (n2_vision.h) turns the pixels into embeddings.
//
// The encoder sees a picture in its own size, padded to cells of 40 x 40 pixels; every cell becomes one token. Pictures of more tokens than
// the limit are scaled down. Transparent parts show the checkerboard the encoder was trained with.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "state_store.h"

namespace image {
constexpr int64_t MAX_PIXELS = 32 << 20;

// A small file can claim or unpack to any size. A picture of MAX_PIXELS with 4 x 16 bits each still fits.
static inline bool allowed(size_t n) { return n <= (size_t)MAX_PIXELS * 8 + (16u << 20); }
static inline void* limited_malloc(size_t n) { return allowed(n) ? malloc(n) : nullptr; }
static inline void* limited_realloc(void* p, size_t n) { return allowed(n) ? realloc(p, n) : nullptr; }
}

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wreturn-local-addr"      // the GIF reader marks its end with the address of its own state
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#define STBI_ASSERT(x) ((void)0)
#define STBI_MALLOC(n) image::limited_malloc(n)
#define STBI_REALLOC(p, n) image::limited_realloc(p, n)
#define STBI_FREE(p) free(p)
#include "third_party/stb_image.h"
#define SIMPLEWEBP_IMPLEMENTATION
#define SIMPLEWEBP_DISABLE_STDIO
#include "third_party/simplewebp.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace image {

struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

constexpr int CELL = 40;                                // pixels per token, each way
constexpr int MAX_SIDE = 4096;                          // the encoder's limit
constexpr uint32_t FIRST_ID = 0x80000000u;              // token IDs from here on stand for pieces of pictures

static inline std::string base64_decode(const char* p, size_t n) {
    std::string out;
    out.reserve(n / 4 * 3);
    uint32_t acc = 0;
    int bits = 0;
    size_t i = 0;
    for (; i < n && p[i] != '='; ++i) {
        const char c = p[i];
        int v;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
        else if (c >= '0' && c <= '9') v = c - '0' + 52;
        else if (c == '+' || c == '-') v = 62;
        else if (c == '/' || c == '_') v = 63;
        else if (c == '\n' || c == '\r' || c == ' ') continue;
        else throw Error("the picture is not valid base64");
        acc = acc << 6 | (uint32_t)v;
        if ((bits += 6) >= 8) out.push_back((char)(acc >> (bits -= 8)));
    }
    return out;
}

// Scale down like PIL's resize(BICUBIC): each result is a weighted mean of all the pixels it covers.
static inline std::vector<uint8_t> shrink(const std::vector<uint8_t>& src, int w, int h, int nw, int nh) {
    auto pass = [](const uint8_t* in, int lines, int from, int to, int step, int line_step, uint8_t* out, int out_step, int out_line_step) {
        const double scale = std::max(1.0, (double)from / to), ratio = (double)from / to, reach = 2.0 * scale;
        std::vector<float> weight;
        for (int x = 0; x < to; ++x) {
            const double center = (x + 0.5) * ratio;
            const int a = std::max(0, (int)(center - reach + 0.5)), b = std::min(from, (int)(center + reach + 0.5));
            weight.resize((size_t)(b - a));
            double total = 0;
            for (int i = a; i < b; ++i) {
                const double t = std::abs((i + 0.5 - center) / scale);
                const double v = t < 1 ? (1.5 * t - 2.5) * t * t + 1 : t < 2 ? ((-0.5 * t + 2.5) * t - 4) * t + 2 : 0;
                weight[(size_t)(i - a)] = (float)v;
                total += v;
            }
            for (float& v : weight) v = (float)(v / total);
            for (int l = 0; l < lines; ++l) {
                float sum[3] = { 0.5f, 0.5f, 0.5f };
                const uint8_t* s = in + (size_t)l * line_step + (size_t)a * step;
                for (float v : weight) { for (int c = 0; c < 3; ++c) sum[c] += v * s[c]; s += step; }
                uint8_t* o = out + (size_t)l * out_line_step + (size_t)x * out_step;
                for (int c = 0; c < 3; ++c) o[c] = (uint8_t)std::clamp(sum[c], 0.0f, 255.0f);
            }
        }
    };
    std::vector<uint8_t> wide((size_t)nw * h * 3), out((size_t)nw * nh * 3);
    pass(src.data(), h, w, nw, 3, w * 3, wide.data(), 3, nw * 3);
    pass(wide.data(), nw, h, nh, nw * 3, 3, out.data(), nw * 3, 3);
    return out;
}

struct Picture {
    std::string file;               // the picture as it was sent (PNG, JPEG, GIF or WebP)
    uint64_t digest = 0;            // of the file and the limit: the same digest gives the same embeddings
    int file_w = 0, file_h = 0;     // size in the file
    int width = 0, height = 0;      // size the encoder sees, before padding
    uint32_t first_id = 0;          // its tokens are first_id .. first_id + tokens() - 1, row by row
    std::vector<uint8_t> rgb;       // [height, width, 3], once decoded
    std::vector<float> embeddings;  // [tokens(), width of the model], once encoded

    int cols() const { return (width + CELL - 1) / CELL; }
    int lines() const { return (height + CELL - 1) / CELL; }
    int tokens() const { return cols() * lines(); }
    bool has(uint32_t id) const { return id >= first_id && id - first_id < (uint32_t)tokens(); }
    const float* embedding(uint32_t id, int width_of_model) const { return &embeddings.at((size_t)(id - first_id) * (size_t)width_of_model); }

    // Reads the sizes only.
    static Picture from_url(const std::string& url, int max_tokens) {
        Picture p;
        const size_t comma = url.find(',');
        if (url.compare(0, 5, "data:") != 0) throw Error("pictures must be sent as base64 data URLs; this server does not fetch addresses");
        if (comma == std::string::npos || comma < 7 || url.compare(comma - 7, 7, ";base64") != 0) throw Error("the picture's data URL is not base64");
        p.file = base64_decode(url.data() + comma + 1, url.size() - comma - 1);

        if (p.is_webp()) {
            size_t w = 0, h = 0;
            simplewebp_get_dimensions(p.open_webp().get(), &w, &h);
            p.file_w = (int)w; p.file_h = (int)h;       // at most 16384
        } else {
            int channels;
            if (!stbi_info_from_memory(p.bytes(), (int)p.file.size(), &p.file_w, &p.file_h, &channels))
                throw Error("cannot read the picture: it is not a PNG, JPEG, GIF or WebP file, or it is damaged");
        }
        if (p.file_w < 1 || p.file_h < 1) throw Error("the picture is empty");
        if ((int64_t)p.file_w * p.file_h > MAX_PIXELS)
            throw Error("the picture is too large: " + std::to_string(p.file_w) + " x " + std::to_string(p.file_h) + " pixels");

        p.width = p.file_w; p.height = p.file_h;
        double s = std::min({ 1.0, (double)MAX_SIDE / p.file_w, (double)MAX_SIDE / p.file_h, std::sqrt((double)max_tokens * CELL * CELL / p.file_w / p.file_h) });
        while (s < 1 || p.tokens() > max_tokens) {      // cells that are not full cost some more
            p.width = std::max(1, (int)(p.file_w * s)); p.height = std::max(1, (int)(p.file_h * s));
            if (p.tokens() <= max_tokens) break;
            s = std::min(s, 1.0) * 0.995;
        }

        StateStore::Hash hash;
        hash.update(p.file.data(), p.file.size());
        hash.update(&max_tokens, sizeof(max_tokens));
        p.digest = hash.finish();
        return p;
    }

    void decode() {
        if (!rgb.empty()) return;
        static std::mutex one_at_a_time;        // a large picture takes over 100 MB for a moment
        std::lock_guard<std::mutex> lock(one_at_a_time);
        const size_t n = (size_t)file_w * file_h;
        struct Free { void operator()(uint8_t* p) const { free(p); } };
        std::unique_ptr<uint8_t, Free> px;
        if (is_webp()) {
            px.reset((uint8_t*)calloc(n, 4));
            if (!px) throw std::bad_alloc();
            const auto webp = open_webp();
            if (const auto e = simplewebp_decode(webp.get(), px.get(), nullptr)) throw Error(std::string("cannot read the picture: ") + simplewebp_get_error_text(e));
        } else {
            int w, h, channels;
            px.reset(stbi_load_from_memory(bytes(), (int)file.size(), &w, &h, &channels, 4));
            if (!px) throw Error(std::string("cannot read the picture: ") + stbi_failure_reason());
            if (w != file_w || h != file_h) throw Error("the picture is damaged");
        }
        std::vector<uint8_t> out(n * 3);
        for (size_t i = 0; i < n; ++i) {
            const int x = (int)(i % (size_t)file_w), y = (int)(i / (size_t)file_w), a = px.get()[i * 4 + 3];
            const int board = (x / 8 + y / 8) % 2 ? 153 : 204;
            for (int c = 0; c < 3; ++c) out[i * 3 + c] = (uint8_t)((px.get()[i * 4 + c] * a + board * (255 - a) + 127) / 255);
        }
        px.reset();
        rgb = width == file_w && height == file_h ? std::move(out) : shrink(out, file_w, file_h, width, height);
    }

private:
    const uint8_t* bytes() const { return reinterpret_cast<const uint8_t*>(file.data()); }
    bool is_webp() const { return file.size() > 12 && file.compare(0, 4, "RIFF") == 0 && file.compare(8, 4, "WEBP") == 0; }
    struct Unload { void operator()(simplewebp* p) const { simplewebp_unload(p); } };
    std::unique_ptr<simplewebp, Unload> open_webp() const {
        static const simplewebp_allocator memory = { [](void*, size_t n) { return limited_malloc(n); }, [](void*, void* p) { free(p); }, nullptr };
        simplewebp* w = nullptr;
        if (const auto e = simplewebp_load_from_memory(const_cast<char*>(file.data()), file.size(), &memory, &w))
            throw Error(std::string("cannot read the picture: ") + simplewebp_get_error_text(e));
        return std::unique_ptr<simplewebp, Unload>(w);
    }
};

// The pictures of one request.
struct Album {
    std::vector<Picture> pictures;

    // Give the picture its token IDs and keep it. They depend on the picture and, should two overlap, on the ones before it, so the prefix cache
    // recognizes a conversation by its token IDs alone.
    const Picture& add(Picture p) {
        for (const Picture& q : pictures) if (q.digest == p.digest) return q;
        const uint32_t n = (uint32_t)p.tokens(), room = ~0u - FIRST_ID - n;
        for (uint64_t h = p.digest;; h = h * 0x9E3779B97F4A7C15u + 1) {
            p.first_id = FIRST_ID + (uint32_t)(h >> 32) % room;
            if (std::none_of(pictures.begin(), pictures.end(), [&](const Picture& q) {
                    return p.first_id < q.first_id + (uint32_t)q.tokens() && q.first_id < p.first_id + n; })) break;
        }
        pictures.push_back(std::move(p));
        return pictures.back();
    }
    Picture& of(uint32_t id) {
        for (Picture& p : pictures) if (p.has(id)) return p;
        throw std::logic_error("no picture for token " + std::to_string(id));
    }
};

}  // namespace image
