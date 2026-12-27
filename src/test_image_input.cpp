// Unit tests for picture input (src/image_input.h).
// g++ -std=c++20 -O2 -Wall -Isrc -fsanitize=address,undefined src/test_image_input.cpp -o build/test_image_input
#include "image_input.h"
#include <cstdio>
#include <cstdlib>
#include <random>

static int failures = 0;
static void check(bool ok, const std::string& what) { if (!ok) { ++failures; printf("FAIL %s\n", what.c_str()); } }

// The same 60 x 45 picture in every format: red = 4x, green = 5y, blue = 255 - 2(x + y), and alpha 100 from x = 40 on where the format has alpha.
static const char* PNG =   // 141 bytes
    "iVBORw0KGgoAAAANSUhEUgAAADwAAAAtCAYAAADydghMAAAAVElEQVR42u3PsQkAIBAEwRO0VPvv4LUGwUBwgk0XpiVr9VQebt79jUryT8DAwMDAwMDAwMDAwMDAwMDAwMDAwMDAwMDA"
    "wMDAwMDAwMDAwMDAwMAHbe6te13R2wKgAAAAAElFTkSuQmCC";
static const char* JPEG =   // 955 bytes
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAUDBAQEAwUEBAQFBQUGBwwIBwcHBw8LCwkMEQ8SEhEPERETFhwXExQaFRERGCEYGh0dHx8fExciJCIeJBweHx7/2wBDAQUFBQcGBw4ICA4e"
    "FBEUHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh4eHh7/wAARCAAtADwDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL"
    "/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1"
    "dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQF"
    "BgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVm"
    "Z2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD51hs/arsN"
    "n7VrQ2ftVyGz9q/pjGZn5ng5fjttTJhs/arkNn7Vrw2ftVyGz9q+UxmZ+Z9vl+O21MmGz9quQ2ftWvDZ+1XIbP2r5TGZn5n2+X47bUyYbP2q0tnx0rYhs/ara2fy9K+WxWZ67n22Cx3u"
    "7nGw2ftVyGz9q1obP2q7DZ+1fd4zM/M/inL8dtqZENn7Vdhs/ataGz9quQ2ftXymMzPzPuMvx22pkw2ftV2Gz9q1obP2q5DZ+1fKYzM/M+3y/HbamTDZ+1Wls+OlbMNn7VaWz+XpXy2K"
    "zPXc+1wWO93c42Gz9quQ2ftWnDAlXYbdK+9xmYs/ivL8a9DMhs/arkNn7Vpw26VchgSvlMZmLPt8vxr0MyGz9quw2ftWnDAlXIbdK+UxmYs+4y/GPQzIbP2q2tn8vStWKBKtLAmK+WxW"
    "Yu59rgsY+U//2Q==";
static const char* WEBP_LOSSLESS =   // 74 bytes
    "UklGRkIAAABXRUJQVlA4TDYAAAAvOwALELmM6H8shASE/5tFyYLyR/8nQPoDBW3bMOkZf9rTAEwEkrZ429//KZsAwF3luc3BOwk=";
static const char* WEBP =   // 238 bytes
    "UklGRuYAAABXRUJQVlA4INoAAADwBwCdASo8AC0APmEkj0WkIiyrtVv9+ZAMCWwzgX//WDE8mAQHMCjyL8jeX63LMUQSs3bDBhv2NHAs8RR/qxvy+J0/fHRT+gAA/vYj6t+fxhf/+m1e"
    "S6qD87f/hS492Aa2b1C/Et+lzWzJGnG9jeci/iZ9hp5LJgbbitIf2I7nTyE/bTPwmz6QTzCRPbHvnWfLGbnNzQyTZoNmmqH/V/f96Mz/+msqX2/rya6Wcgu60aJvg2n28dIHCJeFbC1t"
    "kpzpsYz+ziUeZbFtorR51V1gieq1i8e5wTAAAA==";
static const char* GIF =   // 760 bytes
    "R0lGODdhPAAtAIQAAM7NRs6vUpDNZZCvcc6UXc54aJCUfJB4h1TNg1SvjxrNoBqvrFSUmlR4pRqUtxp4ws5adM48gJBak5A8n84hi84IlZAhqpAItFRasVQ8vRpazho82lQhyFQI0hoh"
    "5RoI7ywAAAAAPAAtAEAI/wA/CBxIsGCHgwgTJrzAsKHDhxcqSJxIsaKHixgzZuTAsaPHjxZCihxJkoLJkyhTUtDAsqXLlxhiypw5U4LNmzhzSoDAs6fPnw+CCh06tIHRo0iTHljKtKnT"
    "AlCjSp1awIHVq1cXaNXKoKvXrwnChjVAtqzZAWjREljLtm2At3AVyJ1Lly6Cu3jz6hXAt6/fvwACCx5MGEDBgRo9KET4kSNEhiRDVqSoksKGy5gzZ87AubPnzxNCix5NOoLp06hTR3jJ"
    "uiXN1zV1yt75s3bPqlhz5/7Km7fZ38ANtB1OfKvx41rFKl8uNq3z52nhSp8uva71uXqz4/3LHXDh74EPi///sLj8wcfoJ6ufmLi9h8bwOUaeH7KyfQoXNeu/zOGzf84hkSZgaCepZuB+"
    "+/2n4IAMGuggBK21BtuEs8lm24UQEKVhUUl1aJRTID5F1YgFbKihAx522FWIIJJFIlVr6SajA73V2FVwOBKnI1vI9bgAc0CGBd2QaFFnJFw9XgekdggM2Z0AR4J33XVMavdkd+CBN95h"
    "5pWH3mPrrbelQV0q9CVEYarnXnvxNXYBfZFVcJ9Ka2rUZmNwRjYnne5pdudneZI2p2oI6qfgfwwO6KCDhWp2qH+JCrjogfq19t+EA872oG0RsjYhbBXqhCGnnbr06Wuh5jRqba1tOKGH"
    "s4V9eCGJJmqYoocshvjiiLUSdWuHuYK4K1VEzYhiUjYy0CKOMO5IgLG7JesbjsA5qyO0WEk7LbVmWUucVT4ex0CQy5FF5HNsHTlduMeRy9y50KlrJLvGubscvM/JOx0AU1JZZV5XYpkl"
    "Yf3W9e9eAfs1cGEF23Xwdgn3tTBhAQEAOw==";

static std::string url(const char* b64) { return std::string("data:image/x;base64,") + b64; }
static image::Picture load(const std::string& u, int most = 1024) { auto p = image::Picture::from_url(u, most); p.decode(); return p; }
static std::string error_of(const std::string& u) { try { load(u); } catch (const image::Error& e) { return e.what(); } return ""; }
static std::string b64(const std::string& s) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < s.size(); i += 3) {
        uint32_t v = 0;
        for (size_t k = 0; k < 3; ++k) v = v << 8 | (i + k < s.size() ? (uint8_t)s[i + k] : 0);
        for (size_t k = 0; k < 4; ++k) o += i + k > s.size() ? '=' : t[v >> (18 - 6 * k) & 63];
    }
    return o;
}

static void formats() {
    struct { const char* name; const char* data; bool alpha; int off; } files[] = {
        { "PNG", PNG, true, 0 }, { "lossless WebP", WEBP_LOSSLESS, true, 0 }, { "JPEG", JPEG, false, 8 }, { "WebP", WEBP, false, 12 }, { "GIF", GIF, false, 40 } };
    for (const auto& f : files) {
        const auto p = load(url(f.data));
        check(p.width == 60 && p.height == 45 && p.cols() == 2 && p.lines() == 2 && p.tokens() == 4 && p.rgb.size() == 60 * 45 * 3, std::string(f.name) + " size");
        int off = 0;
        for (int y = 0; y < 45; ++y) for (int x = 0; x < 60; ++x) {
            const int want[3] = { 4 * x, 5 * y, 255 - 2 * (x + y) }, board = (x / 8 + y / 8) % 2 ? 153 : 204, a = f.alpha && x >= 40 ? 100 : 255;
            for (int c = 0; c < 3; ++c) off = std::max(off, std::abs(p.rgb[(size_t)(y * 60 + x) * 3 + (size_t)c] - (want[c] * a + board * (255 - a) + 127) / 255));
        }
        check(off <= f.off, std::string(f.name) + " pixels are off by " + std::to_string(off));
    }
}

static void sizes() {
    std::mt19937 rng(1);
    for (int i = 0; i < 3000; ++i) {
        // from_url reads a PNG up to the start of its pixels
        auto side = [&] { return 1 + (int)(std::exp(std::uniform_real_distribution<double>(0, 9)(rng))); };
        const int w = side(), h = side(), most = 1 + (int)(rng() % 2000);
        if ((int64_t)w * h > image::MAX_PIXELS) continue;
        std::string head("\x89PNG\r\n\x1a\n\0\0\0\rIHDR", 16);
        for (int v : { w, h }) for (int s = 24; s >= 0; s -= 8) head += (char)(v >> s);
        head += std::string("\x08\x02\0\0\0\0\0\0\0\0\0\0\0IDAT", 17);
        const auto p = image::Picture::from_url(url(b64(head).c_str()), most);
        const std::string what = std::to_string(w) + " x " + std::to_string(h) + " in " + std::to_string(most) + " tokens: " + std::to_string(p.width) + " x " + std::to_string(p.height);
        check(p.tokens() >= 1 && p.tokens() <= most && p.width <= std::min(w, 4096) && p.height <= std::min(h, 4096), what);
        const bool fits = w <= 4096 && h <= 4096 && ((w + 39) / 40) * ((h + 39) / 40) <= most;
        check(!fits || (p.width == w && p.height == h), what + " (needed no scaling)");
        if (p.width > 50 && p.height > 50) check(std::abs(std::log((double)p.width / p.height * h / w)) < 0.03, what + " (shape)");
    }
}

static void scaling() {
    const int w = 500, h = 300, nw = 123, nh = 77;
    std::vector<uint8_t> flat((size_t)w * h * 3, 77), ramp = flat;
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) ramp[(size_t)(y * w + x) * 3 + (size_t)c] = (uint8_t)(c == 0 ? x / 2 : c == 1 ? y / 2 : (x + y) % 2 * 255);
    for (uint8_t v : image::shrink(flat, w, h, nw, nh)) if (v != 77) { check(false, "a flat picture stays flat"); break; }
    const auto out = image::shrink(ramp, w, h, nw, nh);
    int off = 0;
    for (int y = 3; y < nh - 3; ++y) for (int x = 3; x < nw - 3; ++x) {
        const uint8_t* p = &out[(size_t)(y * nw + x) * 3];
        off = std::max({ off, std::abs(p[0] - (int)((x + 0.5) * w / nw / 2)), std::abs(p[1] - (int)((y + 0.5) * h / nh / 2)), std::abs(p[2] - 127) });
    }
    check(off <= 2, "ramps and fine patterns are averaged, off by " + std::to_string(off));
    const auto p = load(url(PNG), 1);
    check(p.tokens() == 1 && p.width == 40 && p.height == 30 && p.rgb.size() == 40 * 30 * 3, "scaled down on decoding");
}

static void albums() {
    image::Album a, b;
    const auto png = image::Picture::from_url(url(PNG), 1024), jpeg = image::Picture::from_url(url(JPEG), 1024), small = image::Picture::from_url(url(PNG), 1);
    const uint32_t first = a.add(png).first_id, second = a.add(jpeg).first_id;
    check(a.add(png).first_id == first && a.pictures.size() == 2, "the same picture twice is kept once");
    check(b.add(png).first_id == first && b.add(jpeg).first_id == second, "the same IDs in another request");
    check(a.add(small).first_id != first, "another size has other IDs");
    const auto other = image::Picture::from_url(url(PNG), 1024, 123);
    check(other.digest != png.digest && image::Album{}.add(other).first_id != first, "another encoder has other IDs");
    check(first >= image::FIRST_ID && a.of(first + 3).digest == png.digest && a.of(second).digest == jpeg.digest, "found by ID");
    try { a.of(first + 4); check(false, "an unknown ID"); } catch (const std::logic_error&) {}
    image::Album c;     // two whose IDs would overlap
    auto x = png, y = jpeg;
    x.digest = 5ull << 32; y.digest = 6ull << 32;
    const uint32_t i = c.add(x).first_id, j = c.add(y).first_id;
    check(i == image::FIRST_ID + 5 && (j + 4 <= i || i + 4 <= j), "IDs do not overlap");
}

static void damaged() {
    check(error_of("https://example.com/a.png").find("data URL") != std::string::npos, "an address is refused");
    for (const char* bad : { "", "data:", "data:,", "data:image/png,abc", "data:image/png;base64,", "data:image/png;base64,!!", "data:image/png;base64,AAAA" })
        check(!error_of(bad).empty(), std::string("refused: ") + bad);
    check(load(url(PNG).insert(200, "\r\n ")).tokens() == 4, "line breaks in base64");
    std::mt19937 rng(7);
    int still_fine = 0, n = 0;
    for (const char* f : { PNG, JPEG, WEBP_LOSSLESS, WEBP, GIF }) {
        const std::string good = image::base64_decode(f, strlen(f));
        for (int i = 0; i < 1500; ++i, ++n) {
            std::string s = good;
            for (int k = 1 + (int)(rng() % 4); k--;) s[rng() % s.size()] = (char)rng();
            if (rng() % 3 == 0) s.resize(rng() % s.size());
            still_fine += error_of(url(b64(s).c_str())).empty();        // the sanitizers judge
        }
    }
    printf("%d damaged files read without a crash, %d of them as pictures\n", n, still_fine);
}

int main() {
    formats(); sizes(); scaling(); albums(); damaged();
    printf(failures ? "%d FAILED\n" : "all tests passed\n", failures);
    return failures != 0;
}
