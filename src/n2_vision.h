#pragma once
// The picture encoder of Inkling-2-Mini, the model Neutrino-2 was made from: a vision transformer whose outputs take the place of token embeddings.
// https://huggingface.co/thinkingmachines/Inkling-2-Mini (Apache-2.0); tools/fetch_vision.py downloads just this part of it.
//
// It owns no VRAM. While a prompt waits, the engine's chunk buffers are idle: the encoder keeps its activations there and copies one piece of its
// 607 MiB of weights at a time from the file. The file stays in the system's file cache, which gives the memory back when something else needs it.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "cuda_drv.h"
#include "embedded_kernels.h"
#include "image_input.h"
#include "json.h"

struct VisionEncoder {
    static constexpr int WIDTH = 1024, LAYERS = 23, MLP = 4096, PLACES = 32, PATCH = 20, PATCH_IN = 3 * PATCH * PATCH, OUT_WIDTH = 2304;
    static constexpr size_t ROW = WIDTH * sizeof(float);
    static constexpr size_t ATTN_WEIGHTS = (4 * WIDTH + 7) * WIDTH * 2, MLP_WEIGHTS = (2 * MLP + 4) * WIDTH * 2 + MLP * 2;      // of one layer
    static constexpr int MERGE_PIECE = 1024;        // outputs per piece of the two large matrices at the end
    static constexpr int MIN_TILE = 64, MAX_TILE = 1024;        // rows at a time

    GpuContext& gpu;
    std::ifstream file;
    struct Tensor { uint64_t at = 0; size_t bytes = 0; };
    std::map<std::string, Tensor> tensors;
    CUfunction fn_linear = nullptr, fn_norm = nullptr, fn_rope = nullptr, fn_attention = nullptr;

    // path: a safetensors file with the model.visual.* tensors, the original checkpoint included.
    VisionEncoder(GpuContext& g, const std::string& path) : gpu(g), file(path, std::ios::binary) {
        uint64_t n = 0;
        std::string head;
        if (file.read(reinterpret_cast<char*>(&n), 8) && n < (64u << 20)) { head.resize((size_t)n); file.read(head.data(), (std::streamsize)n); }
        if (!file || !n) throw std::runtime_error("cannot read " + path + " as a safetensors file");
        const json::Value index = json::parse(head);
        file.seekg(0, std::ios::end);
        const uint64_t file_bytes = (uint64_t)file.tellg();
        auto need = [&](const std::string& name, std::vector<int> shape) {
            const std::string key = "model.visual." + name;
            const json::Value* t = index.get(key);
            const json::Value* dims = t ? t->get("shape") : nullptr;
            const json::Value* at = t ? t->get("data_offsets") : nullptr;
            size_t bytes = 2;
            for (int d : shape) bytes *= (size_t)d;
            bool ok = dims && at && at->arr.size() == 2 && dims->arr.size() == shape.size() && t->get_string("dtype") == "BF16";
            for (size_t i = 0; ok && i < shape.size(); ++i) ok = dims->arr[i].num() == shape[i];
            const uint64_t from = ok ? (uint64_t)at->arr[0].num() : 0;
            if (!ok || at->arr[1].num() - at->arr[0].num() != (double)bytes || 8 + n + from + bytes > file_bytes)
                throw std::runtime_error(path + " is not the picture encoder of Inkling-2-Mini: " + key + " is missing or different");
            tensors[name] = { 8 + n + from, bytes };
        };
        const std::string e = "backbone.embeddings.";
        need(e + "class_embedding", { WIDTH }); need(e + "cls_position_embedding", { WIDTH });
        need(e + "position_embedding", { PLACES * PLACES, WIDTH }); need(e + "patch_embedding.weight", { WIDTH, PATCH_IN });
        need("backbone.ln_pre.weight", { WIDTH }); need("backbone.ln_pre.bias", { WIDTH });
        need("proj_in.weight", { MLP, 4 * WIDTH }); need("proj_out.weight", { OUT_WIDTH, MLP });
        for (int l = 0; l < LAYERS; ++l) {
            for (const char* s : { "ln_1", "ln_2" }) { need(layer(l, s) + ".weight", { WIDTH }); need(layer(l, s) + ".bias", { WIDTH }); }
            for (const char* s : { "q", "k", "v", "out" }) {
                need(layer(l, "self_attn.") + s + "_proj.weight", { WIDTH, WIDTH }); need(layer(l, "self_attn.") + s + "_proj.bias", { WIDTH });
            }
            need(layer(l, "mlp.c_fc.weight"), { MLP, WIDTH }); need(layer(l, "mlp.c_fc.bias"), { MLP });
            need(layer(l, "mlp.c_proj.weight"), { WIDTH, MLP }); need(layer(l, "mlp.c_proj.bias"), { WIDTH });
            need(layer(l, "ls_1.gamma"), { WIDTH }); need(layer(l, "ls_2.gamma"), { WIDTH });
        }
        const CUmodule mod = gpu.open_module(g_n2_vision_sm61_cubin, g_n2_vision_sm61_cubin_len, g_n2_vision_compute61_ptx, g_n2_vision_compute61_ptx_len);
        fn_linear = gpu.get_fn("n2v_linear", mod);
        fn_norm = gpu.get_fn("n2v_norm", mod);
        fn_rope = gpu.get_fn("n2v_rope", mod);
        fn_attention = gpu.get_fn("n2v_attention", mod);
    }

    // Used only for picture IDs in persistent caches. Every picture goes through
    // this gate before inference, so the first read has the encoder file to itself.
    std::once_flag identified;
    uint64_t identity = 0;
    uint64_t cache_key() {
        std::call_once(identified, [&] {
            StateStore::Hash h;
            std::vector<char> buf(1u << 20);
            // Some checkpoints contain an entire model. Read just the encoder, in file order.
            std::vector<decltype(tensors)::const_iterator> order;
            for (auto i = tensors.begin(); i != tensors.end(); ++i) order.push_back(i);
            std::sort(order.begin(), order.end(), [](auto a, auto b) { return a->second.at < b->second.at; });
            file.clear();
            for (auto i : order) {
                h.update(i->first.data(), i->first.size());
                const Tensor& t = i->second;
                file.seekg((std::streamoff)t.at);
                for (size_t left = t.bytes; left;) {
                    const size_t n = std::min(left, buf.size());
                    if (!file.read(buf.data(), (std::streamsize)n)) throw std::runtime_error("cannot identify vision tensor " + i->first);
                    h.update(buf.data(), n);
                    left -= n;
                }
            }
            identity = h.finish();
        });
        return identity;
    }

    // The largest picture that fits into so many bytes.
    static int max_tokens(size_t bytes) {
        int n = 0;
        for (int step = 4096; step; step /= 2) if (Layout(n + step, 2 * (n + step)).end(MIN_TILE) <= bytes) n += step;
        return n;
    }

    // Fills p.embeddings: 2,304 values for each token. mem: VRAM that is free to use, pinned: RAM the GPU can copy from. layers: fewer for a warm-up.
    void encode(image::Picture& p, CUdeviceptr mem, size_t mem_bytes, void* pinned, size_t pinned_bytes, int layers = LAYERS) {
        p.decode();
        const int cols = p.cols(), tokens = p.tokens(), S = 4 * tokens + 1;     // row 0 is the class token, then 2 x 2 patches for each token
        const Layout m(tokens, 2 * std::max(cols, p.lines()));
        if (m.end(MIN_TILE) > mem_bytes) throw std::runtime_error("the picture does not fit into the chunk buffers");
        stage = static_cast<uint8_t*>(pinned); stage_bytes = pinned_bytes;
        const CUdeviceptr cur = mem + m.cur, at = mem + m.at, turn = mem + m.turn, keys = mem + m.keys, values = mem + m.values;
        // where patch i of the picture lies, in patches
        auto place = [&](int i, int& x, int& y) { const int t = i / 4; x = t % cols * 2 + i % 2; y = t / cols * 2 + i % 4 / 2; };

        // Places: each row's own, and the rotation for every one. The class token is at 0, the patches count from 1.
        upload(at, (size_t)S, 4, [&](size_t i, void* to) {
            int x = -1, y = -1;
            if (i) place((int)i - 1, x, y);
            *static_cast<uint32_t*>(to) = (uint32_t)(x + 1) | (uint32_t)(y + 1) << 16;
        });
        upload(turn, (size_t)m.places, 16 * 8, [&](size_t i, void* to) {
            float* f = static_cast<float*>(to);
            for (int k = 0; k < 16; ++k) {
                const float a = (float)i * (1.0f / std::pow(10000.0f, (float)k / 16));
                f[2 * k] = std::cos(a); f[2 * k + 1] = std::sin(a);
            }
        });

        // Patches, on top of the embeddings of their places, which are interpolated from a grid of 32 x 32
        const std::string emb = "backbone.embeddings.";
        const std::vector<float> grid = read(emb + "position_embedding"), cls = read(emb + "class_embedding"), cls_place = read(emb + "cls_position_embedding");
        upload(cur, (size_t)S, ROW, [&](size_t i, void* to) {
            float* f = static_cast<float*>(to);
            if (!i) { for (int d = 0; d < WIDTH; ++d) f[d] = cls[(size_t)d] + cls_place[(size_t)d]; return; }
            int x, y;
            place((int)i - 1, x, y);
            auto between = [](int v, int n, int& a, int& b, float& w) {
                const float c = ((float)v + 0.5f) * ((float)PLACES / (float)n) - 0.5f;
                a = std::clamp((int)std::floor(c), 0, PLACES - 1); b = std::min(a + 1, PLACES - 1); w = std::clamp(c - (float)a, 0.0f, 1.0f);
            };
            int x0, x1, y0, y1;
            float wx, wy;
            between(x, 2 * cols, x0, x1, wx); between(y, 2 * p.lines(), y0, y1, wy);
            const float *g00 = &grid[(size_t)(y0 * PLACES + x0) * WIDTH], *g01 = &grid[(size_t)(y0 * PLACES + x1) * WIDTH],
                        *g10 = &grid[(size_t)(y1 * PLACES + x0) * WIDTH], *g11 = &grid[(size_t)(y1 * PLACES + x1) * WIDTH];
            for (int d = 0; d < WIDTH; ++d) f[d] = (1 - wy) * ((1 - wx) * g00[d] + wx * g01[d]) + wy * ((1 - wx) * g10[d] + wx * g11[d]);
        });
        {
            Loader load{ *this, mem + m.keys };
            const CUdeviceptr w = load(emb + "patch_embedding.weight"), nw = load("backbone.ln_pre.weight"), nb = load("backbone.ln_pre.bias");
            const int batch = (int)std::min<size_t>(stage_bytes / (PATCH_IN * sizeof(float)), MAX_TILE);
            for (int i = 0; i < S - 1; i += batch) {
                const int n = std::min(batch, S - 1 - i);
                upload(load.next, (size_t)n, PATCH_IN * sizeof(float), [&](size_t k, void* to) {
                    float* f = static_cast<float*>(to);
                    int x, y;
                    place(i + (int)k, x, y);
                    for (int r = y * PATCH; r < (y + 1) * PATCH; ++r)
                        for (int c = x * PATCH; c < (x + 1) * PATCH; ++c)
                            for (int ch = 0; ch < 3; ++ch)
                                *f++ = r < p.height && c < p.width ? ((float)p.rgb[((size_t)r * p.width + c) * 3 + ch] - 127.5f) / 127.5f : (-1 - 127.5f) / 127.5f;
                });
                linear(load.next, w, 0, 0, cur + (size_t)(i + 1) * ROW, n, WIDTH, PATCH_IN, WIDTH, false, true);
            }
            norm(cur, nw, nb, cur, S);
        }

        for (int l = 0; l < layers; ++l) {
            {
                Loader load{ *this, mem + m.attn_weights };
                const CUdeviceptr nw = load(layer(l, "ln_1.weight")), nb = load(layer(l, "ln_1.bias")), g = load(layer(l, "ls_1.gamma"));
                CUdeviceptr w[4], b[4];
                for (int i = 0; i < 4; ++i) {
                    const std::string name = layer(l, "self_attn.") + (i == 0 ? "q" : i == 1 ? "k" : i == 2 ? "v" : "out") + "_proj.";
                    w[i] = load(name + "weight"); b[i] = load(name + "bias");
                }
                const CUdeviceptr t0 = load.next;
                const int tile = tile_rows((mem + mem_bytes - t0) / (2 * ROW));
                const CUdeviceptr t1 = t0 + (size_t)tile * ROW;
                for (int i = 0; i < S; i += tile) {
                    const int n = std::min(tile, S - i);
                    norm(cur + i * ROW, nw, nb, t0, n);
                    linear(t0, w[1], b[1], 0, keys + i * ROW, n, WIDTH, WIDTH, WIDTH, false, false);
                    linear(t0, w[2], b[2], 0, values + i * ROW, n, WIDTH, WIDTH, WIDTH, false, false);
                }
                rope(keys, at, turn, S);
                for (int i = 0; i < S; i += tile) {
                    const int n = std::min(tile, S - i);
                    norm(cur + i * ROW, nw, nb, t0, n);
                    linear(t0, w[0], b[0], 0, t1, n, WIDTH, WIDTH, WIDTH, false, false);
                    rope(t1, at + (size_t)i * 4, turn, n);
                    attention(t1, keys, values, t0, n, S);
                    linear(t0, w[3], b[3], g, cur + i * ROW, n, WIDTH, WIDTH, WIDTH, false, true);
                }
            }
            {
                Loader load{ *this, mem + m.keys };
                const CUdeviceptr nw = load(layer(l, "ln_2.weight")), nb = load(layer(l, "ln_2.bias")), g = load(layer(l, "ls_2.gamma"));
                const CUdeviceptr w1 = load(layer(l, "mlp.c_fc.weight")), b1 = load(layer(l, "mlp.c_fc.bias"));
                const CUdeviceptr w2 = load(layer(l, "mlp.c_proj.weight")), b2 = load(layer(l, "mlp.c_proj.bias"));
                const CUdeviceptr t0 = load.next;
                const int tile = tile_rows((mem + mem_bytes - t0) / (5 * ROW));
                const CUdeviceptr t1 = t0 + (size_t)tile * ROW;
                for (int i = 0; i < S; i += tile) {
                    const int n = std::min(tile, S - i);
                    norm(cur + i * ROW, nw, nb, t0, n);
                    linear(t0, w1, b1, 0, t1, n, MLP, WIDTH, MLP, true, false);
                    linear(t1, w2, b2, g, cur + i * ROW, n, WIDTH, MLP, WIDTH, false, true);
                }
            }
        }

        // Join the 4 patches of each token
        const CUdeviceptr joined = mem + m.keys, out = cur, piece = joined + (size_t)tokens * MLP * sizeof(float);
        for (int n0 = 0; n0 < MLP; n0 += MERGE_PIECE) {
            Loader{ *this, piece }("proj_in.weight", (size_t)n0 * 4 * WIDTH * 2, (size_t)MERGE_PIECE * 4 * WIDTH * 2);
            linear(cur + ROW, piece, 0, 0, joined + (size_t)n0 * 4, tokens, MERGE_PIECE, 4 * WIDTH, MLP, true, false);
        }
        for (int n0 = 0; n0 < OUT_WIDTH; n0 += MERGE_PIECE) {
            const int n = std::min(MERGE_PIECE, OUT_WIDTH - n0);
            Loader{ *this, piece }("proj_out.weight", (size_t)n0 * MLP * 2, (size_t)n * MLP * 2);
            linear(joined, piece, 0, 0, out + (size_t)n0 * 4, tokens, n, MLP, OUT_WIDTH, false, false);
        }
        std::vector<float> rows((size_t)tokens * OUT_WIDTH);
        gpu.cu.check(gpu.cu.cuStreamSynchronize(gpu.stream), "picture");
        gpu.cu.check(gpu.cu.cuMemcpyDtoH_v2(rows.data(), out, rows.size() * sizeof(float)), "picture embeddings");
        p.embeddings = std::move(rows);
        std::vector<uint8_t>().swap(p.rgb);
    }

private:
    uint8_t* stage = nullptr;
    size_t stage_bytes = 0;

    static std::string layer(int l, const char* name) { return "backbone.layers." + std::to_string(l) + "." + name; }
    static int tile_rows(size_t fit) { return (int)std::min<size_t>(fit / MIN_TILE * MIN_TILE, MAX_TILE); }

    // Where things lie in the borrowed memory. Weights and tiles of the attention, of the MLP and of the last step share their place.
    struct Layout {
        int places;
        size_t cur, at, turn, keys, values, attn_weights, attn_tile, mlp_tile;
        Layout(int tokens, int side) : places(side + 1) {
            const size_t rows = (size_t)(4 * tokens + 1) * ROW;
            at = 0;
            turn = up((size_t)(4 * tokens + 1) * 4);
            cur = turn + up((size_t)places * 16 * 8);
            keys = cur + rows;
            values = keys + rows;
            attn_weights = values + rows;
            attn_tile = attn_weights + ATTN_WEIGHTS;
            mlp_tile = keys + MLP_WEIGHTS;
        }
        static size_t up(size_t n) { return (n + 4095) & ~(size_t)4095; }
        size_t end(int tile) const { return std::max(attn_tile + tile * 2 * ROW, mlp_tile + tile * 5 * ROW); }
    };

    // Copy rows to the GPU that fill(i, to) writes.
    template<class Fill> void upload(CUdeviceptr to, size_t rows, size_t row_bytes, Fill fill) {
        const size_t batch = stage_bytes / row_bytes;
        for (size_t i = 0; i < rows; i += batch) {
            const size_t n = std::min(batch, rows - i);
            for (size_t k = 0; k < n; ++k) fill(i + k, stage + k * row_bytes);
            send(to + i * row_bytes, n * row_bytes);
        }
    }
    void send(CUdeviceptr to, size_t bytes) {
        gpu.cu.check(gpu.cu.cuMemcpyHtoDAsync_v2(to, stage, bytes, gpu.stream), "picture upload");
        gpu.wait(gpu.stream, "picture upload");
    }

    // Copies tensors from the file into VRAM, one after the other.
    struct Loader {
        VisionEncoder& e;
        CUdeviceptr next;
        CUdeviceptr operator()(const std::string& name, size_t from = 0, size_t bytes = 0) {
            const Tensor& t = e.tensors.at(name);
            if (!bytes) bytes = t.bytes;
            const CUdeviceptr at = next;
            e.file.clear();
            e.file.seekg((std::streamoff)(t.at + from));
            for (size_t i = 0; i < bytes; i += e.stage_bytes) {
                const size_t n = std::min(e.stage_bytes, bytes - i);
                if (!e.file.read(reinterpret_cast<char*>(e.stage), (std::streamsize)n)) throw std::runtime_error("cannot read the picture encoder's file");
                e.send(at + i, n);
            }
            next += bytes;      // always a multiple of 256
            return at;
        }
    };
    std::vector<float> read(const std::string& name) {
        const Tensor& t = tensors.at(name);
        std::vector<uint16_t> raw(t.bytes / 2);
        file.clear();
        file.seekg((std::streamoff)t.at);
        if (!file.read(reinterpret_cast<char*>(raw.data()), (std::streamsize)t.bytes)) throw std::runtime_error("cannot read the picture encoder's file");
        std::vector<float> out(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) { const uint32_t u = (uint32_t)raw[i] << 16; memcpy(&out[i], &u, 4); }
        return out;
    }

    void launch(CUfunction fn, int gx, int gy, int threads, void** args) {
        gpu.cu.check(gpu.cu.cuLaunchKernel(fn, (unsigned)gx, (unsigned)gy, 1, (unsigned)threads, 1, 1, 0, gpu.stream, args, nullptr), "picture encoder");
    }
    // See n2_vision.cu
    void linear(CUdeviceptr x, CUdeviceptr w, CUdeviceptr bias, CUdeviceptr gamma, CUdeviceptr out, int M, int N, int K, int ldo, bool gelu, bool add) {
        int g = gelu, a = add;
        void* args[] = { &x, &w, &bias, &gamma, &out, &M, &N, &K, &ldo, &g, &a };
        launch(fn_linear, (N + 127) / 128, (M + 63) / 64, 256, args);
    }
    void norm(CUdeviceptr x, CUdeviceptr w, CUdeviceptr b, CUdeviceptr out, int rows) { void* args[] = { &x, &w, &b, &out }; launch(fn_norm, rows, 1, 256, args); }
    void rope(CUdeviceptr x, CUdeviceptr at, CUdeviceptr turn, int rows) { void* args[] = { &x, &at, &turn }; launch(fn_rope, rows, 1, 256, args); }
    void attention(CUdeviceptr q, CUdeviceptr k, CUdeviceptr v, CUdeviceptr out, int T, int S) {
        void* args[] = { &q, &k, &v, &out, &T, &S };
        launch(fn_attention, 16, (T + 63) / 64, 128, args);
    }
};
