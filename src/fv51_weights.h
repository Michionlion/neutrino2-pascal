#pragma once
#include "cuda_drv.h"
#include "state_store.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>

// Minimal fast JSON reader just for FV51MAC1 manifest (123 KB) and tokenizer/HTTP parsing
struct TensorEntry {
    std::string name;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    std::string dtype;
    std::vector<int64_t> shape;
};

static inline float cpu_h2f(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {
            e = 1;
            while ((m & 1024u) == 0) { m <<= 1; e--; }
            m &= 1023u;
            f = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static const float CPU_NF4[16] = {
    -2.7325894832611084f, -2.069017171859741f, -1.6180464029312134f, -1.2562311887741089f,
    -0.9423404932022095f, -0.6567590832710266f, -0.38804829120635986f, -0.12839500606060028f,
     0.12839500606060028f,  0.38804829120635986f,  0.6567590832710266f,  0.9423404932022095f,
     1.2562311887741089f,  1.6180464029312134f,  2.069017171859741f,  2.7325894832611084f
};

static const float CPU_NF3[8] = {
    -2.1519458f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519458f
};

// CPU-resident 4-tier embedding table (~121 MiB host RAM -> saves 121 MiB of GTX 1060 VRAM!)
struct CpuEmbedTable {
    static constexpr int VOCAB = 200058;
    static constexpr int HIDDEN = 2304;
    static constexpr int TAIL_R = 7;

    std::vector<uint8_t> tier_of_tok;   // [200058]
    std::vector<uint32_t> row_of_tok;   // [200058]
    std::vector<uint8_t> q4_q;          // [16384, 1152]
    std::vector<uint16_t> q4_sc;        // [16384, 18]
    std::vector<uint8_t> q3_q;          // [32768, 864]
    std::vector<uint16_t> q3_sc;        // [32768, 18]
    std::vector<uint8_t> tail_p;        // [150848, 4, 126]
    std::vector<uint16_t> tail_al;      // [150848]
    std::vector<float> t0_w;            // [58, 2304]
    std::vector<float> sg;              // [2304]
    std::vector<float> Q9;              // [9, 9]
    std::vector<int8_t> vocab_lut_i8;   // [1024, 4]
    std::vector<float> embed_norm_w;    // [2304]

    void lookup_normed(uint32_t tok_id, float* out_2304, float eps = 1e-6f) const {
        if (tok_id >= VOCAB) tok_id = 0;
        uint8_t tier = tier_of_tok[tok_id];
        uint32_t row = row_of_tok[tok_id];

        float raw[HIDDEN];
        if (tier == 3) {
            memcpy(raw, t0_w.data() + (size_t)row * HIDDEN, HIDDEN * sizeof(float));
        } else {
            float q[HIDDEN];
            if (tier == 0) {
                const uint8_t* qp = q4_q.data() + (size_t)row * 1152;
                const uint16_t* sp = q4_sc.data() + (size_t)row * 18;
                for (int g = 0; g < 18; ++g) {
                    float sc = cpu_h2f(sp[g]);
                    for (int j = 0; j < 64; ++j) {
                        uint8_t b = qp[g * 64 + j];
                        q[g * 128 + j * 2 + 0] = CPU_NF4[b & 15u] * sc;
                        q[g * 128 + j * 2 + 1] = CPU_NF4[b >> 4] * sc;
                    }
                }
            } else if (tier == 1) {
                const uint8_t* qp = q3_q.data() + (size_t)row * 864;
                const uint16_t* sp = q3_sc.data() + (size_t)row * 18;
                for (int g = 0; g < 18; ++g) {
                    float sc = cpu_h2f(sp[g]);
                    for (int ch = 0; ch < 16; ++ch) {
                        const uint8_t* p = qp + g * 48 + ch * 3;
                        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
                        for (int k = 0; k < 8; ++k) {
                            q[g * 128 + ch * 8 + k] = CPU_NF3[(v >> (k * 3)) & 7u] * sc;
                        }
                    }
                }
            } else {
                // Tier 2: Trellis r=7, 4 groups x 126 bytes (= 18 chunks of 7 bytes = 144 7-bit symbols)
                float al = cpu_h2f(tail_al[row]);
                const uint8_t* rp = tail_p.data() + (size_t)row * 504;
                const int K = (15 + TAIL_R) / TAIL_R; // 3
                const uint64_t mask = (1ULL << TAIL_R) - 1ULL; // 0x7F
                for (int g = 0; g < 4; ++g) {
                    uint16_t syms[152];
                    const uint8_t* gp = rp + g * 126;
                    for (int ch = 0; ch < 18; ++ch) {
                        uint64_t acc = 0;
                        for (int b = 0; b < TAIL_R; ++b) {
                            acc = (acc << 8) | gp[ch * TAIL_R + b];
                        }
                        for (int k = 0; k < 8; ++k) {
                            syms[K + ch * 8 + k] = (uint16_t)((acc >> ((7 - k) * TAIL_R)) & mask);
                        }
                    }
                    // Circular wrap prefix
                    for (int k = 0; k < K; ++k) syms[k] = syms[144 + k];

                    for (int i = 0; i < 144; ++i) {
                        uint32_t st = 0;
                        for (int k = 0; k < K; ++k) {
                            st = (st << TAIL_R) | syms[i + k + 1];
                        }
                        uint16_t s = (uint16_t)(st & 0xFFFFu);
                        uint16_t h = (uint16_t)(s ^ (s >> 8));
                        h = (uint16_t)(h * 34997u);
                        h = (uint16_t)(h ^ (h >> 7));
                        h = (uint16_t)(h * 56109u);
                        uint32_t lut_idx = ((uint32_t)h ^ ((uint32_t)h >> 9)) & 1023u;
                        uint32_t smask = ((uint32_t)h >> 10) & 15u;
                        uint32_t rot = ((uint32_t)h >> 14) & 3u;
                        for (int k = 0; k < 4; ++k) {
                            float v = (float)vocab_lut_i8[lut_idx * 4 + ((k + rot) & 3u)] * (1.0f / 36.0f);
                            if (smask & (1u << k)) v = -v;
                            q[g * 576 + i * 4 + k] = v * al;
                        }
                    }
                }
            }

            // Inverse r51: Q^T across 9 blocks -> FWHT-256 * (1/16) -> * sg
            for (int blk = 0; blk < 9; ++blk) {
                float buf[256];
                for (int j = 0; j < 256; ++j) {
                    float acc = 0.0f;
                    for (int b = 0; b < 9; ++b) acc += Q9[b * 9 + blk] * q[b * 256 + j];
                    buf[j] = acc;
                }
                // In-place FWHT-256
                for (int step = 1; step < 256; step <<= 1) {
                    for (int i = 0; i < 256; i += (step << 1)) {
                        for (int j = 0; j < step; ++j) {
                            float a = buf[i + j];
                            float b = buf[i + j + step];
                            buf[i + j] = a + b;
                            buf[i + j + step] = a - b;
                        }
                    }
                }
                for (int j = 0; j < 256; ++j) {
                    raw[blk * 256 + j] = buf[j] * 0.0625f * sg[blk * 256 + j];
                }
            }
        }

        // Apply embed_norm (RMSNorm)
        double sq = 0.0;
        for (int i = 0; i < HIDDEN; ++i) sq += (double)raw[i] * (double)raw[i];
        float inv_rms = 1.0f / sqrtf((float)(sq / (double)HIDDEN) + eps);
        for (int i = 0; i < HIDDEN; ++i) {
            out_2304[i] = raw[i] * inv_rms * embed_norm_w[i];
        }
    }
};

struct LayerWeights {
    bool is_sliding = true;
    bool kv_is_nf5 = false;
    bool has_eora = false;
    bool has_attn_res = false;

    // Rotations
    CUdeviceptr sg_attn_in = 0, Q_attn_in = 0;
    CUdeviceptr sg_o_in = 0, Q_o_in = 0;
    CUdeviceptr sg_gu = 0, Q_gu = 0;
    CUdeviceptr sg_dn = 0, Q_dn = 0;

    // Norms & Residual Queries
    CUdeviceptr attn_res_q = 0;        // [2304] sliding or [3, 2304] full (null for L00)
    CUdeviceptr ffn_res_q = 0;         // [2304]
    CUdeviceptr in_norm = 0;           // sliding only
    CUdeviceptr q_in_norm = 0, k_in_norm = 0, v_in_norm = 0; // full only
    CUdeviceptr post_attn_norm = 0;    // [2304]

    // Attention Projections
    CUdeviceptr q_pay = 0, q_sc = 0;
    CUdeviceptr k_pay = 0, k_sc = 0;
    CUdeviceptr v_pay = 0, v_sc = 0;
    CUdeviceptr o_pay = 0, o_sc = 0;
    CUdeviceptr og_pay = 0, og_sc = 0;
    CUdeviceptr rel_pay = 0, rel_sc = 0;
    CUdeviceptr q_eora_A = 0, q_eora_B = 0;
    CUdeviceptr o_eora_A = 0, o_eora_B = 0;

    // Attention Side Weights
    CUdeviceptr q_norm_scale = 0;      // [24, 128]
    CUdeviceptr rel_norm_scale = 0;    // [24, 16]
    CUdeviceptr rel_proj = 0;          // [16, 1024]
    CUdeviceptr sink_w = 0;            // [24, 2304]
    CUdeviceptr k_sconv_w = 0;         // [1024, 4] sliding or [4, 1024] full
    CUdeviceptr v_sconv_w = 0;
    CUdeviceptr k_dyn_wp = 0;          // [32, 2304] full only
    CUdeviceptr v_dyn_wp = 0;
    CUdeviceptr post_attn_conv = 0;    // [2304, 4]
    CUdeviceptr post_mlp_conv = 0;     // [2304, 4]

    // MoE
    CUdeviceptr router_w = 0;          // [128, 2304] fp16
    CUdeviceptr router_bias = 0;       // [128] fp32 (slice into global router_bias)
    CUdeviceptr moe_gu_pay = 0;
    CUdeviceptr moe_gu_al = 0;
    CUdeviceptr moe_dn_pay = 0;
    CUdeviceptr moe_dn_al = 0;
    CUdeviceptr moe_meta = 0;          // [128, 4] uint32

    // Loop Message Gates (layers 6..17 only: 0=q, 1=k, 2=v, 3=ffn)
    CUdeviceptr mg_down[4] = {};
    CUdeviceptr mg_forget[4] = {};
    CUdeviceptr mg_gain[4] = {};
};

struct Neutrino2Weights {
    uint64_t identity = 0;    // manifest and every tensor as read, before device-specific packing
    std::shared_ptr<const CpuEmbedTable> embeddings;
    LayerWeights layers[24];

    // Global tensors on GPU
    CUdeviceptr exp_lut_i8 = 0;        // [1024, 4]
    int moe_max_x_norm2 = 0;           // squared activation norm that guarantees an int16 dot
    CUdeviceptr vocab_lut_i8 = 0;      // [1024, 4]
    CUdeviceptr router_bias_all = 0;   // [24, 128]
    CUdeviceptr msg_input_query = 0;   // [12, 4, 2304]
    CUdeviceptr final_res_q = 0;       // [2304]
    CUdeviceptr final_norm_w = 0;      // [2304]

    // LM Head (4 tiers)
    CUdeviceptr head_sg = 0, head_Q = 0;
    CUdeviceptr head_inv_perm = 0;
    CUdeviceptr head_t0_w = 0;
    CUdeviceptr head_t1_pay = 0, head_t1_sc = 0;
    CUdeviceptr head_t2_pay = 0, head_t2_sc = 0;
    CUdeviceptr head_t3_pay = 0, head_t3_al = 0;

    int offloaded_moe_layers = 0;
    uint64_t gpu_weight_bytes = 0;
    uint64_t host_weight_bytes = 0;

    // Parse entries array from FV51MAC1 JSON manifest without external JSON library
    static std::unordered_map<std::string, TensorEntry> parse_manifest(const std::string& json) {
        std::unordered_map<std::string, TensorEntry> map;
        size_t pos = json.find("\"entries\"");
        if (pos == std::string::npos) throw std::runtime_error("Invalid FV51MAC1 manifest: missing entries");
        pos = json.find('[', pos);
        if (pos == std::string::npos) throw std::runtime_error("Invalid FV51MAC1 manifest: missing entries [");
        pos++;
        while (pos < json.size()) {
            size_t obj_start = json.find('{', pos);
            if (obj_start == std::string::npos) break;
            size_t obj_end = json.find('}', obj_start);
            if (obj_end == std::string::npos) break;
            std::string obj = json.substr(obj_start, obj_end - obj_start + 1);

            TensorEntry e;
            auto get_str = [&](const char* key) -> std::string {
                std::string k = std::string("\"") + key + "\"";
                size_t p = obj.find(k);
                if (p == std::string::npos) return "";
                p = obj.find(':', p + k.size());
                p = obj.find('"', p + 1);
                size_t q = obj.find('"', p + 1);
                return obj.substr(p + 1, q - p - 1);
            };
            auto get_u64 = [&](const char* key) -> uint64_t {
                std::string k = std::string("\"") + key + "\"";
                size_t p = obj.find(k);
                if (p == std::string::npos) return 0;
                p = obj.find(':', p + k.size());
                return strtoull(obj.c_str() + p + 1, nullptr, 10);
            };
            e.name = get_str("name");
            e.dtype = get_str("dtype");
            e.offset = get_u64("offset");
            e.nbytes = get_u64("nbytes");
            if (!e.name.empty()) map[e.name] = std::move(e);
            pos = obj_end + 1;
            // Stop at ']'
            while (pos < json.size() && (json[pos] == ' ' || json[pos] == ',' || json[pos] == '\n' || json[pos] == '\r')) pos++;
            if (pos < json.size() && json[pos] == ']') break;
        }
        return map;
    }

    void load(const std::string& path, GpuContext& gpu, size_t reserve_for_kv_and_scratch_bytes, bool quiet = false) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open weights file: " + path);

        char magic[8] = {};
        uint64_t hdr_len = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&hdr_len), 8);
        if (memcmp(magic, "FV51MAC1", 8) != 0) {
            throw std::runtime_error("Weights file magic mismatch (expected FV51MAC1): " + path);
        }
        if (hdr_len > (64u << 20)) throw std::runtime_error("Weights file has a bad header: " + path);
        std::string hdr((size_t)hdr_len, '\0');
        if (!f.read(hdr.data(), (std::streamsize)hdr_len)) throw std::runtime_error("Weights file is truncated: " + path);
        auto entries = parse_manifest(hdr);
        StateStore::Hash hash;
        hash.update(hdr.data(), hdr.size());
        if (!quiet) {
            printf("[weights] Parsed FV51MAC1 manifest: %zu tensors\n", entries.size());
        }

        auto read_at = [&](const TensorEntry& e, void* dst) {
            f.seekg((std::streamoff)e.offset);
            if (!f.read(reinterpret_cast<char*>(dst), (std::streamsize)e.nbytes))
                throw std::runtime_error("Weights file is truncated at " + e.name + ": " + path);
            hash.update(dst, (size_t)e.nbytes);
        };
        std::vector<uint8_t> io_buf;

        auto load_vec = [&](const std::string& name, auto& vec) {
            auto it = entries.find(name);
            if (it == entries.end()) throw std::runtime_error("Missing tensor: " + name);
            vec.resize(it->second.nbytes / sizeof(vec[0]));
            read_at(it->second, vec.data());
            host_weight_bytes += it->second.nbytes;
        };

        // 1. Load CPU-resident 4-tier embeddings (~121 MiB host RAM -> 0 MiB VRAM!)
        auto table = std::make_shared<CpuEmbedTable>();
        CpuEmbedTable& embed = *table;
        load_vec("embed.tier_of_tok", embed.tier_of_tok);
        load_vec("embed.row_of_tok", embed.row_of_tok);
        load_vec("embed.q4_q", embed.q4_q);
        load_vec("embed.q4_sc", embed.q4_sc);
        load_vec("embed.q3_q", embed.q3_q);
        load_vec("embed.q3_sc", embed.q3_sc);
        load_vec("embed.tail_p", embed.tail_p);
        load_vec("embed.tail_al", embed.tail_al);
        load_vec("embed.t0_w", embed.t0_w);
        load_vec("embed.sg", embed.sg);
        load_vec("embed.Q", embed.Q9);
        load_vec("vocab_lut_i8", embed.vocab_lut_i8);
        load_vec("side.embed_tokens.embed_norm.weight", embed.embed_norm_w);
        embeddings = std::move(table);

        // Helper to upload a tensor to GPU (or mapped pinned host RAM if allow_host_spill && over budget!)
        // tile_rows: rows of 8 x 16 bytes are stored the way n2_msg_gate_apply reads them, in tiles of 32 rows, column by column.
        // transpose_16x1024: transpose [16, 1024] fp32 -> [1024, 16] fp32 for on-the-fly L2-resident relative position bias.
        auto upload_gpu = [&](const std::string& name, bool allow_spill = false, bool tile_rows = false, bool transpose_16x1024 = false) -> CUdeviceptr {
            auto it = entries.find(name);
            if (it == entries.end()) throw std::runtime_error("Missing tensor: " + name);
            size_t nb = (size_t)it->second.nbytes;
            io_buf.resize(nb);
            read_at(it->second, io_buf.data());
            if (tile_rows) {
                std::vector<uint8_t> tiled(nb);
                for (size_t i = 0; i < nb / 16; ++i) {
                    const size_t row = i / 8, col = i % 8;
                    memcpy(&tiled[((row / 32 * 8 + col) * 32 + row % 32) * 16], &io_buf[i * 16], 16);
                }
                io_buf.swap(tiled);
            } else if (transpose_16x1024 && nb == 16 * 1024 * sizeof(float)) {
                std::vector<uint8_t> tr(nb);
                const float* src = reinterpret_cast<const float*>(io_buf.data());
                float* dst = reinterpret_cast<float*>(tr.data());
                for (int r = 0; r < 16; ++r)
                    for (int d = 0; d < 1024; ++d)
                        dst[d * 16 + r] = src[r * 1024 + d];
                io_buf.swap(tr);
            }

            if (allow_spill && gpu.vram_cap_bytes > 0 &&
                (gpu.vram_allocated + nb + reserve_for_kv_and_scratch_bytes) > gpu.vram_cap_bytes) {
                void* hptr = nullptr;
                CUdeviceptr dptr = gpu.alloc_mapped_host(nb, &hptr, name.c_str());
                memcpy(hptr, io_buf.data(), nb);
                host_weight_bytes += nb;
                return dptr;
            }
            CUdeviceptr dptr = gpu.alloc(nb, name.c_str());
            gpu.cu.check(gpu.cu.cuMemcpyHtoD_v2(dptr, io_buf.data(), nb), name.c_str());
            gpu_weight_bytes += nb;
            return dptr;
        };

        // 2. Global tensors & LM head (load non-MoE first so hot attention + LM-head always stay on GPU!)
        exp_lut_i8      = upload_gpu("exp_lut_i8");
#ifdef N2_POLARIS
        // upload_gpu leaves the 1024 four-byte codewords in io_buf. The
        // trellis decoder only permutes and negates their components.
        if (io_buf.size() != 1024 * 4) throw std::runtime_error("Invalid expert codebook size");
        int max_w_norm2 = 1;
        for (size_t i = 0; i < io_buf.size(); i += 4) {
            int norm2 = 0;
            for (int j = 0; j < 4; ++j) {
                const int w = (int8_t)io_buf[i + j];
                if (w == -128) throw std::runtime_error("Expert codebook exceeds the signed quantization range");
                norm2 += w * w;
            }
            max_w_norm2 = std::max(max_w_norm2, norm2);
        }
        moe_max_x_norm2 = 32767 * 32767 / max_w_norm2;
#endif
        vocab_lut_i8    = upload_gpu("vocab_lut_i8");
        router_bias_all = upload_gpu("router_bias");
        msg_input_query = upload_gpu("side.message_input.query");
        final_res_q     = upload_gpu("side.final_input.query");
        final_norm_w    = upload_gpu("side.norm.weight");

        head_sg       = upload_gpu("head.sg");
        head_Q        = upload_gpu("head.Q");
        // head.inv_perm maps tok_id -> sorted_row; invert to fwd_perm[sorted_row] = tok_id!
        {
            std::vector<uint32_t> inv_p;
            load_vec("head.inv_perm", inv_p);
            std::vector<uint32_t> fwd_p(inv_p.size(), 0);
            for (size_t tok = 0; tok < inv_p.size(); ++tok) {
                uint32_t row = inv_p[tok];
                if (row < fwd_p.size()) fwd_p[row] = (uint32_t)tok;
            }
            size_t nb = fwd_p.size() * sizeof(uint32_t);
            head_inv_perm = gpu.alloc(nb, "head.fwd_perm");
            gpu.cu.check(gpu.cu.cuMemcpyHtoD_v2(head_inv_perm, fwd_p.data(), nb), "head.fwd_perm");
            gpu_weight_bytes += nb;
        }
        head_t0_w     = upload_gpu("head.t0_w");
        head_t1_pay   = upload_gpu("head.t1_pay");
        head_t1_sc    = upload_gpu("head.t1_sc");
        head_t2_pay   = upload_gpu("head.t2_pay");
        head_t2_sc    = upload_gpu("head.t2_sc");
        head_t3_pay   = upload_gpu("head.t3_pay");
        head_t3_al    = upload_gpu("head.t3_al");

        // 3. Per-layer attention + side weights (always GPU-resident: ~410 MiB total!)
        for (int l = 0; l < 24; ++l) {
            auto& L = layers[l];
            char lp[16], sp[64];
            snprintf(lp, sizeof(lp), "L%02d.", l);
            snprintf(sp, sizeof(sp), "side.layers.%d.", l);
            std::string P(lp), S(sp);

            L.is_sliding = !((l == 5) || (l == 11) || (l == 17) || (l == 23));
            L.kv_is_nf5 = (l >= 6 && l <= 17);
            L.has_eora = (l >= 6 && l <= 17);
            L.has_attn_res = (l > 0);

            L.sg_attn_in = upload_gpu(P + "sg.attn_in");
            L.Q_attn_in  = upload_gpu(P + "Q.attn_in");
            L.sg_o_in    = upload_gpu(P + "sg.o_in");
            L.Q_o_in     = upload_gpu(P + "Q.o_in");
            L.sg_gu      = upload_gpu(P + "sg.gu");
            L.Q_gu       = upload_gpu(P + "Q.gu");
            L.sg_dn      = upload_gpu(P + "sg.dn");
            L.Q_dn       = upload_gpu(P + "Q.dn");

            if (L.has_attn_res) L.attn_res_q = upload_gpu(S + "attention_input.query");
            L.ffn_res_q = upload_gpu(S + "mlp_input.query");
            if (L.is_sliding) {
                L.in_norm = upload_gpu(S + "input_layernorm.weight");
            } else {
                L.q_in_norm = upload_gpu(S + "q_input_layernorm.weight");
                L.k_in_norm = upload_gpu(S + "k_input_layernorm.weight");
                L.v_in_norm = upload_gpu(S + "v_input_layernorm.weight");
            }
            L.post_attn_norm = upload_gpu(S + "post_attention_layernorm.weight");

            L.q_pay   = upload_gpu(P + "attn.q.pay");   L.q_sc   = upload_gpu(P + "attn.q.sc");
            L.k_pay   = upload_gpu(P + "attn.k.pay");   L.k_sc   = upload_gpu(P + "attn.k.sc");
            L.v_pay   = upload_gpu(P + "attn.v.pay");   L.v_sc   = upload_gpu(P + "attn.v.sc");
            L.o_pay   = upload_gpu(P + "attn.o.pay");   L.o_sc   = upload_gpu(P + "attn.o.sc");
            L.og_pay  = upload_gpu(P + "attn.og.pay");  L.og_sc  = upload_gpu(P + "attn.og.sc");
            L.rel_pay = upload_gpu(P + "attn.rel.pay"); L.rel_sc = upload_gpu(P + "attn.rel.sc");
            if (L.has_eora) {
                L.q_eora_A = upload_gpu(P + "attn.q.eora_A");
                L.q_eora_B = upload_gpu(P + "attn.q.eora_B");
                L.o_eora_A = upload_gpu(P + "attn.o.eora_A");
                L.o_eora_B = upload_gpu(P + "attn.o.eora_B");
            }

            L.q_norm_scale   = upload_gpu(S + "self_attn.q_proj.norm.scale");
            L.rel_norm_scale = upload_gpu(S + "self_attn.relative_position_bias.norm.scale");
            L.rel_proj       = upload_gpu(S + "self_attn.relative_position_bias.proj", false, false, true);
            L.sink_w         = upload_gpu(S + "self_attn.sink_proj.weight");
            if (L.is_sliding) {
                L.k_sconv_w = upload_gpu(S + "self_attn.k_proj.sconv.conv1d.weight");
                L.v_sconv_w = upload_gpu(S + "self_attn.v_proj.sconv.conv1d.weight");
            } else {
                L.k_sconv_w = upload_gpu(S + "self_attn.k_proj.sconv.static_weight");
                L.v_sconv_w = upload_gpu(S + "self_attn.v_proj.sconv.static_weight");
                L.k_dyn_wp  = upload_gpu(S + "self_attn.k_proj.sconv.weight_proj.weight");
                L.v_dyn_wp  = upload_gpu(S + "self_attn.v_proj.sconv.weight_proj.weight");
            }
            L.post_attn_conv = upload_gpu(S + "post_attention_convolution.conv1d.weight");
            L.post_mlp_conv  = upload_gpu(S + "post_mlp_convolution.conv1d.weight");

            L.router_w    = upload_gpu(S + "mlp.gate.weight");
            L.router_bias = router_bias_all + (size_t)l * 128 * sizeof(float);
            L.moe_gu_al   = upload_gpu(P + "moe.gu_al");
            L.moe_dn_al   = upload_gpu(P + "moe.dn_al");
            L.moe_meta    = upload_gpu(P + "moe.meta");

            if (l >= 6 && l <= 17) {
                const char* mg_names[4] = { "q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate" };
                for (int m = 0; m < 4; ++m) {
                    std::string mp = S + mg_names[m] + ".";
                    L.mg_down[m]   = upload_gpu(mp + "down_proj.weight");
                    L.mg_forget[m] = upload_gpu(mp + "forget_gate_proj.weight", false, true);
                    L.mg_gain[m]   = upload_gpu(mp + "message_gate_proj.weight", false, true);
                }
            }
        }

        // 4. Per-layer MoE payloads (~3.90 GiB total) — prioritize loop layers 6..17 (run 3x per token!)
        //    then prelude/postlude layers! If VRAM cap is tight, spill outermost layers to zero-copy pinned RAM.
        std::vector<int> moe_order;
        for (int l = 6; l <= 17; ++l) moe_order.push_back(l); // 3x hot loop core ALWAYS on VRAM!
        for (int l = 0; l < 6; ++l)   moe_order.push_back(l);
        for (int l = 18; l < 24; ++l) moe_order.push_back(l);

        for (int l : moe_order) {
            auto& L = layers[l];
            char lp[16];
            snprintf(lp, sizeof(lp), "L%02d.", l);
            std::string P(lp);
            uint64_t before_host = host_weight_bytes;
            L.moe_gu_pay = upload_gpu(P + "moe.gu_pay", /*allow_spill=*/true);
            L.moe_dn_pay = upload_gpu(P + "moe.dn_pay", /*allow_spill=*/true);
            if (host_weight_bytes > before_host) offloaded_moe_layers++;
        }
        // Copies from pageable memory can return before they arrive, and no session's stream waits for the one they are on.
        gpu.cu.check(gpu.cu.cuStreamSynchronize(nullptr), "weights");
        identity = hash.finish();

        if (!quiet) {
            printf("[weights] Loaded! GPU VRAM=%.1f MiB, Host RAM=%.1f MiB (embed=121 MiB, spilled_moe_layers=%d)\n",
                   gpu_weight_bytes / 1048576.0, host_weight_bytes / 1048576.0, offloaded_moe_layers);
        }
    }
};
