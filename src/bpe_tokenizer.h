#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <stdexcept>

// Fast zero-dependency C++20 ByteLevel BPE Tokenizer + Neutrino-2 Chat Template
// Loads HuggingFace tokenizer.json (~26 MB) in ~150-250 ms with zero external libraries.
struct ChatMessage {
    std::string role;    // "system", "user", "assistant"
    std::string content;
    std::string reasoning;
};

struct Neutrino2Tokenizer {
    static constexpr uint32_t EOS_ID = 200006;         // <|content_model_end_sampling|>
    static constexpr uint32_t END_MSG_ID = 200010;     // <|end_message|>
    static constexpr uint32_t CONTENT_TEXT_ID = 200004;
    static constexpr uint32_t CONTENT_THINK_ID = 200008;

    std::vector<std::string> id_to_token;
    std::vector<std::string> id_to_bytes;
    std::unordered_map<std::string, uint32_t> token_to_id;
    std::unordered_map<std::string, uint32_t> special_to_id;
    std::vector<std::pair<std::string, uint32_t>> special_list; // sorted longest-first

    // Merge rank: key = (id_a << 32) | id_b -> (rank, merged_id)
    std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> merges;

    // GPT-2 / HuggingFace ByteLevel bijection (byte 0..255 <-> Unicode codepoint)
    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    void init_byte_tables() {
        bool is_direct[256] = {};
        for (int b = 33; b <= 126; ++b) is_direct[b] = true;
        for (int b = 161; b <= 172; ++b) is_direct[b] = true;
        for (int b = 174; b <= 255; ++b) is_direct[b] = true;

        int n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = is_direct[b] ? (uint32_t)b : (uint32_t)(256 + n++);
            cp_to_byte[cp] = (uint8_t)b;
            byte_to_utf8[b] = encode_utf8(cp);
        }
    }

    static std::string encode_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char)cp);
        } else if (cp < 0x800) {
            s.push_back((char)(0xC0 | (cp >> 6)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            s.push_back((char)(0xE0 | (cp >> 12)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char)(0xF0 | (cp >> 18)));
            s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static uint32_t decode_utf8_at(const std::string& s, size_t& i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { i++; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            uint32_t cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[i + 1] & 0x3Fu);
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            uint32_t cp = ((c & 0x0Fu) << 12) | (((unsigned char)s[i + 1] & 0x3Fu) << 6) | ((unsigned char)s[i + 2] & 0x3Fu);
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            uint32_t cp = ((c & 0x07u) << 18) | (((unsigned char)s[i + 1] & 0x3Fu) << 12)
                        | (((unsigned char)s[i + 2] & 0x3Fu) << 6) | ((unsigned char)s[i + 3] & 0x3Fu);
            i += 4; return cp;
        }
        i++; return c;
    }

    static std::string parse_json_string(const char* data, size_t len, size_t& pos) {
        if (pos >= len || data[pos] != '"') return "";
        pos++; // skip opening "
        std::string out;
        out.reserve(32);
        while (pos < len) {
            char c = data[pos++];
            if (c == '"') break;
            if (c == '\\' && pos < len) {
                char e = data[pos++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos + 4 <= len) {
                            auto hex4 = [&](size_t p) -> uint32_t {
                                uint32_t v = 0;
                                for (int k = 0; k < 4; ++k) {
                                    char h = data[p + k];
                                    v <<= 4;
                                    if (h >= '0' && h <= '9') v |= (uint32_t)(h - '0');
                                    else if (h >= 'a' && h <= 'f') v |= (uint32_t)(h - 'a' + 10);
                                    else if (h >= 'A' && h <= 'F') v |= (uint32_t)(h - 'A' + 10);
                                }
                                return v;
                            };
                            uint32_t cp = hex4(pos); pos += 4;
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= len && data[pos] == '\\' && data[pos + 1] == 'u') {
                                uint32_t lo = hex4(pos + 2);
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                    pos += 6;
                                }
                            }
                            out += encode_utf8(cp);
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }

    static void skip_ws(const char* d, size_t n, size_t& p) {
        while (p < n && (d[p] == ' ' || d[p] == '\t' || d[p] == '\n' || d[p] == '\r')) p++;
    }

    std::string token_to_raw_bytes(const std::string& tok) const {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = decode_utf8_at(tok, i);
            auto it = cp_to_byte.find(cp);
            if (it != cp_to_byte.end()) out.push_back((char)it->second);
            else out += encode_utf8(cp);
        }
        return out;
    }

    void load(const std::string& path, bool quiet = false) {
        init_byte_tables();
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("Cannot open tokenizer.json: " + path);
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::string buf(sz, '\0');
        f.read(buf.data(), sz);
        const char* d = buf.data();

        id_to_token.resize(200058);
        id_to_bytes.resize(200058);
        token_to_id.reserve(210000);

        // 1. Parse "added_tokens" array
        size_t at_pos = buf.find("\"added_tokens\"");
        if (at_pos != std::string::npos) {
            size_t p = buf.find('[', at_pos);
            if (p != std::string::npos) {
                p++;
                while (p < sz) {
                    skip_ws(d, sz, p);
                    if (p >= sz || d[p] == ']') break;
                    if (d[p] == ',') { p++; continue; }
                    if (d[p] == '{') {
                        size_t obj_end = buf.find('}', p);
                        if (obj_end == std::string::npos) break;
                        std::string sub = buf.substr(p, obj_end - p + 1);
                        uint32_t id = 0;
                        std::string content;
                        size_t ip = sub.find("\"id\"");
                        if (ip != std::string::npos) {
                            ip = sub.find(':', ip);
                            id = (uint32_t)strtoul(sub.c_str() + ip + 1, nullptr, 10);
                        }
                        size_t cp = sub.find("\"content\"");
                        if (cp != std::string::npos) {
                            cp = sub.find(':', cp);
                            cp = sub.find('"', cp);
                            content = parse_json_string(sub.data(), sub.size(), cp);
                        }
                        if (!content.empty() && id < id_to_token.size()) {
                            id_to_token[id] = content;
                            id_to_bytes[id] = content;
                            special_to_id[content] = id;
                            token_to_id[content] = id;
                        }
                        p = obj_end + 1;
                    } else p++;
                }
            }
        }
        special_list.assign(special_to_id.begin(), special_to_id.end());
        std::sort(special_list.begin(), special_list.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // 2. Parse "model" -> "vocab" object
        size_t m_pos = buf.find("\"model\"");
        if (m_pos == std::string::npos) throw std::runtime_error("tokenizer.json missing model");
        size_t v_pos = buf.find("\"vocab\"", m_pos);
        if (v_pos == std::string::npos) throw std::runtime_error("tokenizer.json missing vocab");
        size_t p = buf.find('{', v_pos) + 1;
        size_t vocab_count = 0;
        while (p < sz) {
            skip_ws(d, sz, p);
            if (p >= sz || d[p] == '}') { p++; break; }
            if (d[p] == ',') { p++; continue; }
            std::string tok = parse_json_string(d, sz, p);
            skip_ws(d, sz, p);
            if (p < sz && d[p] == ':') p++;
            skip_ws(d, sz, p);
            uint32_t id = 0;
            while (p < sz && d[p] >= '0' && d[p] <= '9') {
                id = id * 10 + (uint32_t)(d[p] - '0');
                p++;
            }
            if (id < id_to_token.size()) {
                id_to_token[id] = tok;
                id_to_bytes[id] = token_to_raw_bytes(tok);
                token_to_id[tok] = id;
                vocab_count++;
            }
        }

        // 3. Parse "merges" array (supports both ["a b", ...] and [["a","b"], ...])
        size_t mg_pos = buf.find("\"merges\"", p);
        if (mg_pos == std::string::npos) throw std::runtime_error("tokenizer.json missing merges");
        p = buf.find('[', mg_pos) + 1;
        merges.reserve(450000);
        uint32_t rank = 0;
        while (p < sz) {
            skip_ws(d, sz, p);
            if (p >= sz || d[p] == ']') break;
            if (d[p] == ',') { p++; continue; }
            std::string a, b;
            if (d[p] == '"') {
                std::string pair_s = parse_json_string(d, sz, p);
                size_t sp = pair_s.find(' ');
                if (sp != std::string::npos) {
                    a = pair_s.substr(0, sp);
                    b = pair_s.substr(sp + 1);
                }
            } else if (d[p] == '[') {
                p++;
                skip_ws(d, sz, p);
                a = parse_json_string(d, sz, p);
                skip_ws(d, sz, p);
                if (p < sz && d[p] == ',') p++;
                skip_ws(d, sz, p);
                b = parse_json_string(d, sz, p);
                skip_ws(d, sz, p);
                if (p < sz && d[p] == ']') p++;
            } else {
                p++; continue;
            }
            if (!a.empty() && !b.empty()) {
                auto ia = token_to_id.find(a);
                auto ib = token_to_id.find(b);
                if (ia != token_to_id.end() && ib != token_to_id.end()) {
                    auto im = token_to_id.find(a + b);
                    if (im != token_to_id.end()) {
                        uint64_t key = ((uint64_t)ia->second << 32) | (uint64_t)ib->second;
                        merges.emplace(key, std::make_pair(rank, im->second));
                    }
                }
                rank++;
            }
        }
        if (!quiet) {
            printf("[tokenizer] Loaded %zu vocab + %zu special + %zu merges\n",
                   vocab_count, special_list.size(), merges.size());
        }
    }

    // Fast pre-tokenizer matching Neutrino-2 / o200k exact split pattern (including CamelCase Upper*Lower+ split!)
    static bool is_ascii_upper(unsigned char c) { return (c >= 'A' && c <= 'Z'); }
    static bool is_ascii_lower(unsigned char c) { return (c >= 'a' && c <= 'z'); }
    static bool is_ascii_alpha(unsigned char c) { return is_ascii_upper(c) || is_ascii_lower(c); }
    static bool is_ascii_digit(unsigned char c) { return (c >= '0' && c <= '9'); }
    static bool is_ascii_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; }
    static bool is_letter_byte(unsigned char c) { return is_ascii_alpha(c) || c >= 0x80; }

    static void pretokenize_chunk(const std::string& text, std::vector<std::string>& out) {
        size_t n = text.size(), i = 0;
        while (i < n) {
            unsigned char c = (unsigned char)text[i];

            // 1. Newline run
            if (c == '\r' || c == '\n') {
                size_t start = i;
                while (i < n && (text[i] == '\r' || text[i] == '\n')) i++;
                out.push_back(text.substr(start, i - start));
                continue;
            }

            // 2. Optional single non-letter/non-digit/non-newline prefix + Upper*Lower+ or Upper+Lower* + contraction
            if (is_letter_byte(c) || (c != '\r' && c != '\n' && !is_ascii_digit(c) && i + 1 < n && is_letter_byte((unsigned char)text[i + 1]))) {
                size_t start = i;
                if (!is_letter_byte(c)) i++;
                // Consume leading uppercase run, then lowercase/UTF-8 letter run (exact CamelCase split!)
                while (i < n && is_ascii_upper((unsigned char)text[i])) i++;
                while (i < n && (is_ascii_lower((unsigned char)text[i]) || (unsigned char)text[i] >= 0x80)) i++;
                // Check English contractions: 's 't 're 've 'm 'll 'd (case-insensitive)
                if (i + 1 < n && text[i] == '\'') {
                    char c1 = (char)tolower((unsigned char)text[i + 1]);
                    char c2 = (i + 2 < n) ? (char)tolower((unsigned char)text[i + 2]) : 0;
                    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                        i += 2;
                    } else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        i += 3;
                    }
                }
                out.push_back(text.substr(start, i - start));
                continue;
            }

            // 3. Numbers: 1 to 3 digits
            if (is_ascii_digit(c)) {
                size_t start = i;
                int cnt = 0;
                while (i < n && is_ascii_digit((unsigned char)text[i]) && cnt < 3) { i++; cnt++; }
                out.push_back(text.substr(start, i - start));
                continue;
            }

            // 4. Optional single space + punctuation run (+ trailing \r\n/)
            if ((!is_ascii_space(c)) || (c == ' ' && i + 1 < n && !is_ascii_space((unsigned char)text[i + 1]) && !is_letter_byte((unsigned char)text[i + 1]) && !is_ascii_digit((unsigned char)text[i + 1]))) {
                size_t start = i;
                if (c == ' ') i++;
                while (i < n && !is_ascii_space((unsigned char)text[i]) && !is_letter_byte((unsigned char)text[i]) && !is_ascii_digit((unsigned char)text[i])) i++;
                while (i < n && (text[i] == '\r' || text[i] == '\n' || text[i] == '/')) i++;
                out.push_back(text.substr(start, i - start));
                continue;
            }

            // 5. Whitespace run (if followed by newline, include newline; else leave last space for next word if >1)
            {
                size_t start = i;
                while (i < n && is_ascii_space((unsigned char)text[i]) && text[i] != '\r' && text[i] != '\n') i++;
                if (i < n && (text[i] == '\r' || text[i] == '\n')) {
                    while (i < n && (text[i] == '\r' || text[i] == '\n')) i++;
                } else if (i - start > 1 && i < n) {
                    i--; // trailing space attaches to next word
                }
                out.push_back(text.substr(start, i - start));
            }
        }
    }

    void bpe_encode_piece(const std::string& piece, std::vector<uint32_t>& out) const {
        if (piece.empty()) return;
        std::vector<uint32_t> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = token_to_id.find(byte_to_utf8[b]);
            if (it != token_to_id.end()) syms.push_back(it->second);
        }
        while (syms.size() >= 2) {
            uint32_t best_rank = 0xFFFFFFFFu;
            uint32_t best_merged = 0;
            size_t best_pos = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                uint64_t key = ((uint64_t)syms[i] << 32) | (uint64_t)syms[i + 1];
                auto it = merges.find(key);
                if (it != merges.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    best_merged = it->second.second;
                    best_pos = i;
                }
            }
            if (best_pos == std::string::npos) break;
            syms[best_pos] = best_merged;
            syms.erase(syms.begin() + (ptrdiff_t)best_pos + 1);
        }
        for (uint32_t id : syms) out.push_back(id);
    }

    std::vector<uint32_t> encode(const std::string& text) const {
        std::vector<uint32_t> out;
        size_t pos = 0, n = text.size();
        while (pos < n) {
            // Check for any special token at current position
            if (text[pos] == '<' && pos + 2 < n && text[pos + 1] == '|') {
                bool matched = false;
                for (const auto& sp : special_list) {
                    if (pos + sp.first.size() <= n && memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                        out.push_back(sp.second);
                        pos += sp.first.size();
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }
            // Find next "<|" special token boundary
            size_t next_sp = text.find("<|", pos);
            if (next_sp == pos) next_sp = text.find("<|", pos + 2);
            size_t end = (next_sp == std::string::npos) ? n : next_sp;
            std::vector<std::string> pieces;
            pretokenize_chunk(text.substr(pos, end - pos), pieces);
            for (const auto& pc : pieces) bpe_encode_piece(pc, out);
            pos = end;
        }
        return out;
    }

    std::string decode_token(uint32_t id) const {
        if (id >= id_to_bytes.size()) return "";
        return id_to_bytes[id];
    }

    std::string decode(const std::vector<uint32_t>& ids, bool skip_special = true) const {
        std::string out;
        for (uint32_t id : ids) {
            if (skip_special && id >= 199998) continue;
            out += decode_token(id);
        }
        return out;
    }

    // Exact Neutrino-2 chat template formatter (matches chat_template.jinja)
    static std::string format_chat(const std::vector<ChatMessage>& messages, const std::string& effort = "medium") {
        const std::string default_id = "You are Neutrino-2, a model by Fermion Research.";
        double eff_num = 0.45;
        std::string elow = effort;
        for (char& c : elow) c = (char)tolower((unsigned char)c);
        if (elow == "none" || elow == "off" || elow == "0") eff_num = 0.0;
        else if (elow == "minimal") eff_num = 0.1;
        else if (elow == "low") eff_num = 0.2;
        else if (elow == "medium") eff_num = 0.45;
        else if (elow == "high") eff_num = 0.8;
        else if (elow == "xhigh" || elow == "max") eff_num = 0.95;

        std::string out;
        bool has_sys = false;
        for (const auto& m : messages) if (m.role == "system" || m.role == "developer") has_sys = true;
        if (!has_sys) {
            out += "<|message_system|><|content_text|>" + default_id + "<|end_message|>";
        }

        auto emit_effort = [&]() {
            char ebuf[32];
            if (eff_num == 0.0) snprintf(ebuf, sizeof(ebuf), "0");
            else snprintf(ebuf, sizeof(ebuf), "%g", eff_num);
            out += "<|message_system|><|content_text|>Thinking effort level: ";
            out += ebuf;
            out += "<|end_message|>";
        };

        bool effort_emitted = false;
        bool sys_id_done = false;
        for (const auto& m : messages) {
            if (!effort_emitted && m.role != "system" && m.role != "developer") {
                emit_effort();
                effort_emitted = true;
            }
            std::string rtok = "<|message_user|>";
            if (m.role == "system" || m.role == "developer") rtok = "<|message_system|>";
            else if (m.role == "assistant") rtok = "<|message_model|>";
            else if (m.role == "tool") rtok = "<|message_tool|>";

            if (m.role == "assistant" && !m.reasoning.empty()) {
                out += rtok + "<|content_thinking|>" + m.reasoning + "<|end_message|>";
            }
            if ((m.role == "system" || m.role == "developer") && !sys_id_done) {
                sys_id_done = true;
                std::string low = m.content;
                for (char& c : low) c = (char)tolower((unsigned char)c);
                if (m.content.empty()) {
                    out += rtok + "<|content_text|>" + default_id + "<|end_message|>";
                } else if (low.find("neutrino") == std::string::npos) {
                    out += rtok + "<|content_text|>" + default_id + "\n\n" + m.content + "<|end_message|>";
                } else {
                    out += rtok + "<|content_text|>" + m.content + "<|end_message|>";
                }
            } else {
                out += rtok + "<|content_text|>" + m.content + "<|end_message|>";
            }
            if (m.role == "assistant") {
                out += "<|content_model_end_sampling|>";
            }
        }
        if (!effort_emitted) emit_effort();
        if (eff_num == 0.0 && (messages.empty() || messages.back().role != "assistant")) {
            out += "<|message_model|><|content_text|>";
        }
        return out;
    }
};
