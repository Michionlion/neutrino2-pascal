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
#include <array>
#include <initializer_list>
#include <iterator>
#include "chat_format.h"
#include "unicode_classes.h"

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
    static constexpr uint32_t MESSAGE_MODEL_ID = 200001;     // <|message_model|>
    static constexpr uint32_t CONTENT_TOOL_JSON_ID = 200049; // <|content_invoke_tool_json|>
    static constexpr uint32_t IMAGE_ID = 200054;             // stands for one picture (chat::IMAGE_TOKEN)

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
        if (!f.read(buf.data(), (std::streamsize)sz)) throw std::runtime_error("Cannot read tokenizer.json: " + path);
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
        size_t p = buf.find('{', v_pos);
        if (p++ == std::string::npos) throw std::runtime_error("tokenizer.json: vocab is not an object");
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
        p = buf.find('[', mg_pos);
        if (p++ == std::string::npos) throw std::runtime_error("tokenizer.json: merges is not a list");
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
        if (vocab_count < 199998 || merges.empty()) throw std::runtime_error("tokenizer.json is incomplete: " + path);
        if (!quiet) {
            printf("[tokenizer] Loaded %zu vocab + %zu special + %zu merges\n",
                   vocab_count, special_list.size(), merges.size());
        }
    }

    // Class of a character (see unicode_classes.h).
    static CharClass char_class(uint32_t cp) {
        static const std::array<uint8_t, 128> ascii = [] {
            std::array<uint8_t, 128> t{};
            for (uint32_t c = 0; c < 128; ++c) t[c] = lookup_class(c);
            return t;
        }();
        return cp < 128 ? (CharClass)ascii[cp] : lookup_class(cp);
    }
    static CharClass lookup_class(uint32_t cp) {
        const uint32_t* end = std::end(UNICODE_RUNS);
        return (CharClass)(std::upper_bound(std::begin(UNICODE_RUNS), end, cp << 3 | 7u)[-1] & 7u);
    }

    // The "Split" regex of tokenizer.json, whose alternatives are tried in this order (\p{M} counts as a letter in
    // words but not elsewhere):
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    //   \p{N}{1,3}    ?[^\s\p{L}\p{N}]+[\r\n/]*    \s*[\r\n]+    \s+(?!\S)    \s+
    static void pretokenize_chunk(const std::string& text, std::vector<std::string>& out) {
        std::vector<uint8_t> cls;       // class and byte offset of every character
        std::vector<uint32_t> at;
        cls.reserve(text.size());
        at.reserve(text.size() + 1);
        for (size_t b = 0; b < text.size();) {
            at.push_back((uint32_t)b);
            const uint32_t cp = decode_utf8_at(text, b);
            cls.push_back((uint8_t)char_class(cp));
        }
        const size_t n = cls.size();
        at.push_back((uint32_t)text.size());

        auto is = [&](size_t i, std::initializer_list<CharClass> set) {
            if (i < n) for (CharClass c : set) if (cls[i] == c) return true;
            return false;
        };
        auto after_contraction = [&](size_t i) {
            auto ch = [&](size_t k) { return k < n ? (char)tolower((unsigned char)text[at[k]]) : '\0'; };
            if (ch(i) != '\'') return i;
            const char a = ch(i + 1), b = ch(i + 2);
            if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
            return ((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l') ? i + 3 : i;
        };
        // End of the word starting at i, or i if there is none.
        auto word_end = [&](size_t i) {
            const size_t first = is(i, { CH_OTHER, CH_SPACE, CH_MARK }) ? 1 : 0;
            for (size_t prefix = first + 1; prefix-- > 0;) {
                size_t j = i + prefix, caseless = 0;
                for (; is(j, { CH_UPPER, CH_LETTER, CH_MARK }); ++j) if (cls[j] != CH_UPPER) caseless = j + 1;
                if (is(j, { CH_LOWER })) {
                    while (is(j, { CH_LOWER, CH_LETTER, CH_MARK })) ++j;
                    return after_contraction(j);
                }
                if (caseless) return after_contraction(caseless);
            }
            size_t j = i + first;
            while (is(j, { CH_UPPER })) ++j;
            return j > i + first ? after_contraction(j) : i;
        };

        for (size_t i = 0, j; i < n; i = j) {
            j = word_end(i);
            if (j == i) while (j < i + 3 && is(j, { CH_DIGIT })) ++j;
            if (j == i) {
                size_t k = i + (text[at[i]] == ' ' ? 1 : 0);
                const size_t start = k;
                while (is(k, { CH_OTHER, CH_MARK })) ++k;
                if (k > start) {
                    while (is(k, { CH_NEWLINE }) || (k < n && text[at[k]] == '/')) ++k;
                    j = k;
                }
            }
            if (j == i) {
                size_t newline = 0;
                for (; is(j, { CH_SPACE, CH_NEWLINE }); ++j) if (cls[j] == CH_NEWLINE) newline = j + 1;
                if (newline) j = newline;
                else if (j < n && j - i > 1) --j;       // the last space belongs to the next word
            }
            out.push_back(text.substr(at[i], at[j] - at[i]));
        }
    }

    // Merges the lowest-ranked adjacent pair until none is left (the leftmost one among equals), in O(n log n).
    void bpe_encode_piece(const std::string& piece, std::vector<uint32_t>& out) const {
        if (piece.empty()) return;
        std::string key;
        for (unsigned char b : piece) key += byte_to_utf8[b];
        // tokenizer.json sets ignore_merges: a piece that is a token itself is that token, whatever merging would give.
        if (auto whole = token_to_id.find(key); whole != token_to_id.end()) { out.push_back(whole->second); return; }

        struct Sym { uint32_t id; int prev, next; };
        struct Pair { uint32_t rank; int pos; uint32_t left, right, merged; };
        std::vector<Sym> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = token_to_id.find(byte_to_utf8[b]);
            if (it != token_to_id.end()) syms.push_back({ it->second, (int)syms.size() - 1, (int)syms.size() + 1 });
        }
        if (syms.empty()) return;
        syms.back().next = -1;
        auto later = [](const Pair& a, const Pair& b) { return a.rank != b.rank ? a.rank > b.rank : a.pos > b.pos; };
        std::vector<Pair> heap;
        auto add = [&](int a) {
            const int b = a < 0 ? -1 : syms[a].next;
            if (b < 0) return;
            auto it = merges.find(((uint64_t)syms[a].id << 32) | (uint64_t)syms[b].id);
            if (it == merges.end()) return;
            heap.push_back({ it->second.first, a, syms[a].id, syms[b].id, it->second.second });
            std::push_heap(heap.begin(), heap.end(), later);
        };
        constexpr uint32_t GONE = 0xFFFFFFFFu;
        for (int a = 0; a + 1 < (int)syms.size(); ++a) add(a);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), later);
            const Pair p = heap.back();
            heap.pop_back();
            const int b = syms[p.pos].next;
            if (syms[p.pos].id != p.left || b < 0 || syms[b].id != p.right) continue;     // one side was merged meanwhile
            syms[p.pos].id = p.merged;
            syms[p.pos].next = syms[b].next;
            if (syms[b].next >= 0) syms[syms[b].next].prev = p.pos;
            syms[b].id = GONE;
            add(syms[p.pos].prev);
            add(p.pos);
        }
        for (int a = 0; a >= 0; a = syms[a].next) out.push_back(syms[a].id);
    }

    // Text that spells a special token becomes that token, unless chat::literal() marked it as plain text.
    std::vector<uint32_t> encode(const std::string& text) const {
        std::vector<uint32_t> out;
        std::vector<std::string> pieces;
        auto encode_plain = [&](size_t from, size_t to) {
            std::string part = text.substr(from, to - from);
            std::erase(part, chat::LITERAL_MARK);
            pieces.clear();
            pretokenize_chunk(part, pieces);
            for (const auto& pc : pieces) bpe_encode_piece(pc, out);
        };
        size_t done = 0;
        for (size_t p = text.find("<|"); p != std::string::npos; p = text.find("<|", p)) {
            auto sp = std::find_if(special_list.begin(), special_list.end(),
                                   [&](const auto& s) { return text.compare(p, s.first.size(), s.first) == 0; });
            if (sp == special_list.end()) { p += 2; continue; }
            encode_plain(done, p);
            out.push_back(sp->second);
            done = p += sp->first.size();
        }
        encode_plain(done, text.size());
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

    // Neutrino-2 chat template for the CLI (see chat_format.h, which also serves the HTTP API).
    // Unknown effort names fall back to medium; "off" and "0" mean none.
    static std::string format_chat(const std::vector<ChatMessage>& messages, const std::string& effort = "medium") {
        json::Value msgs = json::Value::make_array();
        for (const auto& m : messages) {
            json::Value o = json::Value::make_object();
            o.set("role", json::Value::make_string(m.role));
            o.set("content", json::Value::make_string(m.content));
            if (!m.reasoning.empty()) o.set("reasoning_content", json::Value::make_string(m.reasoning));
            msgs.arr.push_back(std::move(o));
        }
        std::string e = chat::lower(chat::trim(effort));
        double unused;
        if (e == "off" || e == "0") e = "none";
        if (!chat::effort_from_key(e, unused)) e = "medium";
        json::Value ev = json::Value::make_string(e);
        chat::Options o;
        o.reasoning_effort = &ev;
        return chat::render(msgs, nullptr, o);
    }
};
