#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
using NetSocket = SOCKET;
static constexpr NetSocket BAD_SOCKET = INVALID_SOCKET;
static inline void close_net_socket(NetSocket s) { closesocket(s); }
static constexpr int SEND_FLAGS = 0;
#else
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <signal.h>
using NetSocket = int;
static constexpr NetSocket BAD_SOCKET = -1;
static inline void close_net_socket(NetSocket s) { close(s); }
static constexpr int SEND_FLAGS = MSG_NOSIGNAL;
#endif
#include "n2_engine.h"
#include "bpe_tokenizer.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "json.h"
#include "chat_format.h"
#include "tool_parser.h"
#include <ctime>

// Passes text through only once it is a complete UTF-8 sequence, so a streamed chunk never ends
// inside a multi-byte character (tokens are byte pieces).
struct Utf8Holdback {
    std::string pending;
    std::string push(const std::string& piece) {
        pending += piece;
        size_t n = pending.size(), cut = n;
        // Look back at most 3 bytes for the start of an incomplete sequence.
        for (size_t i = 0; i < 4 && i < n; ++i) {
            unsigned char c = (unsigned char)pending[n - 1 - i];
            if ((c & 0xC0) == 0x80) continue;          // continuation byte
            size_t need = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
            if (i + 1 < need) cut = n - 1 - i;         // sequence still incomplete
            break;
        }
        std::string out = pending.substr(0, cut);
        pending.erase(0, cut);
        return out;
    }
    std::string flush() { std::string out; out.swap(pending); return out; }
};

// Holds back answer text that could be the start of a stop sequence; reports when one is hit.
struct StopFilter {
    std::vector<std::string> stops;
    std::string pending;
    bool hit = false;
    std::string push(const std::string& piece) {
        if (hit) return "";
        pending += piece;
        size_t first = std::string::npos;
        for (const auto& st : stops) {
            size_t at = pending.find(st);
            if (at != std::string::npos && at < first) first = at;
        }
        if (first != std::string::npos) {
            hit = true;
            std::string out = pending.substr(0, first);
            pending.clear();
            return out;
        }
        size_t keep = 0;
        for (const auto& st : stops)
            for (size_t k = std::min(st.size() - 1, pending.size()); k > keep; --k)
                if (pending.compare(pending.size() - k, k, st, 0, k) == 0) { keep = k; break; }
        std::string out = pending.substr(0, pending.size() - keep);
        pending.erase(0, pending.size() - keep);
        return out;
    }
    std::string flush() { std::string out; if (!hit) out.swap(pending); pending.clear(); return out; }
};


static const char* EMBEDDED_WEB_UI = R"HTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neutrino-2 · GTX 1060 Pascal Edition</title>
<style>
:root { --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --user:#1f6feb; --think:#1c2128; }
* { box-sizing:border-box; margin:0; padding:0; }
body { background:var(--bg); color:var(--text); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; height:100vh; display:flex; flex-direction:column; }
header { background:var(--panel); border-bottom:1px solid var(--border); padding:12px 20px; display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:10px; font-weight:600; font-size:16px; }
.badge { background:#23863633; color:#3fb950; border:1px solid #23863688; padding:2px 8px; border-radius:99px; font-size:12px; font-weight:500; }
.controls { display:flex; align-items:center; gap:10px; font-size:13px; color:var(--muted); }
select, button { background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:13px; cursor:pointer; }
button:hover, select:hover { border-color:var(--accent); }
#chat { flex:1; overflow-y:auto; padding:20px; max-width:900px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:16px; }
.msg { padding:12px 16px; border-radius:12px; max-width:88%; white-space:pre-wrap; word-wrap:break-word; }
.msg.user { align-self:flex-end; background:var(--user); color:#fff; }
.msg.assistant { align-self:flex-start; background:var(--panel); border:1px solid var(--border); }
details.think { background:var(--think); border:1px solid var(--border); border-radius:8px; padding:8px 12px; margin-bottom:10px; font-size:13px; color:var(--muted); }
details.think summary { cursor:pointer; color:#d29922; font-weight:500; }
.stats { font-size:11px; color:var(--muted); margin-top:6px; }
footer { background:var(--panel); border-top:1px solid var(--border); padding:14px 20px; }
.input-row { max-width:900px; margin:0 auto; display:flex; gap:10px; }
textarea { flex:1; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font:inherit; resize:none; min-height:46px; max-height:180px; }
textarea:focus { outline:none; border-color:var(--accent); }
#send { background:#238636; border-color:#2ea043; font-weight:600; padding:0 18px; }
#send:disabled { opacity:0.5; cursor:not-allowed; }
.credit { text-align:center; font-size:11px; color:var(--muted); margin-top:6px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Neutrino-2 (26.4B MoE)</span>
    <span class="badge" id="gpu-badge">Loading GPU...</span>
  </div>
  <div class="controls">
    <label>Thinking:
      <select id="effort">
        <option value="none">Off (fastest)</option>
        <option value="low">Low</option>
        <option value="medium" selected>Medium</option>
        <option value="high">High</option>
      </select>
    </label>
    <label>Temp:
      <select id="temp">
        <option value="0">0.0 (Greedy)</option>
        <option value="0.6" selected>0.6</option>
        <option value="0.8">0.8</option>
      </select>
    </label>
    <button id="clear">Clear</button>
  </div>
</header>
<main id="chat"></main>
<footer>
  <div class="input-row">
    <textarea id="prompt" rows="1" placeholder="Ask Neutrino-2 anything... (Enter to send, Shift+Enter for newline)"></textarea>
    <button id="send">Send</button>
  </div>
  <div class="credit">Powered by Neutrino, Fermion Research · Pascal (sm_61) Standalone Engine · OpenAI API at /v1/chat/completions</div>
</footer>
<script>
const chat = document.getElementById('chat');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('send');
const effortEl = document.getElementById('effort');
const tempEl = document.getElementById('temp');
let history = [];
let busy = false;

fetch('/health').then(r=>r.json()).then(d=>{
  document.getElementById('gpu-badge').textContent = `${d.gpu} · ${d.vram_used_mib.toFixed(0)} MiB VRAM · ${d.kv_mode}@${d.max_seq}`;
}).catch(()=>{});

document.getElementById('clear').onclick = () => { if (!busy) { history = []; chat.innerHTML = ''; } };

promptEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
sendBtn.onclick = send;

async function send() {
  const text = promptEl.value.trim();
  if (!text || busy) return;
  busy = true; sendBtn.disabled = true; promptEl.value = '';
  history.push({ role: 'user', content: text });

  const uDiv = document.createElement('div');
  uDiv.className = 'msg user';
  uDiv.textContent = text;
  chat.appendChild(uDiv);

  const aDiv = document.createElement('div');
  aDiv.className = 'msg assistant';
  const thinkDet = document.createElement('details');
  thinkDet.className = 'think'; thinkDet.style.display = 'none';
  const thinkSum = document.createElement('summary'); thinkSum.textContent = 'Thinking...';
  const thinkBody = document.createElement('div');
  thinkDet.appendChild(thinkSum); thinkDet.appendChild(thinkBody);
  const ansBody = document.createElement('div');
  const statsDiv = document.createElement('div'); statsDiv.className = 'stats';
  aDiv.appendChild(thinkDet); aDiv.appendChild(ansBody); aDiv.appendChild(statsDiv);
  chat.appendChild(aDiv);
  chat.scrollTop = chat.scrollHeight;

  let fullAns = '', fullThink = '', toks = 0;
  const t0 = performance.now();
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model: 'neutrino-2',
        messages: history,
        stream: true,
        temperature: parseFloat(tempEl.value),
        reasoning_effort: effortEl.value,
        max_tokens: 2048
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const obj = JSON.parse(payload);
          const delta = obj.choices?.[0]?.delta || {};
          if (delta.reasoning_content) {
            thinkDet.style.display = 'block';
            fullThink += delta.reasoning_content;
            thinkBody.textContent = fullThink;
            toks++;
          }
          if (delta.content) {
            fullAns += delta.content;
            ansBody.textContent = fullAns;
            toks++;
          }
          if (obj.timings) {
            statsDiv.textContent = `${obj.timings.decode_tokens} tok · ${obj.timings.decode_tps.toFixed(1)} tok/s · TTFT ${obj.timings.ttft_ms.toFixed(0)} ms`;
          } else if (toks > 0) {
            const dt = (performance.now() - t0) / 1000;
            statsDiv.textContent = `${toks} tok · ${(toks / Math.max(dt, 0.01)).toFixed(1)} tok/s`;
          }
          chat.scrollTop = chat.scrollHeight;
        } catch {}
      }
    }
    if (fullThink) thinkSum.textContent = `Thought (${fullThink.length} chars)`;
    history.push({ role: 'assistant', content: fullAns, reasoning_content: fullThink });
  } catch (e) {
    ansBody.textContent = 'Error: ' + e.message;
  }
  busy = false; sendBtn.disabled = false; promptEl.focus();
}
</script>
</body>
</html>)HTML";

struct HttpServer {
    Neutrino2Engine& eng;
    Neutrino2Tokenizer& tok;
    std::mutex mu;
    int port = 8080;
    static constexpr size_t MAX_BODY = 64u << 20;

    static bool send_all(NetSocket s, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int n = (int)send(s, data + sent, (int)std::min<size_t>(len - sent, 65536), SEND_FLAGS);
            if (n <= 0) return false;
            sent += (size_t)n;
        }
        return true;
    }

    static void send_http(NetSocket s, const char* status, const char* ctype, const std::string& body) {
        std::ostringstream oss;
        oss << "HTTP/1.1 " << status << "\r\n"
            << "Content-Type: " << ctype << "\r\n"
            << "Content-Length: " << body.size() << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Connection: close\r\n\r\n";
        std::string hdr = oss.str();
        send_all(s, hdr.data(), hdr.size());
        send_all(s, body.data(), body.size());
    }

    // OpenAI-shaped error body.
    static void send_error(NetSocket s, const char* status, const std::string& message,
                           const char* type = "invalid_request_error", const char* code = nullptr) {
        std::string body = "{\"error\":{\"message\":" + json::quote(message) + ",\"type\":\"" + type +
                           "\",\"param\":null,\"code\":" + (code ? std::string("\"") + code + "\"" : std::string("null")) + "}}";
        send_http(s, status, "application/json", body);
    }

    // True once the client has closed its end (polled during generation). POSIX only.
    static bool peer_closed(NetSocket s) {
#ifdef _WIN32
        (void)s;
        return false;
#else
        char c;
        ssize_t n = recv(s, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        return n == 0;
#endif
    }

    static std::string random_hex(std::mt19937_64& rng, int n) {
        static const char* hx = "0123456789abcdef";
        std::string s;
        for (int i = 0; i < n; ++i) s.push_back(hx[rng() & 15]);
        return s;
    }

    void handle_client(NetSocket cs) {
        std::string req;
        req.reserve(8192);
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            int n = (int)recv(cs, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, n);
            if (hdr_end == std::string::npos) {
                hdr_end = req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    std::string head = req.substr(0, hdr_end);
                    for (char& ch : head) ch = (char)tolower((unsigned char)ch);
                    size_t cl = head.find("\r\ncontent-length:");
                    if (cl != std::string::npos) content_len = strtoull(req.c_str() + cl + 17, nullptr, 10);
                    if (content_len > MAX_BODY) {
                        send_error(cs, "413 Payload Too Large", "request body too large");
                        close_net_socket(cs); return;
                    }
                }
            }
            if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
        }
        if (hdr_end == std::string::npos) { close_net_socket(cs); return; }

        std::string first_line = req.substr(0, req.find("\r\n"));
        std::string method, path;
        {
            std::istringstream iss(first_line);
            iss >> method >> path;
        }
        std::string body = req.substr(hdr_end + 4);

        if (method == "OPTIONS") {
            send_http(cs, "204 No Content", "text/plain", "");
            close_net_socket(cs); return;
        }
        if (method == "GET" && (path == "/" || path == "/index.html")) {
            send_http(cs, "200 OK", "text/html; charset=utf-8", EMBEDDED_WEB_UI);
            close_net_socket(cs); return;
        }
        if (method == "GET" && path == "/health") {
            const char* kvl = kv_mode_name(eng.kv_mode);
            char j[512];
            snprintf(j, sizeof(j),
                "{\"status\":\"ok\",\"model\":\"neutrino-2\",\"gpu\":\"%s\",\"sm\":\"sm_%d%d\","
                "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"kv_mode\":\"%s\",\"max_seq\":%d}",
                json::escape(eng.gpu.info.name).c_str(),
                eng.gpu.info.cc_major, eng.gpu.info.cc_minor,
                eng.gpu.vram_allocated / 1048576.0,
                eng.gpu.info.total_vram / 1048576.0,
                kvl, eng.max_seq);
            send_http(cs, "200 OK", "application/json", j);
            close_net_socket(cs); return;
        }
        if (method == "GET" && path == "/v1/models") {
            std::string ctx = std::to_string(eng.max_seq);
            send_http(cs, "200 OK", "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":\"neutrino-2\",\"object\":\"model\",\"owned_by\":\"fermion-research\","
                "\"context_length\":" + ctx + ",\"max_model_len\":" + ctx + "}]}");
            close_net_socket(cs); return;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            bool response_started = false;      // the SSE headers are out: an error can only be reported as an event
            try {
                handle_chat_completion(cs, body, response_started);
            } catch (const std::exception& e) {
                fprintf(stderr, "[server] request failed: %s\n", e.what());
                if (response_started) {
                    const std::string ev = "data: {\"error\":{\"message\":" + json::quote(e.what()) + ",\"type\":\"server_error\"}}\n\n";
                    send_all(cs, ev.data(), ev.size());
                } else {
                    send_error(cs, "500 Internal Server Error", e.what(), "server_error");
                }
            }
            close_net_socket(cs); return;
        }

        send_http(cs, "404 Not Found", "application/json", "{\"error\":\"not found\"}");
        close_net_socket(cs);
    }

    void handle_chat_completion(NetSocket cs, const std::string& body, bool& response_started) {
        // ---- Parse and validate the request (before taking the engine lock) ----
        json::Value req;
        try {
            req = json::parse(body);
        } catch (const json::ParseError& e) {
            send_error(cs, "400 Bad Request", e.what());
            return;
        }
        if (!req.is_object()) { send_error(cs, "400 Bad Request", "request body must be a JSON object"); return; }
        const json::Value* messages = req.get("messages");
        if (!messages || !messages->is_array()) { send_error(cs, "400 Bad Request", "'messages' must be an array"); return; }

        bool stream = req.get_bool("stream", false);
        bool include_usage = false;
        if (const json::Value* so = req.find("stream_options")) include_usage = so->get_bool("include_usage", false);
        float temp = (float)req.get_number("temperature", 0.6);
        float top_p = (float)req.get_number("top_p", 0.95);
        int top_k = (int)req.get_number("top_k", 64);
        double max_tok_d = req.get_number("max_completion_tokens", req.get_number("max_tokens", -1));
        bool parallel_tool_calls = req.get_bool("parallel_tool_calls", true);

        // Reasoning effort: chat_template_kwargs > reasoning_effort > reasoning {enabled, effort}.
        json::Value effort_v, thinking_v;
        chat::Options opts;
        if (const json::Value* r = req.find("reasoning"); r && r->is_object()) {
            if (r->get_bool("enabled", true) == false) effort_v = json::Value::make_string("none");
            else if (const json::Value* e = r->find("effort")) effort_v = *e;
        }
        if (const json::Value* e = req.find("reasoning_effort")) effort_v = *e;
        if (const json::Value* k = req.find("chat_template_kwargs"); k && k->is_object()) {
            if (const json::Value* e = k->find("reasoning_effort")) effort_v = *e;
            if (const json::Value* t = k->get("enable_thinking")) thinking_v = *t;
        }
        opts.reasoning_effort = &effort_v;
        opts.enable_thinking = &thinking_v;

        const json::Value* tools = req.find("tools");
        if (tools && !tools->is_array()) { send_error(cs, "400 Bad Request", "'tools' must be an array"); return; }
        if (const json::Value* tc = req.find("tool_choice"); tc && tc->is_string() && tc->str == "none") tools = nullptr;

        std::vector<std::string> stops;
        if (const json::Value* st = req.find("stop")) {
            if (st->is_string() && !st->str.empty()) stops.push_back(st->str);
            else if (st->is_array())
                for (const auto& x : st->arr) if (x.is_string() && !x.str.empty()) stops.push_back(x.str);
        }

        std::string prompt_str;
        try {
            prompt_str = chat::render(*messages, tools, opts);
        } catch (const chat::TemplateError& e) {
            send_error(cs, "400 Bad Request", e.what());
            return;
        }
        auto prompt_ids = tok.encode(prompt_str);
        if (prompt_ids.empty()) { send_error(cs, "400 Bad Request", "empty prompt"); return; }
        if ((int)prompt_ids.size() >= eng.max_seq) {
            send_error(cs, "400 Bad Request",
                       "This model's maximum context length is " + std::to_string(eng.max_seq) +
                       " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) + " tokens.",
                       "invalid_request_error", "context_length_exceeded");
            return;
        }
        int room = eng.max_seq - (int)prompt_ids.size();
        int max_tokens = (max_tok_d > 0) ? (int)std::min<double>(max_tok_d, room) : room;

        std::lock_guard<std::mutex> lock(mu);
        eng.gpu.make_current();
        // If the engine throws below, the next request must start from an empty cache.
        struct DropCacheOnError {
            Neutrino2Engine& e; int before = std::uncaught_exceptions();
            ~DropCacheOnError() { if (std::uncaught_exceptions() > before) e.kv_tokens.clear(); }
        } drop_cache_on_error{ eng };

        std::mt19937_64 idrng((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
        const std::string resp_id = "chatcmpl-" + random_hex(idrng, 24);
        const std::string created = std::to_string((long long)time(nullptr));
        const std::string chunk_head = "data: {\"id\":\"" + resp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                       created + ",\"model\":\"neutrino-2\",\"choices\":[{\"index\":0,\"delta\":";
        bool client_gone = false;
        auto send_event = [&](const std::string& ev) {
            if (!client_gone && !send_all(cs, ev.data(), ev.size())) client_gone = true;
        };

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            response_started = true;
            send_event(hdr);
            send_event(chunk_head + "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");
        }

        // ---- Output routing: parser -> (stop filter) -> UTF-8 holdback -> SSE / buffers ----
        std::string full_content, full_reasoning;
        std::vector<ToolCallParser::Call> calls;
        std::vector<std::string> call_ids;
        Utf8Holdback u8_content, u8_reasoning;
        StopFilter stopper;
        stopper.stops = stops;

        auto emit_text = [&](const char* field, const std::string& piece) {
            if (piece.empty()) return;
            if (field[0] == 'c') full_content += piece; else full_reasoning += piece;
            if (stream) send_event(chunk_head + "{\"" + field + "\":" + json::quote(piece) + "},\"finish_reason\":null}]}\n\n");
        };
        ToolCallParser parser;
        parser.on_content = [&](const std::string& s) { emit_text("content", u8_content.push(stopper.push(s))); };
        parser.on_reasoning = [&](const std::string& s) { emit_text("reasoning_content", u8_reasoning.push(s)); };
        parser.on_tool_call = [&](const ToolCallParser::Call& c) {
            size_t idx = calls.size();
            calls.push_back(c);
            call_ids.push_back("call_" + random_hex(idrng, 24));
            if (stream) {
                send_event(chunk_head + "{\"tool_calls\":[{\"index\":" + std::to_string(idx) + ",\"id\":\"" + call_ids.back() +
                           "\",\"type\":\"function\",\"function\":{\"name\":" + json::quote(c.name) +
                           ",\"arguments\":" + json::quote(c.arguments) + "}}]},\"finish_reason\":null}]}\n\n");
            }
        };
        auto special_of = [](uint32_t id) {
            using S = ToolCallParser::Special;
            switch (id) {
                case Neutrino2Tokenizer::MESSAGE_MODEL_ID: return S::MessageModel;
                case Neutrino2Tokenizer::CONTENT_TEXT_ID: return S::ContentText;
                case Neutrino2Tokenizer::CONTENT_THINK_ID: return S::ContentThinking;
                case Neutrino2Tokenizer::CONTENT_TOOL_JSON_ID: return S::ContentInvokeToolJson;
                case Neutrino2Tokenizer::END_MSG_ID: return S::EndMessage;
                default: return S::None;
            }
        };

        // ---- Generate ----
        std::vector<float> logits(Neutrino2Engine::VOCAB);
        uint64_t seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
        if (const json::Value* sd = req.find("seed"); sd && sd->is_number()) seed = (uint64_t)sd->num();
        std::mt19937 rng((uint32_t)seed);

        auto t0 = std::chrono::steady_clock::now();
        size_t reused_toks = 0;
        uint32_t cur_tok = eng.prefill(prompt_ids, (temp > 1e-4f) ? logits.data() : nullptr, true, &reused_toks);
        if (temp > 1e-4f) cur_tok = Neutrino2Engine::sample_logits(logits, temp, top_p, top_k, {}, 1.0f, rng);
        auto t_first = std::chrono::steady_clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();

        std::vector<uint32_t> recent;
        int generated = 0, dec_toks = 0;
        const char* finish = "length";
        auto t_dec0 = std::chrono::steady_clock::now();
        while (true) {
            if (cur_tok == Neutrino2Tokenizer::EOS_ID) { finish = "stop"; break; }
            ++generated;
            if (cur_tok < 199998) parser.text(tok.decode_token(cur_tok));
            else parser.special(special_of(cur_tok));
            if (stopper.hit) { finish = "stop"; break; }
            if (!parallel_tool_calls && !calls.empty()) { finish = "stop"; break; }
            if ((generated & 15) == 0 && peer_closed(cs)) client_gone = true;
            if (client_gone) break;
            if (generated >= max_tokens || eng.pos + 1 >= eng.max_seq) break;

            recent.push_back(cur_tok);
            if (recent.size() > 64) recent.erase(recent.begin());
            if (temp > 1e-4f) {
                eng.forward_1tok(cur_tok, true, logits.data());
                cur_tok = Neutrino2Engine::sample_logits(logits, temp, top_p, top_k, recent, 1.05f, rng);
            } else {
                cur_tok = eng.forward_1tok(cur_tok, true, nullptr);
            }
            dec_toks++;
        }
        parser.finish();
        emit_text("content", u8_content.push(stopper.flush()));
        emit_text("content", u8_content.flush());
        emit_text("reasoning_content", u8_reasoning.flush());
        if (!calls.empty() && std::string(finish) == "stop") finish = "tool_calls";

        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        double dec_tps = (dec_toks > 0 && dec_ms > 0.1) ? (dec_toks * 1000.0 / dec_ms) : 0.0;
        if (client_gone) {
            fprintf(stderr, "[server] client disconnected after %d tokens\n", generated);
            return;
        }

        std::string usage = "{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) +
                            ",\"completion_tokens\":" + std::to_string(generated) +
                            ",\"total_tokens\":" + std::to_string(prompt_ids.size() + generated) +
                            ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(reused_toks) + "}}";
        char timings[256];
        snprintf(timings, sizeof(timings),
                 "{\"ttft_ms\":%.1f,\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"decode_tokens\":%d,\"decode_tps\":%.2f}",
                 ttft_ms, prompt_ids.size(), reused_toks, dec_toks, dec_tps);

        if (stream) {
            std::string fin = chunk_head + "{},\"finish_reason\":\"" + finish + "\"}],\"timings\":" + timings + "}\n\n";
            if (include_usage) {
                fin += "data: {\"id\":\"" + resp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" + created +
                       ",\"model\":\"neutrino-2\",\"choices\":[],\"usage\":" + usage + "}\n\n";
            }
            fin += "data: [DONE]\n\n";
            send_event(fin);
        } else {
            std::string msg = "{\"role\":\"assistant\",\"content\":";
            msg += (full_content.empty() && !calls.empty()) ? std::string("null") : json::quote(full_content);
            if (!full_reasoning.empty()) msg += ",\"reasoning_content\":" + json::quote(full_reasoning);
            if (!calls.empty()) {
                msg += ",\"tool_calls\":[";
                for (size_t i = 0; i < calls.size(); ++i) {
                    if (i) msg += ",";
                    msg += "{\"id\":\"" + call_ids[i] + "\",\"type\":\"function\",\"function\":{\"name\":" +
                           json::quote(calls[i].name) + ",\"arguments\":" + json::quote(calls[i].arguments) + "}}";
                }
                msg += "]";
            }
            msg += "}";
            std::string out = "{\"id\":\"" + resp_id + "\",\"object\":\"chat.completion\",\"created\":" + created +
                              ",\"model\":\"neutrino-2\",\"choices\":[{\"index\":0,\"message\":" + msg +
                              ",\"finish_reason\":\"" + finish + "\"}],\"usage\":" + usage + ",\"timings\":" + timings + "}";
            send_http(cs, "200 OK", "application/json", out);
        }
    }

    void run(int bind_port, bool open_browser) {
        port = bind_port;
#ifdef _WIN32
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
#else
        signal(SIGPIPE, SIG_IGN);
#endif

        NetSocket srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == BAD_SOCKET) throw std::runtime_error("socket() failed");
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

        sockaddr_in addr = {};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons((uint16_t)port);
        if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) {
            close_net_socket(srv);
            throw std::runtime_error("Could not bind port " + std::to_string(port) + " (already in use?)");
        }
        listen(srv, 16);

        printf("\n================================================================\n");
        printf("  Neutrino-2 Pascal Server Ready!\n");
        printf("  Web Chat UI : http://127.0.0.1:%d/\n", port);
        printf("  OpenAI API  : http://127.0.0.1:%d/v1/chat/completions\n", port);
        printf("  Press Ctrl+C to stop.\n");
        printf("================================================================\n\n");
        fflush(stdout);

        if (open_browser) {
            std::string url = "http://127.0.0.1:" + std::to_string(port) + "/";
#ifdef _WIN32
            ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
#else
            if (getenv("DISPLAY") || getenv("WAYLAND_DISPLAY")) {
                pid_t pid = fork();
                if (pid == 0) {
                    execlp("xdg-open", "xdg-open", url.c_str(), (char*)nullptr);
                    _exit(127);
                }
            }
#endif
        }

        while (true) {
            NetSocket cs = accept(srv, nullptr, nullptr);
            if (cs == BAD_SOCKET) continue;
            std::thread([this, cs]() { handle_client(cs); }).detach();
        }
    }
};
