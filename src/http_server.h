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
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

// Minimal JSON helpers for OpenAI API requests/responses
namespace JsonUtil {

static std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static bool extract_bool(const std::string& body, const char* key, bool def) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    p++;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) p++;
    if (body.compare(p, 4, "true") == 0) return true;
    if (body.compare(p, 5, "false") == 0) return false;
    return def;
}

static double extract_num(const std::string& body, const char* key, double def) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    p++;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) p++;
    char* endp = nullptr;
    double v = strtod(body.c_str() + p, &endp);
    return (endp != body.c_str() + p) ? v : def;
}

static std::string extract_str(const std::string& body, const char* key, const std::string& def = "") {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    p++;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) p++;
    if (p >= body.size() || body[p] != '"') return def;
    return Neutrino2Tokenizer::parse_json_string(body.data(), body.size(), p);
}

static std::vector<ChatMessage> extract_messages(const std::string& body) {
    std::vector<ChatMessage> msgs;
    size_t p = body.find("\"messages\"");
    if (p == std::string::npos) return msgs;
    p = body.find('[', p);
    if (p == std::string::npos) return msgs;
    p++;
    int depth = 1;
    while (p < body.size() && depth > 0) {
        if (body[p] == '[') { depth++; p++; continue; }
        if (body[p] == ']') { depth--; p++; continue; }
        if (body[p] == '{' && depth == 1) {
            // Find matching '}' respecting strings
            size_t start = p;
            int od = 0;
            bool in_str = false;
            while (p < body.size()) {
                char c = body[p++];
                if (in_str) {
                    if (c == '\\' && p < body.size()) p++;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') od++;
                    else if (c == '}') { od--; if (od == 0) break; }
                }
            }
            std::string obj = body.substr(start, p - start);
            ChatMessage m;
            m.role = extract_str(obj, "role", "user");
            m.content = extract_str(obj, "content", "");
            m.reasoning = extract_str(obj, "reasoning_content", "");
            msgs.push_back(std::move(m));
        } else {
            p++;
        }
    }
    return msgs;
}

} // namespace JsonUtil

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

    // Prefix KV cache tracking: if new prompt starts with exact previous tokens, reuse KV!
    std::vector<uint32_t> cached_tokens;

    static void send_all(NetSocket s, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int n = (int)send(s, data + sent, (int)std::min<size_t>(len - sent, 65536), SEND_FLAGS);
            if (n <= 0) break;
            sent += (size_t)n;
        }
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
                    size_t cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < hdr_end) {
                        content_len = strtoull(req.c_str() + cl + 15, nullptr, 10);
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
            const char* kvl = (eng.kv_mode == KV_FP16) ? "fp16" : (eng.kv_mode == KV_Q8 ? "q8" : "q4");
            char j[512];
            snprintf(j, sizeof(j),
                "{\"status\":\"ok\",\"model\":\"neutrino-2\",\"gpu\":\"%s\",\"sm\":\"sm_%d%d\","
                "\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f,\"kv_mode\":\"%s\",\"max_seq\":%d}",
                JsonUtil::escape(eng.gpu.info.name).c_str(),
                eng.gpu.info.cc_major, eng.gpu.info.cc_minor,
                eng.gpu.vram_allocated / 1048576.0,
                eng.gpu.info.total_vram / 1048576.0,
                kvl, eng.max_seq);
            send_http(cs, "200 OK", "application/json", j);
            close_net_socket(cs); return;
        }
        if (method == "GET" && path == "/v1/models") {
            send_http(cs, "200 OK", "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":\"neutrino-2\",\"object\":\"model\",\"owned_by\":\"fermion-research\"}]}");
            close_net_socket(cs); return;
        }
        if (method == "POST" && path == "/v1/chat/completions") {
            handle_chat_completion(cs, body);
            close_net_socket(cs); return;
        }

        send_http(cs, "404 Not Found", "application/json", "{\"error\":\"not found\"}");
        close_net_socket(cs);
    }

    void handle_chat_completion(NetSocket cs, const std::string& body) {
        std::lock_guard<std::mutex> lock(mu);

        auto msgs = JsonUtil::extract_messages(body);
        bool stream = JsonUtil::extract_bool(body, "stream", false);
        float temp = (float)JsonUtil::extract_num(body, "temperature", 0.6);
        float top_p = (float)JsonUtil::extract_num(body, "top_p", 0.95);
        int top_k = (int)JsonUtil::extract_num(body, "top_k", 64);
        int max_tokens = (int)JsonUtil::extract_num(body, "max_tokens", 2048);
        std::string effort = JsonUtil::extract_str(body, "reasoning_effort", "medium");

        std::string prompt_str = Neutrino2Tokenizer::format_chat(msgs, effort);
        auto prompt_ids = tok.encode(prompt_str);
        if (prompt_ids.empty()) {
            send_http(cs, "400 Bad Request", "application/json", "{\"error\":\"empty prompt\"}");
            return;
        }

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            send_all(cs, hdr.data(), hdr.size());
        }

        std::vector<float> logits(Neutrino2Engine::VOCAB);
        std::mt19937 rng((uint32_t)std::chrono::steady_clock::now().time_since_epoch().count());

        auto t0 = std::chrono::steady_clock::now();
        size_t reused_toks = 0;
        uint32_t cur_tok = eng.prefill(prompt_ids, (temp > 1e-4f) ? logits.data() : nullptr, true, &reused_toks);
        if (temp > 1e-4f) {
            cur_tok = Neutrino2Engine::sample_logits(logits, temp, top_p, top_k, {}, 1.0f, rng);
        }
        auto t_first = std::chrono::steady_clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();

        bool in_thinking = false;
        std::string full_content, full_reasoning;
        std::vector<uint32_t> recent;
        int dec_toks = 0;

        auto emit_sse = [&](const std::string& field, const std::string& piece) {
            if (!stream || piece.empty()) return;
            std::string ev = "data: {\"id\":\"chatcmpl-n2\",\"object\":\"chat.completion.chunk\",\"model\":\"neutrino-2\","
                             "\"choices\":[{\"index\":0,\"delta\":{\"" + field + "\":\"" + JsonUtil::escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
            send_all(cs, ev.data(), ev.size());
        };

        auto t_dec0 = std::chrono::steady_clock::now();
        for (int step = 0; step < max_tokens; ++step) {
            if (cur_tok == Neutrino2Tokenizer::EOS_ID) break;
            if (cur_tok == Neutrino2Tokenizer::CONTENT_THINK_ID) {
                in_thinking = true;
            } else if (cur_tok == Neutrino2Tokenizer::CONTENT_TEXT_ID) {
                in_thinking = false;
            } else if (cur_tok == Neutrino2Tokenizer::END_MSG_ID) {
                if (in_thinking) in_thinking = false;
            } else if (cur_tok < 199998) {
                std::string piece = tok.decode_token(cur_tok);
                if (in_thinking) { full_reasoning += piece; emit_sse("reasoning_content", piece); }
                else { full_content += piece; emit_sse("content", piece); }
            }

            if (eng.pos + 1 >= eng.max_seq) break;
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

        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        double dec_tps = (dec_toks > 0 && dec_ms > 0.1) ? (dec_toks * 1000.0 / dec_ms) : 0.0;

        if (stream) {
            char fin[512];
            snprintf(fin, sizeof(fin),
                "data: {\"id\":\"chatcmpl-n2\",\"object\":\"chat.completion.chunk\",\"model\":\"neutrino-2\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                "\"timings\":{\"ttft_ms\":%.1f,\"decode_tokens\":%d,\"decode_tps\":%.2f}}\n\n"
                "data: [DONE]\n\n",
                ttft_ms, dec_toks, dec_tps);
            send_all(cs, fin, strlen(fin));
        } else {
            std::ostringstream oss;
            oss << "{\"id\":\"chatcmpl-n2\",\"object\":\"chat.completion\",\"model\":\"neutrino-2\","
                << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << JsonUtil::escape(full_content) << "\"";
            if (!full_reasoning.empty()) {
                oss << ",\"reasoning_content\":\"" << JsonUtil::escape(full_reasoning) << "\"";
            }
            oss << "},\"finish_reason\":\"stop\"}],"
                << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                << ",\"completion_tokens\":" << dec_toks
                << ",\"total_tokens\":" << (prompt_ids.size() + dec_toks) << "}}";
            send_http(cs, "200 OK", "application/json", oss.str());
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
