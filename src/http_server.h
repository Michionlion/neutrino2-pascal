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
#include <sys/select.h>
#include <poll.h>
#include <sys/time.h>
#include <fcntl.h>
using NetSocket = int;
static constexpr NetSocket BAD_SOCKET = -1;
static inline void close_net_socket(NetSocket s) { close(s); }
static constexpr int SEND_FLAGS = MSG_NOSIGNAL;
#endif
#include "n2_engine.h"
#include "n2_prefix_cache.h"
#include "slot_queue.h"
#include "state_store.h"
#include "bpe_tokenizer.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "json.h"
#include "chat_format.h"
#include "reply_rules.h"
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
        size_t first = std::string::npos, end = std::string::npos;      // the one that is complete first, however the text is cut into pieces
        for (const auto& st : stops) {
            const size_t at = pending.find(st);
            if (at != std::string::npos && (at + st.size() < end || (at + st.size() == end && at < first))) { first = at; end = at + st.size(); }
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
<title>Neutrino-2</title>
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
  <div class="credit">Powered by Neutrino, Fermion Research · OpenAI API at /v1/chat/completions</div>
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
    if (!resp.ok) throw new Error((await resp.json()).error?.message || resp.statusText);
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
    PrefixCache& cache;
    using Caches = std::vector<std::unique_ptr<PrefixCache>>;
    const Caches& slots;
    const uint64_t resident;
    SlotQueue queue;
    HttpServer(Neutrino2Tokenizer& t, const Caches& all, uint64_t bytes)
        : eng(all.at(0)->eng), tok(t), cache(*all[0]), slots(all), resident(bytes), queue(all.size()) {}
    int port = 8080;
    // Used where a request does not say. max_tokens < 0: as many as the context has room for.
    struct { double temp = 0.6, top_p = 0.95, top_k = 64, max_tokens = -1; json::Value effort; } defaults;
    static constexpr size_t MAX_BODY = 8u << 20;        // far more text than any context holds
    static constexpr size_t MAX_BODY_VISION = 48u << 20;
    static constexpr size_t MAX_PICTURES = 256;
    std::mutex known_mu;
    std::set<uint64_t> known_pictures;                  // digests of those that could be decoded

    static constexpr size_t MAX_HEADER = 64u << 10;
    static constexpr int MAX_CLIENTS = 64;
    static constexpr int TIMEOUT_S = 30;        // a client that neither sends nor reads for this long is dropped
    std::atomic<int> clients{ 0 };
    std::atomic<bool> stopping{ false };
    // The console/signal handler only sets a flag. The listening thread drains
    // clients and destroys the sessions on the thread that initialized CUDA.
    static inline std::atomic<bool> shutdown_requested{ false };

    struct Client {
        NetSocket s;
        bool interruptible = false;
        std::string cors;       // CORS header line, for pages served from this machine
        explicit Client(NetSocket sock) : s(sock) {}
        Client(const Client&) = delete;
        ~Client() { close_net_socket(s); }

        // On Windows, shutdown from the listener does not reliably cancel
        // another thread's blocking recv. Only wait if the socket would block.
        void allow_stop() {
#ifdef _WIN32
            u_long yes = 1;
            if (ioctlsocket(s, FIONBIO, &yes) != 0)
#else
            const int flags = fcntl(s, F_GETFL, 0);
            if (flags < 0 || fcntl(s, F_SETFL, flags | O_NONBLOCK) != 0)
#endif
                throw std::runtime_error("cannot make client socket nonblocking");
            interruptible = true;
        }
        template<class Op>
        int transfer(bool writing, Op op) const {
            int n = op();
            if (n >= 0 || !interruptible) return n;
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(TIMEOUT_S);
            while (n < 0 && !shutdown_requested && std::chrono::steady_clock::now() < until) {
#ifdef _WIN32
                if (WSAGetLastError() != WSAEWOULDBLOCK) return -1;
                WSAPOLLFD p{ s, short(writing ? POLLWRNORM : POLLRDNORM), 0 };
                if (WSAPoll(&p, 1, 100) < 0) return -1;
#else
                if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return -1;
                pollfd p{ s, short(writing ? POLLOUT : POLLIN), 0 };
                if (poll(&p, 1, 100) < 0 && errno != EINTR) return -1;
#endif
                n = op();
            }
            return n;
        }
        int read(char* buf, int len) const {
            return transfer(false, [&] { return (int)recv(s, buf, len, 0); });
        }
        bool send_all(const std::string& data) const {
            size_t sent = 0;
            while (sent < data.size()) {
                const int bytes = (int)std::min<size_t>(data.size() - sent, 65536);
                int n = transfer(true, [&] { return (int)send(s, data.data() + sent, bytes, SEND_FLAGS); });
                if (n <= 0) return false;
                sent += (size_t)n;
            }
            return true;
        }
        void respond(const char* status, const char* ctype, const std::string& body) const {
            if (send_all(std::string("HTTP/1.1 ") + status + "\r\nContent-Type: " + ctype + "\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\n" + cors + "Connection: close\r\n\r\n"))
                send_all(body);
        }
        // OpenAI-shaped error body.
        void error(const char* status, const std::string& message, const char* type = "invalid_request_error",
                   const char* code = nullptr) const {
            respond(status, "application/json",
                    "{\"error\":{\"message\":" + json::quote(message) + ",\"type\":\"" + type + "\",\"param\":null,\"code\":" +
                    (code ? std::string("\"") + code + "\"" : std::string("null")) + "}}");
        }
        // True once the client has closed its end.
        bool closed() const {
            fd_set readable;
            FD_ZERO(&readable);
#ifndef _WIN32
            if (s >= FD_SETSIZE) return false;
#endif
            FD_SET(s, &readable);
            timeval now = {};
            if (select((int)s + 1, &readable, nullptr, nullptr, &now) <= 0) return false;
            char c;
            return recv(s, &c, 1, MSG_PEEK) <= 0;       // 0: closed, -1: reset
        }
    };

    static std::string random_hex(std::mt19937_64& rng, int n) {
        static const char* hx = "0123456789abcdef";
        std::string s;
        for (int i = 0; i < n; ++i) s.push_back(hx[rng() & 15]);
        return s;
    }

    // Value of a header (name in lower case), "" if absent. `head` is the request line and headers.
    static std::string header(const std::string& head, const std::string& name) {
        for (size_t p = head.find("\r\n"); p != std::string::npos; p = head.find("\r\n", p + 2)) {
            const size_t from = p + 2, colon = from + name.size();
            if (colon < head.size() && head[colon] == ':' && chat::lower(head.substr(from, name.size())) == name)
                return chat::trim(head.substr(colon + 1, head.find("\r\n", from) - colon - 1));
        }
        return "";
    }

    static bool is_local_origin(const std::string& origin) {
        for (const char* host : { "http://localhost", "http://127.0.0.1", "http://[::1]" }) {
            const size_t n = strlen(host);
            if (origin.compare(0, n, host) == 0 && (origin.size() == n || origin[n] == ':')) return true;
        }
        return false;
    }

    void handle_client(Client& cs) {
        std::string head, body;
        char buf[16384];
        size_t head_end;
        while ((head_end = head.find("\r\n\r\n")) == std::string::npos) {
            if (head.size() > MAX_HEADER) { cs.error("431 Request Header Fields Too Large", "request headers too large"); return; }
            const int n = cs.read(buf, sizeof(buf));
            if (n <= 0) return;
            head.append(buf, (size_t)n);
        }
        body = head.substr(head_end + 4);
        head.resize(head_end);

        std::string method, path;
        std::istringstream(head) >> method >> path;
        path = path.substr(0, path.find('?'));

        // Pages from elsewhere must not use the server behind the user's back: they get no CORS headers, and the one kind of
        // POST browsers send without asking first (not JSON) is refused.
        if (const std::string origin = header(head, "origin"); is_local_origin(origin)) {
            cs.cors = "Access-Control-Allow-Origin: " + origin + "\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nVary: Origin\r\n";
        } else if (!origin.empty() && method == "POST" &&
                   chat::lower(header(head, "content-type")).rfind("application/json", 0) != 0) {
            cs.error("403 Forbidden", "cross-origin requests must send JSON");
            return;
        }

        if (!header(head, "transfer-encoding").empty()) { cs.error("411 Length Required", "send a Content-Length"); return; }
        const size_t content_len = strtoull(header(head, "content-length").c_str(), nullptr, 10);
        if (content_len > (eng.picture_tokens ? MAX_BODY_VISION : MAX_BODY)) { cs.error("413 Payload Too Large", "request body too large"); return; }
        if (body.size() < content_len && !header(head, "expect").empty()) cs.send_all("HTTP/1.1 100 Continue\r\n\r\n");
        while (body.size() < content_len) {
            const int n = cs.read(buf, sizeof(buf));
            if (n <= 0) return;
            body.append(buf, (size_t)n);
        }
        body.resize(content_len);

        if (method == "OPTIONS") {
            cs.respond("200 OK", "text/plain", "");
        } else if (method == "GET" && (path == "/" || path == "/index.html")) {
            cs.respond("200 OK", "text/html; charset=utf-8", EMBEDDED_WEB_UI);
        } else if (method == "GET" && path == "/health") {
            const auto& info = eng.gpu.info;
            const auto counts = queue.counts();
            char mem[128];
            snprintf(mem, sizeof(mem), "\"sm\":\"%s\",\"vram_used_mib\":%.1f,\"vram_total_mib\":%.1f", info.arch().c_str(),
                     resident / 1048576.0, info.total_vram / 1048576.0);
            cs.respond("200 OK", "application/json",
                       "{\"status\":\"ok\",\"model\":\"neutrino-2\",\"gpu\":" + json::quote(info.name) + "," + mem + ",\"kv_mode\":\"" +
                       kv_mode_name(eng.kv_mode) + "\",\"max_seq\":" + std::to_string(eng.max_seq) +
                       ",\"slots\":" + std::to_string(slots.size()) + ",\"busy_slots\":" + std::to_string(counts.active) +
                       ",\"queued_requests\":" + std::to_string(counts.waiting) + "}");
        } else if (method == "GET" && path == "/v1/models") {
            const std::string ctx = std::to_string(eng.max_seq);
            cs.respond("200 OK", "application/json",
                "{\"object\":\"list\",\"data\":[{\"id\":\"neutrino-2\",\"object\":\"model\",\"owned_by\":\"fermion-research\","
                "\"context_length\":" + ctx + ",\"max_model_len\":" + ctx + ",\"architecture\":{\"input_modalities\":[\"text\"" +
                (eng.picture_tokens ? ",\"image\"" : "") + "],\"output_modalities\":[\"text\"]}}]}");
        } else if (method == "POST" && path == "/v1/chat/completions") {
            bool response_started = false;      // the SSE headers are out: an error can only be reported as an event
            bool gpu_failed = false;
            try {
                handle_chat_completion(cs, body, response_started, gpu_failed);
            } catch (const std::exception& e) {
                fprintf(stderr, "[server] request failed: %s\n", e.what());
                if (response_started) cs.send_all("data: {\"error\":{\"message\":" + json::quote(e.what()) + ",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n");
                else cs.error("500 Internal Server Error", e.what(), "server_error");
            }
            if (gpu_failed) {
                fprintf(stderr, "[server] the GPU context is gone and nothing will work until a restart: exiting\n");
                std::_Exit(1);
            }
        } else {
            cs.respond("404 Not Found", "application/json", "{\"error\":\"not found\"}");
        }
    }

    // Damaged pictures are to be found before the reply starts. Those of earlier turns come again with every request: they are decoded only if
    // the prefix cache no longer covers them.
    const image::Picture& add_picture(image::Album& album, const std::string& url) {
        image::Picture p = image::Picture::from_url(url, eng.picture_tokens, cache.store ? eng.vision->cache_key() : 0);
        { std::lock_guard<std::mutex> lock(known_mu); if (known_pictures.count(p.digest)) return album.add(std::move(p)); }
        p.decode();
        if (album.pictures.size() >= 8) std::vector<uint8_t>().swap(p.rgb);     // many new ones at once: decode the later ones again when needed
        std::lock_guard<std::mutex> lock(known_mu);
        known_pictures.insert(p.digest);
        return album.add(std::move(p));
    }

    void handle_chat_completion(Client& cs, const std::string& body, bool& response_started, bool& gpu_failed) {
        // ---- Parse and validate the request before requesting a slot ----
        json::Value req;
        try {
            req = json::parse(body);
        } catch (const json::ParseError& e) {
            cs.error("400 Bad Request", e.what());
            return;
        }
        if (!req.is_object()) { cs.error("400 Bad Request", "request body must be a JSON object"); return; }
        const json::Value* messages = req.get("messages");
        if (!messages || !messages->is_array()) { cs.error("400 Bad Request", "'messages' must be an array"); return; }

        bool stream = req.get_bool("stream", false);
        bool include_usage = false;
        if (const json::Value* so = req.find("stream_options")) include_usage = so->get_bool("include_usage", false);
        float temp = (float)req.get_number("temperature", defaults.temp);
        float top_p = (float)req.get_number("top_p", defaults.top_p);
        const int top_k = (int)std::clamp(req.get_number("top_k", defaults.top_k), 0.0, (double)Neutrino2Engine::VOCAB);
        const double rep_penalty = req.get_number("repetition_penalty", 1.05);
        if (!(rep_penalty >= 1 && rep_penalty <= 2)) { cs.error("400 Bad Request", "'repetition_penalty' must be between 1 and 2"); return; }
        const double max_tok_d = req.get_number("max_completion_tokens", req.get_number("max_tokens", defaults.max_tokens));    // < 0: no limit
        if (max_tok_d >= 0 && max_tok_d < 1) { cs.error("400 Bad Request", "'max_tokens' must be at least 1"); return; }
        int reasoning_budget;
        try { reasoning_budget = ReplyRules::reasoning_budget(req); }
        catch (const std::invalid_argument& e) { cs.error("400 Bad Request", e.what()); return; }
        bool parallel_tool_calls = req.get_bool("parallel_tool_calls", true);

        // Reasoning effort: chat_template_kwargs > reasoning_effort > reasoning {enabled, effort}.
        json::Value effort_v = defaults.effort, thinking_v;
        chat::Options opts;
        if (const json::Value* r = req.find("reasoning"); r && r->is_object()) {
            if (r->get_bool("enabled", true) == false) effort_v = json::Value::make_string("none");
            else if (const json::Value* e = r->find("effort")) effort_v = *e;
        }
        if (const json::Value* e = req.find("reasoning_effort")) effort_v = *e;
        if (const json::Value* k = req.find("chat_template_kwargs"); k && k->is_object()) {
            if (const json::Value* e = k->find("reasoning_effort")) effort_v = *e;
            if (const json::Value* t = k->get("enable_thinking")) thinking_v = *t;
            if (const json::Value* identity = k->get("add_default_identity")) {   // explicit null is invalid
                if (!identity->is_bool()) {
                    cs.error("400 Bad Request", "'chat_template_kwargs.add_default_identity' must be a boolean");
                    return;
                }
                opts.add_default_identity = identity->b;
            }
        }
        const auto off = json::Value::make_bool(false);
        opts.reasoning_effort = &effort_v;
        opts.enable_thinking = reasoning_budget == 0 ? &off : &thinking_v;

        const json::Value* tools = req.find("tools");
        if (tools && !tools->is_array()) { cs.error("400 Bad Request", "'tools' must be an array"); return; }
        ReplyRules rules(tok);
        std::string only;       // tool_choice names a function
        if (const json::Value* tc = req.find("tool_choice")) {
            const json::Value* fn = tc->get("function");
            only = fn ? fn->get_string("name") : "";
            if (tc->is_string() && tc->str == "none") rules.no_calls = true;      // the tools stay in the prompt, so that it still begins like the other ones
            else if (!only.empty() || (tc->is_string() && tc->str == "required")) {
                opts.must_call = rules.must_call = true;
                parallel_tool_calls &= only.empty();        // a named function is called once
            }
            else if (!tc->is_string() || tc->str != "auto") { cs.error("400 Bad Request", "'tool_choice' must be none, auto, required, or a function"); return; }
        }
        if (tools && !rules.no_calls) for (const auto& t : tools->arr) {
            const json::Value* fn = chat::function_of(t);
            if (const std::string name = fn->get_string("name"); !name.empty() && (only.empty() || name == only)) rules.add_tool(name, fn->get("parameters"));
        }
        if (rules.must_call && !rules.active_tools()) {
            cs.error("400 Bad Request", only.empty() ? "'tool_choice' needs 'tools'" : "'tool_choice' names a function that is not in 'tools': " + only);
            return;
        }
        if (const json::Value* rf = req.find("response_format")) {
            const std::string type = rf->get_string("type");
            const json::Value* named = rf->find("json_schema");
            const json::Value* schema = type == "json_schema" ? (named ? named->find("schema") : nullptr) : rf->find("schema");
            if (type != "text" && type != "json_object" && !(type == "json_schema" && schema)) {
                cs.error("400 Bad Request", "'response_format' must be text, json_object, or json_schema with a schema");
                return;
            }
            try {
                if (type != "text") rules.answer.emplace(schema);
            } catch (const JsonGuide::SchemaError& e) {
                cs.error("400 Bad Request", std::string("Invalid schema for response_format: ") + e.what());
                return;
            }
        }
        if (req.get_number("n", 1) != 1) { cs.error("400 Bad Request", "'n' greater than 1 is not supported"); return; }
        if (req.get_bool("logprobs", false)) { cs.error("400 Bad Request", "'logprobs' is not supported"); return; }

        std::vector<std::string> stops;
        if (const json::Value* st = req.find("stop")) {
            if (st->is_string() && !st->str.empty()) stops.push_back(st->str);
            else if (st->is_array())
                for (const auto& x : st->arr) if (x.is_string() && !x.str.empty()) stops.push_back(x.str);
        }

        std::vector<const std::string*> image_urls;
        if (eng.picture_tokens) opts.images = &image_urls;
        image::Album album;
        std::vector<std::pair<uint32_t, int>> pictures;    // same image occurrences in either rendering
        auto encode_prompt = [&](const chat::Options& options, size_t& system_ids) {
            image_urls.clear();
            size_t system_end = 0;
            const auto prompt_str = chat::render(*messages, tools, options, &system_end);
            auto ids = tok.encode(prompt_str.substr(0, system_end));     // ends with a special token, so the halves do not interact
            system_ids = ids.size();
            if (image_urls.size() > MAX_PICTURES) throw image::Error("more than " + std::to_string(MAX_PICTURES) + " images");
            size_t next_image = 0;
            for (uint32_t id : tok.encode(prompt_str.substr(system_end))) {
                if (id != Neutrino2Tokenizer::IMAGE_ID) { ids.push_back(id); continue; }
                if (next_image == pictures.size()) {
                    const auto& p = add_picture(album, *image_urls.at(next_image));
                    pictures.emplace_back(p.first_id, p.tokens());
                }
                const auto [first, count] = pictures[next_image++];
                for (int i = 0; i < count; ++i) ids.push_back(first + (uint32_t)i);
            }
            return ids;
        };
        auto limit = [&](size_t prompt) {
            const int room = eng.max_seq - (int)prompt;
            return max_tok_d > 0 ? (int)std::min<double>(max_tok_d, room) : room;
        };
        size_t system_ids;
        std::vector<uint32_t> prompt_ids;
        try {
            prompt_ids = encode_prompt(opts, system_ids);
            // Only the tokenized prompt tells us how much context is left. If a thinking
            // header and one payload token won't fit, put the answer header in the prompt.
            if (reasoning_budget > 0 && !chat::suppress_thinking(opts) && ReplyRules::before_close(limit(prompt_ids.size())) < 3) {
                auto alt = opts;
                alt.enable_thinking = &off;
                size_t alt_system;
                auto ids = encode_prompt(alt, alt_system);
                if (ids.size() < (size_t)eng.max_seq) {
                    prompt_ids = std::move(ids);
                    system_ids = alt_system;
                    opts = alt;
                }
            }
        } catch (const chat::TemplateError& e) {
            cs.error("400 Bad Request", e.what());
            return;
        } catch (const image::Error& e) {
            cs.error("400 Bad Request", e.what());
            return;
        }
        if (prompt_ids.empty()) { cs.error("400 Bad Request", "empty prompt"); return; }
        if ((int)prompt_ids.size() >= eng.max_seq) {
            cs.error("400 Bad Request",
                       "This model's maximum context length is " + std::to_string(eng.max_seq) +
                       " tokens. However, your messages resulted in " + std::to_string(prompt_ids.size()) + " tokens.",
                       "invalid_request_error", "context_length_exceeded");
            return;
        }
        const int max_tokens = limit(prompt_ids.size());

        const json::Value* sd = req.find("seed");
        const bool seeded = sd && sd->is_number();
        const uint64_t seed = seeded ? (uint64_t)(int64_t)std::clamp(sd->num(), -9e18, 9e18) : 0;

        // The cache compares prompt tokens separately. Streaming, usage and request IDs don't change the reply.
        uint64_t key = 0;
        if (cache.store) {
            StateStore::Hash hash;
            auto mix = [&](auto x) { hash.update(&x, sizeof(x)); };
            mix(temp); mix(top_p); mix(top_k); mix(rep_penalty); mix(max_tok_d); mix(max_tokens);
            mix(seeded); if (seeded) mix(seed);
            mix(parallel_tool_calls); mix(chat::suppress_thinking(opts));
            const auto options = ReplyRules::replay_options(req);
            hash.update(options.data(), options.size());
            key = hash.finish();
        }

        // The prefix and reply key are scheduling hints only. PrefixCache still verifies the
        // checkpoint and picture identity before reusing any state.
        const auto labels = PrefixCache::picture_labels(prompt_ids, slots.size() > 1 ? &album : nullptr);
        auto lease = queue.take([&] { return stopping || cs.closed(); }, [&](size_t i) {
            return slots[i]->affinity({prompt_ids, labels}, key);
        });
        if (!lease || stopping) return;
        auto& cache = *slots[lease.index()];
        auto& eng = cache.eng;
        // A failed forward may have changed the rings. Only a saved state is trustworthy now.
        struct Request {
            Neutrino2Engine& e; SlotQueue::Lease& lease; bool& failed; int before = std::uncaught_exceptions();
            void release() { e.album = nullptr; lease.release(); }
            ~Request() {
                if (!lease) return;
                // A cancelled prefill can leave work queued. Don't publish the slot
                // while a kernel is still reading the old request's buffers.
                failed = e.gpu.lost();
                if (failed || std::uncaught_exceptions() > before) e.kv_tokens.clear();
                release();
            }
        } request{ eng, lease, gpu_failed };
        eng.gpu.make_current();
        eng.album = &album;

        std::mt19937_64 idrng((uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
        const std::string resp_id = "chatcmpl-" + random_hex(idrng, 24);
        const std::string created = std::to_string((long long)time(nullptr));
        const std::string chunk_head = "data: {\"id\":\"" + resp_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                       created + ",\"model\":\"neutrino-2\",\"choices\":[{\"index\":0,\"delta\":";
        bool client_gone = false, cut = false;
        auto send_event = [&](const std::string& ev) {
            if (client_gone || cut || cs.send_all(ev)) return;
            // Shutdown interrupts a write to a client that has paused. It did not leave, so its reply stays
            // resumable. The event may be half sent: nothing can follow it.
            (shutdown_requested && !cs.closed() ? cut : client_gone) = true;
        };

        if (stream) {
            const std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                + cs.cors + "Connection: close\r\n\r\n";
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
        if (prompt_ids.back() == Neutrino2Tokenizer::MESSAGE_MODEL_ID) parser.special(ToolCallParser::Special::MessageModel);
        parser.on_content = [&](const std::string& s) { emit_text("content", u8_content.push(stopper.push(s))); };
        // The decoder may already have accepted more tokens than the client will see.
        int reasoning_tokens = 0;
        parser.on_reasoning = [&](const std::string& s) {
            ++reasoning_tokens;
            emit_text("reasoning_content", u8_reasoning.push(s));
        };
        parser.on_tool_call = [&](const ToolCallParser::Call& c) {
            emit_text("content", u8_content.push(stopper.flush()));     // text before the call goes out before it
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
        std::mt19937 rng((uint32_t)(seeded ? seed : std::chrono::steady_clock::now().time_since_epoch().count()));

        auto t0 = std::chrono::steady_clock::now();
        size_t reused_toks = 0;
        TokenDecoder dec(eng, temp, top_p, top_k, rng, Neutrino2Tokenizer::EOS_ID);
        dec.rep_penalty = (float)rep_penalty;
        if (rules.active() || reasoning_budget >= 0) {
            rules.may_think = !chat::suppress_thinking(opts);
            for (size_t i = prompt_ids.size() - 2; i < prompt_ids.size() && !rules.may_think; ++i)      // the reply's beginning is in the prompt
                if (prompt_ids[i] == Neutrino2Tokenizer::MESSAGE_MODEL_ID || prompt_ids[i] == Neutrino2Tokenizer::CONTENT_TEXT_ID) rules.chosen(prompt_ids[i]);
            if (reasoning_budget >= 0) rules.limit_reasoning(reasoning_budget, max_tokens);
            dec.try_gpu = !rules.active();
            dec.allowed = [&](uint32_t t) { return rules.allowed(t); };
            dec.chosen = [&](uint32_t t) {
                rules.chosen(t);
                dec.forced = rules.forced_token();
            };
        }
        auto last_sign = t0;
        uint32_t cur_tok = cache.start(dec, prompt_ids, system_ids, &reused_toks, [&] {
            const auto now = std::chrono::steady_clock::now();
            if (stream && now - last_sign > std::chrono::seconds(10)) {     // an SSE comment, so that nobody takes a long read for a hang
                send_event(": reading the prompt\n\n");
                last_sign = now;
            }
            return !client_gone && !cs.closed() && !stopping;
        }, key);
        if (cur_tok == Neutrino2Engine::CANCELLED) {
            fprintf(stderr, "[server] client disconnected after %d of %zu prompt tokens\n", eng.pos, prompt_ids.size());
            return;
        }
        auto t_first = std::chrono::steady_clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();

        int generated = 0, dec_toks = 0;
        const char* finish = "length";
        auto t_dec0 = std::chrono::steady_clock::now();
        while (true) {
            if (cur_tok == Neutrino2Tokenizer::EOS_ID || (rules.must_call && !calls.empty() && cur_tok == Neutrino2Tokenizer::CONTENT_TEXT_ID)) { finish = "stop"; break; }
            ++generated;
            if (cur_tok < 199998) parser.text(tok.decode_token(cur_tok));
            else {
                // A forced close can split a code point. Never join its unfinished bytes to another message.
                if (reasoning_budget >= 0 && cur_tok == Neutrino2Tokenizer::END_MSG_ID) u8_reasoning.pending.clear();
                parser.special(special_of(cur_tok));
            }
            if (stopper.hit) { finish = "stop"; break; }
            if (!parallel_tool_calls && !calls.empty()) { finish = "stop"; break; }
            if ((generated & 15) == 0 && cs.closed()) client_gone = true;
            if (client_gone || cut || stopping) break;
            if (generated >= max_tokens || (eng.pos + 1 >= eng.max_seq && dec.pending() == 0)) break;

            cur_tok = cache.next(dec, cur_tok, max_tokens - generated);
            dec_toks++;
        }
        if (stopping || cut) {
            cache.finish(dec, cur_tok, !client_gone && !cs.closed());
            return;
        }
        parser.finish();
        emit_text("content", u8_content.push(stopper.flush()));
        emit_text("content", u8_content.flush());
        emit_text("reasoning_content", u8_reasoning.flush());
        cache.finish(dec, cur_tok, cut);
        request.release();      // let another request use the engine during the final socket write
        if (!calls.empty() && std::string(finish) == "stop") finish = "tool_calls";

        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        double dec_tps = (dec_toks > 0 && dec_ms > 0.1) ? (dec_toks * 1000.0 / dec_ms) : 0.0;
        fprintf(stderr, "[server] %zu prompt tokens (%zu reused) in %.1f s, %d reply tokens at %.1f tok/s, %s\n", prompt_ids.size(), reused_toks,
                ttft_ms / 1000, generated, dec_tps, client_gone ? "client disconnected" : finish);
        if (client_gone || cut) return;

        std::string usage = "{\"prompt_tokens\":" + std::to_string(prompt_ids.size()) +
                            ",\"completion_tokens\":" + std::to_string(generated) +
                            (reasoning_budget >= 0 ? ",\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(reasoning_tokens) + "}" : "") +
                            ",\"total_tokens\":" + std::to_string(prompt_ids.size() + generated) +
                            ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(reused_toks) +
                            (opts.add_default_identity ? "" : ",\"default_identity_added\":false") + "}}";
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
            cs.respond("200 OK", "application/json", out);
        }
    }

    // Save the live conversation for the next start and end the process. A reply that is being generated is cut off.
    void stop() {
        stopping = true;
        try {
            if (queue.stop(std::chrono::seconds(8))) { eng.gpu.make_current(); cache.save_live(); }
        } catch (const std::exception& e) {
            fprintf(stderr, "[server] could not save the conversation: %s\n", e.what());
        }
        fflush(nullptr);
        std::_Exit(0);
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
#ifdef _WIN32
        // SO_REUSEADDR would let two servers share the port here.
        setsockopt(srv, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char*)&opt, sizeof(opt));
#else
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
#endif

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
        printf("  Neutrino-2 %s Server Ready!\n", n2_launch::Edition);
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
                signal(SIGCHLD, SIG_IGN);       // no zombie
                pid_t pid = fork();
                if (pid == 0) {
                    signal(SIGCHLD, SIG_DFL);
                    close(srv);
                    execlp("xdg-open", "xdg-open", url.c_str(), (char*)nullptr);
                    _exit(127);
                }
            }
#endif
        }

        while (!shutdown_requested) {
            if (slots.size() > 1) {
                // Check the stop flag even when no client is connecting.
#ifdef _WIN32
                fd_set fds;
                FD_ZERO(&fds);
                FD_SET(srv, &fds);
                timeval timeout = { 0, 100000 };
                if (select((int)srv + 1, &fds, nullptr, nullptr, &timeout) <= 0) continue;
#else
                pollfd fd{ srv, POLLIN, 0 };
                if (poll(&fd, 1, 100) <= 0) continue;
#endif
            }
            NetSocket cs = accept(srv, nullptr, nullptr);
            if (cs == BAD_SOCKET) {     // out of descriptors, for example
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                continue;
            }
#ifdef _WIN32
            const DWORD timeout = TIMEOUT_S * 1000;
#else
            const timeval timeout = { TIMEOUT_S, 0 };
#endif
            setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char*)&timeout, sizeof(timeout));
            setsockopt(cs, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeout, sizeof(timeout));
            if (clients >= MAX_CLIENTS) {
                Client(cs).error("503 Service Unavailable", "too many connections", "server_error");
                continue;
            }
            ++clients;
            try {
                std::thread([this, cs] {
                    try {
                        Client client(cs);
                        if (slots.size() > 1) client.allow_stop();
                        if (!stopping) handle_client(client);
                    } catch (const std::exception& e) {
                        fprintf(stderr, "[server] connection dropped: %s\n", e.what());
                    }
                    --clients;
                }).detach();
            } catch (const std::system_error&) {        // no more threads
                close_net_socket(cs);
                --clients;
            }
        }
        close_net_socket(srv);
        stopping = true;
        while (!queue.stop(std::chrono::seconds(5))) fprintf(stderr, "[server] waiting for active slots\n");
        while (clients.load() != 0) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        eng.gpu.make_current();
        for (const auto& c : slots) if (c->store) {
            // A failed save must not cost the other slots theirs.
            try { c->save_live(); }
            catch (const std::exception& e) { fprintf(stderr, "[server] could not save the conversation: %s\n", e.what()); }
        }
        printf("[server] All slots drained.\n");
        fflush(stdout);
    }
};
