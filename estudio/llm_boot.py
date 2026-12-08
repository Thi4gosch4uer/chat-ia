# IA de texto sem censura (Qwen3 14B abliterated) rodando de graca na GPU do Colab, via Ollama.
# Iniciada pelo boot.py em segundo plano. Se falhar, nao atrapalha voz/video/imagem.
import os, subprocess, time, re, threading, json, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import requests

TOKEN = os.environ["STUDIO_TOKEN"]; REG = os.environ["STUDIO_REG"]
MODEL = "hf.co/mradermacher/Qwen3-14B-abliterated-GGUF:Q4_K_M"
D = "/content/estudio"
LOG = open(D + "/llm_boot.log", "a", buffering=1)
def log(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG)
def sh(cmd, check=False):
    log("$", cmd[:150])
    r = subprocess.run(cmd, shell=True, stdout=LOG, stderr=subprocess.STDOUT)
    if check and r.returncode: raise RuntimeError("falhou: " + cmd[:80])
    return r.returncode

# espera o boot.py terminar de instalar as coisas dele (evita briga de apt/pip)
for _ in range(360):
    if os.path.exists("/content/vv/.ok"): break
    time.sleep(5)

if sh("which ollama") != 0:
    sh("apt-get -qq install -y zstd", False)
    sh("curl -fsSL https://ollama.com/install.sh | sh", True)
env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_KEEP_ALIVE="3m",
           OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1")
subprocess.Popen(["ollama", "serve"], env=env, stdout=open(D + "/ollama.log", "a"), stderr=subprocess.STDOUT)
for _ in range(60):
    try: urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=2); break
    except Exception: time.sleep(2)
log("ollama no ar; baixando modelo")
sh("ollama pull " + MODEL, True)
log("modelo pronto")
try:
    _t = requests.get("https://raw.githubusercontent.com/Thi4gosch4uer/chat-ia/main/estudio/dev_worker.py?t=" + str(int(time.time())), timeout=30); _t.raise_for_status()
    open(D + "/dev_worker.py", "w").write(_t.text)
    subprocess.Popen(["python3", D + "/dev_worker.py"], env=dict(os.environ), stdout=open(D + "/dev.log", "a"), stderr=subprocess.STDOUT)
    log("worker do Programador iniciado")
except Exception as e:
    log("worker do Programador falhou", e)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send(200, {"ok": True, "model": MODEL})
    def do_POST(self):
        if self.headers.get("X-Token") != TOKEN: return self._send(401, {"error": "token"})
        try:
            n = int(self.headers.get("Content-Length", "0")); body = json.loads(self.rfile.read(n) or b"{}")
            msgs = body.get("messages") or []
            r = requests.post("http://127.0.0.1:11434/api/chat", json={
                "model": MODEL, "messages": msgs, "stream": False, "think": False, "keep_alive": "3m",
                "options": {"num_ctx": 16384, "num_predict": int(body.get("max_tokens", 900)),
                            "temperature": float(body.get("temperature", 0.6)), "top_p": 0.9}}, timeout=130)
            j = r.json()
            txt = (j.get("message") or {}).get("content", "")
            txt = re.sub(r"<think>[\s\S]*?</think>", "", txt).strip()
            if not txt: return self._send(500, {"error": str(j)[:200]})
            self._send(200, {"reply": txt})
        except Exception as e:
            self._send(500, {"error": str(e)[:200]})

threading.Thread(target=lambda: ThreadingHTTPServer(("127.0.0.1", 8002), H).serve_forever(), daemon=True).start()

CF = "/content/cf_llm"
if not os.path.exists(CF):
    if os.path.exists("/content/cf_studio"): sh("cp /content/cf_studio " + CF)
    else: sh(f"curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o {CF} && chmod +x {CF}")
p = subprocess.Popen([CF, "tunnel", "--url", "http://localhost:8002", "--no-autoupdate"], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
url = {"v": None}
def rd():
    for line in p.stderr:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m: url["v"] = m.group(0)
threading.Thread(target=rd, daemon=True).start()
while True:
    if url["v"]:
        try:
            r = requests.post(REG, json={"token": TOKEN, "url": url["v"], "kind": "llm"}, timeout=20); log("registro", r.status_code)
        except Exception as e:
            log("registro erro", e)
    time.sleep(240 if url["v"] else 3)
