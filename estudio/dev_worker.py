# Programador: cria, testa, corrige e empacota programas num ambiente isolado (o proprio Colab), com internet.
# Iniciado pelo llm_boot.py depois que o modelo (Qwen) esta pronto. Conversa com o site pela funcao "dev" (sem tunel).
import os, sys, time, json, re, subprocess, shutil, base64, zipfile, io, traceback, html as _html
import requests

TOKEN = os.environ["STUDIO_TOKEN"]
API = os.environ["STUDIO_REG"].replace("gpu-register", "dev")
MODEL = "hf.co/mradermacher/Qwen3-14B-abliterated-GGUF:Q4_K_M"
WORK = "/content/dev"; PROJ = WORK + "/projeto"
HDR = {"x-token": TOKEN, "Content-Type": "application/json"}
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
os.makedirs(WORK, exist_ok=True)
LOG = open(WORK + "/worker.log", "a", buffering=1)
def log(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG)

def api(action, **kw):
    r = requests.post(API, json={"action": action, **kw}, headers=HDR, timeout=120)
    return r.json()

SYSTEM = """You are an autonomous senior software engineer working inside a Linux sandbox (Python 3, Node.js, git, pip, npm) WITH internet access. The user's request is in Portuguese. You build the program in the current directory (the project folder). Nothing is asked back to the user: decide and deliver.

Each turn you must answer with exactly ONE tool call in this plain format (no JSON, no extra commentary):

TOOL: write
PATH: relative/path/file.py
CONTENT:
<full file content>
<<<END>>>

TOOL: bash
CMD: <shell command, runs in the project folder, 120 s limit>
<<<END>>>

TOOL: search
ARG: <web search query>

TOOL: github
ARG: <query to search GitHub repositories>

TOOL: fetch
ARG: <url of a web page, API doc or raw file to read>

TOOL: done
SUMMARY: <summary IN PORTUGUESE: what was built, how to run it, what was tested>
<<<END>>>

Rules: write complete files (never placeholders). Install libraries with pip/npm when needed. ALWAYS run the program or its tests with bash and fix every error before calling done. Create README.md (how to install and run, in Portuguese) and requirements.txt (or package.json). Use search/github/fetch when you need a library, an API or documentation. Call done only after a successful test run. Keep each turn short."""

def llm(msgs):
    r = requests.post("http://127.0.0.1:11434/api/chat", json={
        "model": MODEL, "messages": msgs, "stream": False, "think": False, "keep_alive": "5m",
        "options": {"num_ctx": 16384, "num_predict": 2200, "temperature": 0.3, "top_p": 0.9}}, timeout=290)
    j = r.json()
    t = (j.get("message") or {}).get("content", "")
    t = re.sub(r"<think>[\s\S]*?</think>", "", t).strip()
    if not t: raise RuntimeError("a IA nao respondeu: " + str(j)[:150])
    return t

def parse(t):
    m = re.search(r"TOOL:\s*(\w+)", t)
    if not m: return None
    tool = m.group(1).lower(); rest = t[m.end():]
    rest = rest.split("<<<END>>>")[0]
    if tool == "write":
        p = re.search(r"PATH:\s*(.+)", rest); c = re.search(r"CONTENT:[ \t]*\n", rest)
        if not p or not c: return None
        body = rest[c.end():]
        body = re.sub(r"^\s*```[\w+-]*\n", "", body); body = re.sub(r"\n```\s*$", "\n", body)
        return {"tool": "write", "path": p.group(1).strip().strip("`'\""), "content": body}
    if tool == "bash":
        c = re.search(r"CMD:\s*([\s\S]+)", rest)
        return {"tool": "bash", "cmd": c.group(1).strip().strip("`")} if c else None
    if tool in ("search", "github", "fetch"):
        a = re.search(r"ARG:\s*(.+)", rest)
        return {"tool": tool, "arg": a.group(1).strip()} if a else None
    if tool == "done":
        s = re.search(r"SUMMARY:\s*([\s\S]+)", rest)
        return {"tool": "done", "summary": (s.group(1).strip() if s else rest.strip())[:2500]}
    return None

def tool_search(q):
    r = requests.post("https://html.duckduckgo.com/html/", data={"q": q}, headers=UA, timeout=30)
    out = []
    for m in re.finditer(r'class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)</a>[\s\S]*?class="result__snippet"[^>]*>([\s\S]*?)</a>', r.text):
        u = m.group(1)
        mm = re.search(r"uddg=([^&]+)", u)
        if mm:
            from urllib.parse import unquote
            u = unquote(mm.group(1))
        strip = lambda s: _html.unescape(re.sub(r"<[^>]+>", "", s)).strip()
        out.append(f"- {strip(m.group(2))}\n  {u}\n  {strip(m.group(3))[:200]}")
        if len(out) >= 7: break
    return "\n".join(out) or "(sem resultados)"

def tool_github(q):
    r = requests.get("https://api.github.com/search/repositories", params={"q": q, "per_page": 7, "sort": "stars"}, headers={"Accept": "application/vnd.github+json", **UA}, timeout=30)
    j = r.json()
    return "\n".join(f"- {i['full_name']} ({i['stargazers_count']} estrelas) {i.get('description') or ''}\n  {i['html_url']}" for i in j.get("items", [])) or str(j)[:300]

def tool_fetch(u):
    r = requests.get(u, headers=UA, timeout=30)
    t = r.text
    if "html" in r.headers.get("content-type", "") or t.lstrip().startswith("<"):
        t = re.sub(r"<(script|style|noscript)[\s\S]*?</\1>", " ", t)
        t = _html.unescape(re.sub(r"<[^>]+>", " ", t)); t = re.sub(r"[ \t]+", " ", t); t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()[:6000]

def safe_path(p):
    full = os.path.normpath(os.path.join(PROJ, p))
    if not full.startswith(PROJ + os.sep) and full != PROJ: raise ValueError("caminho fora da pasta do projeto")
    return full

def run(call):
    t = call["tool"]
    if t == "write":
        f = safe_path(call["path"]); os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "w", encoding="utf-8").write(call["content"])
        return "write", call["path"] + f" ({len(call['content'])} caracteres)", "arquivo salvo"
    if t == "bash":
        try:
            r = subprocess.run(call["cmd"], shell=True, cwd=PROJ, capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONUNBUFFERED="1", DEBIAN_FRONTEND="noninteractive"))
            out = (r.stdout + r.stderr)[-3500:]
            return "bash", call["cmd"][:300], f"codigo de saida {r.returncode}\n{out}"
        except subprocess.TimeoutExpired as e:
            return "bash", call["cmd"][:300], "TEMPO ESGOTADO (120 s). Rode em segundo plano ou teste algo menor.\n" + str((e.stdout or b"")[-800:])
    if t == "search": return "search", call["arg"], tool_search(call["arg"])
    if t == "github": return "github", call["arg"], tool_github(call["arg"])
    if t == "fetch": return "fetch", call["arg"], tool_fetch(call["arg"])
    raise ValueError("ferramenta desconhecida")

def make_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(PROJ):
            dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", "__pycache__", "venv", ".venv", ".cache")]
            for f in files:
                if f.endswith((".pyc", ".pyo")): continue
                full = os.path.join(root, f)
                if os.path.getsize(full) > 2_000_000: continue
                z.write(full, os.path.relpath(full, PROJ))
    return buf.getvalue()

def trim(msgs):
    out = [msgs[0], msgs[1]]
    rest = msgs[2:]
    for i, m in enumerate(rest):
        c = m["content"]
        if i < len(rest) - 6 and len(c) > 700: c = c[:500] + "\n...(cortado)..."
        out.append({"role": m["role"], "content": c})
    return out

def job(j):
    jid, goal, mx = j["id"], j["goal"], int(j.get("max_steps", 30))
    shutil.rmtree(PROJ, ignore_errors=True); os.makedirs(PROJ)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Pedido do usuario:\n" + goal}]
    bad = 0
    try:
        for n in range(1, mx + 1):
            reply = llm(trim(msgs))
            call = parse(reply)
            if not call:
                bad += 1
                if bad > 4: api("finish", job_id=jid, status="error", error="A IA nao seguiu o formato de ferramentas."); return
                msgs += [{"role": "assistant", "content": reply[:1500]}, {"role": "user", "content": "FORMAT ERROR. Answer with exactly one tool call using the TOOL: format."}]
                continue
            if call["tool"] == "done":
                zb = make_zip()
                if len(zb) > 3_500_000: api("finish", job_id=jid, status="error", error="O projeto ficou grande demais para o zip (" + str(len(zb) // 1000) + " KB).", result=call["summary"]); return
                s = api("step", job_id=jid, kind="done", detail="Empacotando o zip...")
                api("finish", job_id=jid, status="done", result=call["summary"], zip_b64=base64.b64encode(zb).decode())
                return
            try: kind, label, res = run(call)
            except Exception as e: kind, label, res = call["tool"], str(call.get("arg") or call.get("path") or call.get("cmd"))[:200], "ERRO: " + str(e)[:400]
            s = api("step", job_id=jid, kind=kind, detail=label + "\n\n" + res[:1200])
            if s.get("stop"): api("finish", job_id=jid, status="stopped", result="Parado por voce."); return
            msgs += [{"role": "assistant", "content": reply[:3500]}, {"role": "user", "content": "RESULT:\n" + res[:3000]}]
        api("finish", job_id=jid, status="error", error=f"Cheguei ao limite de {mx} passos sem terminar.")
    except Exception as e:
        traceback.print_exc(file=LOG)
        try: api("finish", job_id=jid, status="error", error=str(e)[:400])
        except Exception: pass

log("worker iniciado")
while True:
    try:
        r = api("claim", info="qwen pronto")
        if r.get("job"): job(r["job"])
        else: time.sleep(3)
    except Exception as e:
        log("erro", e); time.sleep(6)
