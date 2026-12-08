# Inicia o servico de Voz e Video (Estudio) em segundo plano no Colab. Chamado pela celula principal.
import os, subprocess, sys, time, re, threading, json, shutil
import requests

TOKEN = os.environ["STUDIO_TOKEN"]; REG = os.environ["STUDIO_REG"]
BASE = "https://raw.githubusercontent.com/Thi4gosch4uer/chat-ia/main/estudio/"
D = "/content/estudio"; VENV = "/content/vv"; PY = VENV + "/bin/python"
os.makedirs(D + "/out", exist_ok=True)
LOG = open(D + "/boot.log", "a", buffering=1)
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=LOG)
def sh(cmd, check=True):
    log("$", cmd[:140])
    r = subprocess.run(cmd, shell=True, stdout=LOG, stderr=subprocess.STDOUT)
    if check and r.returncode: raise RuntimeError("falhou: " + cmd[:80])
    return r.returncode

for f in ("compose.py", "studio.py", "llm_boot.py"):
    for k in range(3):
        try:
            t = requests.get(BASE + f + "?t=" + str(int(time.time())), timeout=30); t.raise_for_status()
            open(D + "/" + f, "w").write(t.text); break
        except Exception as e:
            log("download", f, e); time.sleep(3)

if not os.path.exists(VENV + "/.ok"):
    sh("pip -q install uv")
    sh("apt-get -qq install -y espeak-ng ffmpeg fonts-dejavu-core", check=False)
    ok = False
    for pyv in (sys.executable, "3.11"):
        sh("rm -rf " + VENV, check=False)
        if sh(f"uv venv {VENV} --python {pyv}", check=False): continue
        if sh(f"uv pip install --python {PY} chatterbox-tts kokoro soundfile fastapi uvicorn requests pillow", check=False) == 0:
            ok = True; break
    if not ok: log("INSTALACAO FALHOU"); sys.exit(1)
    open(VENV + "/.ok", "w").write("1")
sh(f"uv pip install --python {PY} -U edge-tts", check=False)
log("ambiente pronto")
subprocess.Popen([sys.executable, D + "/llm_boot.py"], env=dict(os.environ), stdout=open(D + "/llm.log", "a"), stderr=subprocess.STDOUT)

# Editor de fotos (FLUX Kontext): ambiente proprio para nao mexer na voz; instala em segundo plano
def editor_boot():
    try:
        VE = "/content/ve"; PE = VE + "/bin/python"
        t = requests.get(BASE + "editor.py?t=" + str(int(time.time())), timeout=30); t.raise_for_status()
        open(D + "/editor.py", "w").write(t.text)
        if not os.path.exists(VE + "/.ok"):
            sh("rm -rf " + VE, check=False)
            sh(f"uv venv {VE} --python {sys.executable}")
            sh(f"uv pip install --python {PE} torch torchvision diffusers transformers accelerate gguf sentencepiece protobuf bitsandbytes huggingface_hub pillow numpy fastapi uvicorn requests")
            open(VE + "/.ok", "w").write("1")
        subprocess.Popen([PE, D + "/editor.py"], env=dict(os.environ, STUDIO_TOKEN=TOKEN, EDIT_DIR=D, HF_HUB_ENABLE_HF_TRANSFER="0", PYTHONUNBUFFERED="1"),
                         stdout=open(D + "/edit.log", "a"), stderr=subprocess.STDOUT)
        log("editor iniciado")
    except Exception as e:
        log("editor falhou", e)
threading.Thread(target=editor_boot, daemon=True).start()

env = dict(os.environ, STUDIO_TOKEN=TOKEN, STUDIO_OUT=D + "/out", STUDIO_PORT="8001", PYTHONUNBUFFERED="1")
subprocess.Popen([PY, D + "/studio.py"], env=env, stdout=open(D + "/studio.log", "a"), stderr=subprocess.STDOUT)

CF = "/content/cf_studio"
if not os.path.exists(CF):
    sh(f"curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o {CF} && chmod +x {CF}")
p = subprocess.Popen([CF, "tunnel", "--url", "http://localhost:8001", "--no-autoupdate"], stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
url = {"v": None}
def rd():
    for line in p.stderr:
        m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if m: url["v"] = m.group(0)
threading.Thread(target=rd, daemon=True).start()
while True:
    if url["v"]:
        try:
            r = requests.post(REG, json={"token": TOKEN, "url": url["v"], "kind": "studio"}, timeout=20); log("registro", r.status_code)
        except Exception as e:
            log("registro erro", e)
    time.sleep(240 if url["v"] else 3)
