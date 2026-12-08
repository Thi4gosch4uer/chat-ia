import os, sys, re, io, time, uuid, threading, base64, subprocess, traceback, tempfile, gc
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compose
import numpy as np, soundfile as sf, requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

TOKEN = os.environ.get("STUDIO_TOKEN", "")
FAKE = os.environ.get("STUDIO_FAKE") == "1"
OUT = os.environ.get("STUDIO_OUT", "/content/estudio/out")
os.makedirs(OUT, exist_ok=True)
JOBS, LOCK = {}, threading.Lock()
S = {"cb": None, "cb_dev": None, "kk": None, "last": time.time(), "pending": 0}

BUILTIN = {  # vozes prontas (Kokoro, portugues do Brasil)
    "pf_dora": "Feminina - Dora", "pm_alex": "Masculina - Alex", "pm_santa": "Masculina grave - Santa",
}

EDGE = {}  # vozes neurais naturais (Microsoft Edge TTS, gratis): id -> nome
def load_edge_voices():
    try:
        import edge_tts, asyncio
        for v in asyncio.run(edge_tts.list_voices()):
            if v.get("Locale") in ("pt-BR", "pt-PT"):
                nm = v["ShortName"].split("-", 2)[2].replace("MultilingualNeural", "").replace("Neural", "")
                tag = "Brasil" if v["Locale"] == "pt-BR" else "Portugal"
                g = "Feminina" if v.get("Gender") == "Female" else "Masculina"
                EDGE["edge:" + v["ShortName"]] = f"{g} - {nm} ({tag}, natural)"
    except Exception as e:
        print("edge voices:", e)
    if not EDGE:
        for sn, nm in (("pt-BR-FranciscaNeural", "Feminina - Francisca (Brasil, natural)"), ("pt-BR-AntonioNeural", "Masculina - Antonio (Brasil, natural)"),
                       ("pt-BR-ThalitaMultilingualNeural", "Feminina - Thalita (Brasil, natural)"), ("pt-PT-RaquelNeural", "Feminina - Raquel (Portugal, natural)"),
                       ("pt-PT-DuarteNeural", "Masculina - Duarte (Portugal, natural)")):
            EDGE["edge:" + sn] = nm
threading.Thread(target=load_edge_voices, daemon=True).start()

def gen_edge(text, vid, speed):
    import edge_tts, asyncio
    rate = "%+d%%" % int(round((speed - 1) * 100))
    mp3 = tempfile.mktemp(suffix=".mp3", dir=OUT); wav = tempfile.mktemp(suffix=".wav", dir=OUT)
    try:
        asyncio.run(edge_tts.Communicate(text, vid[5:], rate=rate).save(mp3))
        ffm(["-i", mp3, "-ac", "1", "-ar", "24000", wav])
        a, sr = sf.read(wav, dtype="float32")
        return a, sr
    finally:
        for f in (mp3, wav):
            if os.path.exists(f): os.remove(f)

def ffm(args):
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stderr[-400:])

def sentences(text, mx=230):
    parts = re.split(r"(?<=[.!?…;:])\s+|\n+", text.strip())
    out, cur = [], ""
    for p in parts:
        p = p.strip()
        if not p: continue
        if len(cur) + len(p) + 1 <= mx: cur = (cur + " " + p).strip()
        else:
            if cur: out.append(cur)
            while len(p) > mx:
                cut = p.rfind(",", 0, mx); cut = cut if cut > 60 else mx
                out.append(p[:cut].strip()); p = p[cut:].lstrip(", ")
            cur = p
    if cur: out.append(cur)
    return out

def unload_cb():
    if S["cb"] is not None:
        S["cb"] = None; gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception: pass

def load_cb():
    import torch
    free = torch.cuda.mem_get_info()[0] / 1e9 if torch.cuda.is_available() else 0
    dev = "cuda" if free >= 5.0 else "cpu"
    if S["cb"] is not None and S["cb_dev"] == dev: return S["cb"]
    unload_cb()
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    S["cb"] = ChatterboxMultilingualTTS.from_pretrained(device=dev); S["cb_dev"] = dev
    return S["cb"]

def gen_clone(text, sample_path, lang, exag, cfg):
    import torch
    m = load_cb(); pieces = []
    for s in sentences(text):
        w = m.generate(s, language_id=lang, audio_prompt_path=sample_path, exaggeration=exag, cfg_weight=cfg)
        pieces.append(w.squeeze().detach().cpu().numpy().astype("float32"))
        pieces.append(np.zeros(int(m.sr * 0.18), dtype="float32"))
    return np.concatenate(pieces), m.sr

def gen_builtin(text, vid, speed):
    if S["kk"] is None:
        from kokoro import KPipeline
        S["kk"] = KPipeline(lang_code="p")
    pieces = []
    for s in sentences(text):
        for _, _, a in S["kk"](s, voice=vid, speed=speed):
            pieces.append(np.asarray(a, dtype="float32"))
        pieces.append(np.zeros(int(24000 * 0.18), dtype="float32"))
    return np.concatenate(pieces), 24000

def tmp_sample(b64, ext):
    raw = tempfile.mktemp(suffix="." + (ext or "wav"), dir=OUT); open(raw, "wb").write(base64.b64decode(b64))
    wav = tempfile.mktemp(suffix=".wav", dir=OUT)
    ffm(["-i", raw, "-t", "25", "-ac", "1", "-ar", "24000", wav]); os.remove(raw)
    return wav

def post_fx(src, dst, speed, semitones, sr, mp3):
    f = 2 ** (semitones / 12.0); chain = []
    if abs(semitones) > 0.01: chain += [f"asetrate={int(sr*f)}", f"aresample={sr}", f"atempo={1/f:.5f}"]
    if abs(speed - 1) > 0.01: chain.append(f"atempo={min(2.0, max(0.5, speed)):.4f}")
    chain.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    args = ["-i", src, "-af", ",".join(chain)]
    args += ["-c:a", "libmp3lame", "-b:a", "192k"] if mp3 else ["-ar", "24000"]
    ffm(args + [dst])

def speak(text, voice, p, dst, mp3=False):
    """voice: {kind: builtin|clone, id | sample_b64, ext}"""
    speed = float(p.get("speed", 1.0)); semi = float(p.get("pitch", 0.0)); lang = p.get("language", "pt")
    raw = tempfile.mktemp(suffix=".wav", dir=OUT); sample = None
    try:
        if FAKE:
            d = max(1.2, len(text) / 14); ffm(["-f", "lavfi", "-i", f"sine=frequency=200:duration={d}", "-ar", "24000", raw]); sr = 24000
        elif voice.get("kind") == "clone":
            sample = tmp_sample(voice["sample_b64"], voice.get("ext"))
            a, sr = gen_clone(text, sample, lang, float(p.get("exaggeration", 0.5)), float(p.get("cfg", 0.5)))
            sf.write(raw, a, sr)
        else:
            vid = voice.get("id", "edge:pt-BR-FranciscaNeural")
            if vid.startswith("edge:"):
                try:
                    a, sr = gen_edge(text, vid, speed)
                except Exception as e:
                    print("edge falhou, usando Kokoro:", e)
                    a, sr = gen_builtin(text, "pf_dora" if "Francisca" in vid or "Raquel" in vid or "Thalita" in vid else "pm_alex", speed)
            else:
                a, sr = gen_builtin(text, vid, speed)
            sf.write(raw, a, sr)
            speed = 1.0  # ja aplicada pela propria voz
        # no clone a velocidade e aplicada no pos-processamento
        post_fx(raw, dst, speed, semi, sr, mp3)
    finally:
        for f in (raw, sample):
            if f and os.path.exists(f): os.remove(f)
        S["last"] = time.time()

def make_image(prompt, ratio, path):
    for _ in range(24):
        try:
            r = requests.post("http://127.0.0.1:8000/generate", headers={"X-Token": TOKEN}, json={"prompt": prompt, "ratio": ratio}, timeout=170)
            if r.status_code == 200:
                open(path, "wb").write(base64.b64decode(r.json()["image_b64"])); return True
            if r.status_code == 503: time.sleep(5); continue
            return False
        except Exception:
            time.sleep(4)
    return False

def worker(jid, kind, payload):
    j = JOBS[jid]
    try:
        with LOCK:
            j.update(status="running", msg="Começando", prog=1)
            def prog(m, v): j.update(msg=m, prog=int(v))
            if kind == "tts":
                dst = os.path.join(OUT, jid + ".mp3")
                prog("Gerando a voz", 10)
                speak(payload["text"], payload["voice"], payload, dst, mp3=True)
                j.update(file=dst, mime="audio/mpeg", ext="mp3")
            elif kind == "video":
                def narr(t, path):
                    speak(t, payload["voice"], payload, path, mp3=False)
                path = compose.render(payload, narr, (lambda a, b, c: make_image(a, b, c)) if not FAKE else (lambda a, b, c: False), prog, OUT)
                j.update(file=path, mime="video/mp4", ext="mp4")
            elif kind == "edit":
                dst = os.path.join(OUT, jid + ".png")
                t0 = time.time(); ready = False
                while time.time() - t0 < 3000:   # o editor instala/carrega em segundo plano na 1a vez
                    try:
                        h = requests.get("http://127.0.0.1:8002/health", headers={"X-Token": TOKEN}, timeout=5).json()
                        ready = True; break
                    except Exception:
                        prog("Instalando o editor de fotos (só na primeira vez, ~10 min)", 5); time.sleep(8)
                if not ready: raise RuntimeError("O editor de fotos não ligou. Veja /content/estudio/edit.log")
                res = {}
                def _call():
                    try:
                        r = requests.post("http://127.0.0.1:8002/edit", headers={"X-Token": TOKEN}, timeout=3000,
                                          json={"image_b64": payload["image_b64"], "prompt": payload["prompt"], "quality": payload.get("quality", "normal"), "seed": int(payload.get("seed", 0) or 0)})
                        res["r"] = r
                    except Exception as e: res["e"] = e
                th = threading.Thread(target=_call, daemon=True); th.start()
                while th.is_alive():
                    try: prog(requests.get("http://127.0.0.1:8002/health", headers={"X-Token": TOKEN}, timeout=5).json().get("msg") or "Editando a foto", 30)
                    except Exception: pass
                    th.join(6)
                if "e" in res: raise res["e"]
                if res["r"].status_code != 200: raise RuntimeError(res["r"].text[:300])
                open(dst, "wb").write(base64.b64decode(res["r"].json()["image_b64"]))
                j.update(file=dst, mime="image/png", ext="png")
            else:
                raise RuntimeError("tipo de trabalho inválido")
            j.update(status="done", msg="Pronto", prog=100)
    except Exception as e:
        traceback.print_exc()
        j.update(status="error", error=str(e)[:400], msg="Erro")
    finally:
        S["pending"] -= 1
        if S["pending"] <= 0: unload_cb()  # libera a GPU para as imagens

app = FastAPI()

class JobReq(BaseModel):
    kind: str
    payload: dict

def auth(t):
    if not TOKEN or t != TOKEN: raise HTTPException(401, "token")

@app.get("/health")
def health(x_token: str = Header(default="")):
    auth(x_token)
    return {"ok": True, "cb_loaded": S["cb"] is not None, "voices": {**EDGE, **BUILTIN}, "fake": FAKE}

@app.get("/voices")
def voices(x_token: str = Header(default="")):
    auth(x_token)
    return {"voices": {**EDGE, **BUILTIN}}

@app.post("/job")
def job(r: JobReq, x_token: str = Header(default="")):
    auth(x_token)
    jid = uuid.uuid4().hex[:12]
    JOBS[jid] = {"status": "queued", "msg": "Na fila", "prog": 0}
    S["pending"] += 1
    threading.Thread(target=worker, args=(jid, r.kind, r.payload), daemon=True).start()
    return {"job_id": jid}

@app.get("/job/{jid}")
def jobstatus(jid: str, x_token: str = Header(default="")):
    auth(x_token)
    j = JOBS.get(jid)
    if not j: raise HTTPException(404, "job")
    return {k: v for k, v in j.items() if k != "file"}

@app.get("/file/{jid}")
def jobfile(jid: str, x_token: str = Header(default="")):
    auth(x_token)
    j = JOBS.get(jid)
    if not j or not j.get("file"): raise HTTPException(404, "arquivo")
    return FileResponse(j["file"], media_type=j.get("mime", "application/octet-stream"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("STUDIO_PORT", "8001")), log_level="warning")
