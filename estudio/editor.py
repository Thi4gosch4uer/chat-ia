# Editor de fotos (FLUX.1 Kontext, versao comprimida GGUF) - roda no Colab T4, sem filtro.
# Processo separado (porta 8003, ambiente /content/ve): so muda o que foi pedido Editor: usa pouca memoriae mantem o resto da foto.
import os, io, gc, time, base64, threading, traceback, json, random
import requests
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

TOKEN = os.environ.get("STUDIO_TOKEN", "")
D = os.environ.get("EDIT_DIR", "/content/estudio")
GGUF_REPO, GGUF_FILE = "QuantStack/FLUX.1-Kontext-dev-GGUF", "flux1-kontext-dev-Q4_K_M.gguf"
BASE = "camenduru/FLUX.1-dev-diffusers"   # aberto (sem login): so fornece textos e VAE, que sao os mesmos do Kontext
LOCK = threading.Lock()
S = {"pipe": None, "last": time.time(), "dtype": "fp16", "msg": ""}
KEEP = ("Keep everything else exactly the same: the person's identity, face shape, facial features, skin, hair, pose, "
        "clothing, lighting, camera angle and background, except for what is explicitly requested.")
TR_CFG = {"_class_name": "FluxTransformer2DModel", "attention_head_dim": 128, "axes_dims_rope": [16, 56, 56],
          "guidance_embeds": True, "in_channels": 64, "joint_attention_dim": 4096, "num_attention_heads": 24,
          "num_layers": 19, "num_single_layers": 38, "out_channels": None, "patch_size": 1, "pooled_projection_dim": 768}
SCH_CFG = {"_class_name": "FlowMatchEulerDiscreteScheduler", "base_image_seq_len": 256, "base_shift": 0.5,
           "max_image_seq_len": 4096, "max_shift": 1.15, "num_train_timesteps": 1000, "shift": 3.0,
           "use_dynamic_shifting": True, "invert_sigmas": False}

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)

def free_other_gpu_users():
    try:  # descarrega o modelo de texto (Ollama) para sobrar memoria de video
        ps = requests.get("http://127.0.0.1:11434/api/ps", timeout=3).json().get("models", [])
        for m in ps:
            requests.post("http://127.0.0.1:11434/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=10)
    except Exception: pass
    try: requests.post("http://127.0.0.1:8000/unload", headers={"X-Token": TOKEN}, timeout=5)
    except Exception: pass

def to_cuda(m):
    import torch
    n = 0
    for mod in m.modules():
        for k, p in list(mod._parameters.items()):
            if p is not None and p.device.type != "cuda":
                try: mod._parameters[k] = p.to("cuda"); n += 1
                except Exception: pass
        for k, bf in list(mod._buffers.items()):
            if bf is not None and bf.device.type != "cuda":
                try: mod._buffers[k] = bf.to("cuda"); n += 1
                except Exception: pass
    return n

def load(dtype_name="fp16"):
    import torch
    from diffusers import FluxKontextPipeline, FluxTransformer2DModel, GGUFQuantizationConfig, FlowMatchEulerDiscreteScheduler
    from transformers import T5EncoderModel, BitsAndBytesConfig
    from huggingface_hub import hf_hub_download
    dt = torch.float16 if dtype_name == "fp16" else torch.bfloat16
    free_other_gpu_users(); gc.collect(); torch.cuda.empty_cache()
    S["msg"] = "Baixando o modelo (so na primeira vez, ~15 min)"
    gg = hf_hub_download(GGUF_REPO, GGUF_FILE)
    cfgdir = D + "/kcfg/transformer"; os.makedirs(cfgdir, exist_ok=True)
    json.dump(TR_CFG, open(cfgdir + "/config.json", "w"))
    S["msg"] = "Carregando o modelo"
    t5 = T5EncoderModel.from_pretrained(BASE, subfolder="text_encoder_2", torch_dtype=dt, device_map={"": 0}, low_cpu_mem_usage=True,
                                        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt))
    gc.collect()
    kw = dict(quantization_config=GGUFQuantizationConfig(compute_dtype=dt), torch_dtype=dt, config=D + "/kcfg", subfolder="transformer")
    try: tr = FluxTransformer2DModel.from_single_file(gg, device_map="cuda", **kw)
    except Exception as e:
        log("sem device_map:", str(e)[:120]); tr = FluxTransformer2DModel.from_single_file(gg, **kw).to("cuda")
    sch = FlowMatchEulerDiscreteScheduler.from_config(SCH_CFG)
    pipe = FluxKontextPipeline.from_pretrained(BASE, transformer=tr, text_encoder_2=t5, scheduler=sch, torch_dtype=dt)
    pipe.text_encoder.to('cuda'); pipe.vae.to('cuda')
    for nm, m in (("transformer", tr), ("t5", t5), ("clip", pipe.text_encoder), ("vae", pipe.vae)):
        n = to_cuda(m)
        if n: log("movidos para a GPU:", nm, n)
    try: pipe.vae.enable_tiling()
    except Exception: pass
    S["pipe"], S["dtype"] = pipe, dtype_name
    log("modelo pronto", dtype_name)

def unload():
    import torch
    S["pipe"] = None; gc.collect()
    try: torch.cuda.empty_cache()
    except Exception: pass

def dims(w, h, side):
    k = min(1.0, side / max(w, h))
    return max(256, int(w * k) // 32 * 32), max(256, int(h * k) // 32 * 32)

def run(img_b64, prompt, quality, seed):
    import torch
    from PIL import Image
    import numpy as np
    img = Image.open(io.BytesIO(base64.b64decode(img_b64))).convert("RGB")
    side = {"rapida": 576, "normal": 704, "alta": 768}.get(quality, 704)
    steps = {"rapida": 18, "normal": 24, "alta": 28}.get(quality, 24)
    img0 = img
    full = prompt.strip().rstrip(".") + ". " + KEEP
    for attempt in range(4):
        w, h = dims(img0.width, img0.height, side)
        img = img0.resize((w, h), Image.LANCZOS)
        if S["pipe"] is None: load("fp16" if attempt == 0 else "bf16")
        gen = torch.Generator("cpu").manual_seed(seed)
        S["msg"] = "Editando a foto"
        try:
            kw = dict(image=img, prompt=full, guidance_scale=2.5, num_inference_steps=steps, width=w, height=h, max_area=w * h, generator=gen)
            try: out = S["pipe"](_auto_resize=False, **kw).images[0]
            except TypeError: out = S["pipe"](**kw).images[0]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); side = max(448, int(side * 0.78) // 32 * 32); S["msg"] = "Pouca memoria, tentando menor"; log("OOM, nova tentativa com lado", side); continue
        a = np.asarray(out)
        if a.std() < 2:  # imagem preta/chapada: o fp16 deu problema, refaz em bf16
            log("saida chapada, refazendo em bf16"); unload(); continue
        buf = io.BytesIO(); out.save(buf, "PNG")
        return base64.b64encode(buf.getvalue()).decode(), (w, h)
    raise RuntimeError("Nao consegui gerar (memoria da GPU ou modelo). Tente qualidade 'rapida'.")

app = FastAPI()
class Req(BaseModel):
    image_b64: str
    prompt: str
    quality: str = "normal"
    seed: int = 0

def auth(t):
    if not TOKEN or t != TOKEN: raise HTTPException(401, "token")

@app.get("/health")
def health(x_token: str = Header(default="")):
    auth(x_token); return {"ok": True, "loaded": S["pipe"] is not None, "msg": S["msg"]}

@app.post("/edit")
def edit(r: Req, x_token: str = Header(default="")):
    auth(x_token)
    seed = r.seed or random.randint(1, 2**31 - 1)
    with LOCK:
        try:
            b64, size = run(r.image_b64, r.prompt, r.quality, seed)
        except Exception as e:
            traceback.print_exc(); raise HTTPException(500, str(e)[:300])
        finally: S["last"] = time.time()
    return {"image_b64": b64, "w": size[0], "h": size[1], "seed": seed}

def idle():
    while True:
        time.sleep(60)
        if S["pipe"] is not None and time.time() - S["last"] > 900 and not LOCK.locked():
            log("ocioso, liberando a GPU"); unload()
threading.Thread(target=idle, daemon=True).start()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8003, log_level="warning")
