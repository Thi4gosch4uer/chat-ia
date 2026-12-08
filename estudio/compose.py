import os, subprocess, math, io, base64, tempfile, shutil
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONT_B = next((p for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf","/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"] if os.path.exists(p)), None)
FONT_R = next((p for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf","/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"] if os.path.exists(p)), None)
TRANS_OK = {"fade","fadeblack","fadewhite","wipeleft","wiperight","wipeup","wipedown","slideleft","slideright","slideup","slidedown","circleopen","circleclose","dissolve","pixelize","radial","hlslice","vuslice","horzopen","vertopen","diagtl","diagbr"}
SIZES = {"16:9":(1280,720), "9:16":(720,1280), "1:1":(1024,1024)}
T = 0.6  # duracao das transicoes

def run(cmd):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg: " + r.stderr[-600:])
    return r

def hexrgb(h, d=(80,30,110)):
    try:
        h = h.lstrip("#"); return tuple(int(h[i:i+2], 16) for i in (0,2,4))
    except Exception:
        return d

def font(path, size):
    try: return ImageFont.truetype(path, size)
    except Exception: return ImageFont.load_default()

def wrap(draw, text, fnt, maxw):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=fnt) <= maxw: cur = t
        else:
            if cur: lines.append(cur)
            cur = w
    if cur: lines.append(cur)
    return lines

def background(size, c1, c2, path):
    W, H = size
    img = Image.new("RGB", (W, H), c1)
    px = Image.linear_gradient("L").resize((W, H)).rotate(35, expand=False, resample=Image.BICUBIC)
    img = Image.composite(Image.new("RGB", (W, H), c2), img, px.point(lambda v: int(v*0.85)))
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse((W*0.55, -H*0.3, W*1.25, H*0.6), fill=(255,255,255,18))
    d.ellipse((-W*0.2, H*0.55, W*0.4, H*1.3), fill=(255,255,255,14))
    img.save(path, quality=92)

def fit_image(src, size, path):
    im = Image.open(src).convert("RGB")
    W, H = size
    sc = max(W / im.width, H / im.height) * 1.0
    im = im.resize((int(im.width*sc)+1, int(im.height*sc)+1), Image.LANCZOS)
    l, t = (im.width - W)//2, (im.height - H)//2
    im.crop((l, t, l+W, t+H)).save(path, quality=93)

def text_overlay(size, title, subtitle, accent, textc, path, has_bg_image):
    W, H = size
    ov = Image.new("RGBA", (W, H), (0,0,0,0))
    d = ImageDraw.Draw(ov)
    if has_bg_image:
        grad = Image.linear_gradient("L").resize((W, int(H*0.55)))
        shade = Image.new("RGBA", (W, int(H*0.55)), (0,0,0,0))
        shade.putalpha(grad.point(lambda v: int(v*0.75)))
        ov.alpha_composite(shade, (0, H - int(H*0.55)))
    pad = int(W*0.06)
    tf = font(FONT_B, max(28, int(W*(0.062 if W>=H else 0.075))))
    sf = font(FONT_R, max(18, int(W*(0.028 if W>=H else 0.04))))
    tl = wrap(d, title, tf, W - 2*pad - 30) if title else []
    sl = wrap(d, subtitle, sf, W - 2*pad - 30) if subtitle else []
    th = sum(int(tf.size*1.2) for _ in tl); sh = sum(int(sf.size*1.35) for _ in sl)
    block = th + (sh + 16 if sl else 0)
    y = H - pad - block - (0 if has_bg_image else int(H*0.1))
    if not has_bg_image: y = (H - block)//2
    d.rectangle((pad, y, pad+10, y+block), fill=accent+(255,))
    x = pad + 30
    for ln in tl:
        d.text((x+3, y+3), ln, font=tf, fill=(0,0,0,150)); d.text((x, y), ln, font=tf, fill=textc+(255,)); y += int(tf.size*1.2)
    if sl:
        y += 16
        for ln in sl:
            d.text((x+2, y+2), ln, font=sf, fill=(0,0,0,140)); d.text((x, y), ln, font=sf, fill=textc+(235,)); y += int(sf.size*1.35)
    ov.save(path)

def audio_len(p):
    r = run(["ffprobe","-v","error","-show_entries","format=duration","-of","csv=p=0",p])
    return float(r.stdout.strip() or 0)

def make_clip(i, sc, size, fps, accent, c1, c2, textc, logo, work, ratio_key):
    W, H = size
    bg = os.path.join(work, f"bg{i}.jpg"); ov = os.path.join(work, f"ov{i}.png"); out = os.path.join(work, f"clip{i}.mp4")
    has_img = bool(sc.get("image_path"))
    if has_img: fit_image(sc["image_path"], size, bg)
    else: background(size, c1, c2, bg)
    text_overlay(size, sc.get("title",""), sc.get("subtitle",""), accent, textc, ov, has_img)
    dur = float(sc["dur"]); lead = 0.3
    nfr = int(dur*fps) + 2
    z = [("min(zoom+0.0007,1.18)", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),
         ("if(eq(on,1),1.18,max(zoom-0.0007,1.0))", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)")][i % 2]
    fc = f"[0:v]scale={W*2}:{H*2},zoompan=z='{z[0]}':x='{z[1]}':y='{z[2]}':d={nfr}:s={W}x{H}:fps={fps},format=yuv420p[v0];" \
         f"[1:v]format=rgba,fade=in:st=0.35:d=0.5:alpha=1[o];" \
         f"[v0][o]overlay=x='if(lt(t,0.35),-40,min(0,-40+(t-0.35)*160))':y=0:format=auto[v1]"
    inputs = ["-loop","1","-framerate",str(fps),"-i",bg,"-loop","1","-framerate",str(fps),"-i",ov]
    last = "[v1]"
    if logo:
        lw = int(W*0.12)
        inputs += ["-i", logo]
        fc += f";[2:v]scale={lw}:-1,format=rgba,colorchannelmixer=aa=0.9[lg];{last}[lg]overlay=x=W-w-{int(W*0.04)}:y={int(H*0.05)}[v2]"
        last = "[v2]"
    aidx = 3 if logo else 2
    if sc.get("audio_path"):
        inputs += ["-i", sc["audio_path"]]
        fc += f";[{aidx}:a]adelay={int(lead*1000)}|{int(lead*1000)},apad=pad_dur={dur},atrim=0:{dur},aresample=44100,aformat=channel_layouts=stereo[a]"
    else:
        inputs += ["-f","lavfi","-t",str(dur),"-i","anullsrc=r=44100:cl=stereo"]
        fc += f";[{aidx}:a]atrim=0:{dur},aformat=channel_layouts=stereo[a]"
    run(["ffmpeg","-y",*inputs,"-filter_complex",fc,"-map",last,"-map","[a]","-t",str(dur),"-r",str(fps),
         "-c:v","libx264","-preset","veryfast","-crf","21","-pix_fmt","yuv420p","-c:a","aac","-b:a","160k",out])
    return out

def join_clips(clips, durs, trans, out, fps, size):
    n = len(clips)
    if n == 1:
        shutil.copy(clips[0], out); return
    ins = []
    for c in clips: ins += ["-i", c]
    fv, fa = [], []
    cur_v, cur_a = "[0:v]", "[0:a]"
    acc = durs[0]
    for k in range(1, n):
        tr = trans[k-1] if trans[k-1] in TRANS_OK else "fade"
        off = acc - T
        fv.append(f"{cur_v}[{k}:v]xfade=transition={tr}:duration={T}:offset={off:.3f}[v{k}]")
        fa.append(f"{cur_a}[{k}:a]acrossfade=d={T}[a{k}]")
        cur_v, cur_a = f"[v{k}]", f"[a{k}]"
        acc = acc + durs[k] - T
    fc = ";".join(fv + fa)
    run(["ffmpeg","-y",*ins,"-filter_complex",fc,"-map",cur_v,"-map",cur_a,"-c:v","libx264","-preset","veryfast","-crf","21",
         "-pix_fmt","yuv420p","-c:a","aac","-b:a","160k","-movflags","+faststart",out])

def render(job, narrate, make_image, progress, outdir):
    """job: dict ratio, palette, logo_b64, scenes. narrate(text, path)->None ; make_image(prompt, ratio, path)->bool"""
    ratio = job.get("ratio","16:9"); size = SIZES.get(ratio, SIZES["16:9"]); fps = 25
    pal = job.get("palette") or {}
    accent = hexrgb(pal.get("accent","#F2A93B"), (242,169,59)); c1 = hexrgb(pal.get("bg","#3B1A5A"), (59,26,90))
    c2 = hexrgb(pal.get("bg2","#7A3FB0"), (122,63,176)); textc = hexrgb(pal.get("text","#FFFFFF"), (255,255,255))
    work = tempfile.mkdtemp(prefix="vid_", dir=outdir)
    logo = None
    if job.get("logo_b64"):
        logo = os.path.join(work, "logo.png")
        open(logo, "wb").write(base64.b64decode(job["logo_b64"]))
    scenes = job["scenes"]; n = len(scenes); clips, durs, trans = [], [], []
    # 1) imagens de todas as cenas (a GPU de imagem primeiro, antes de carregar a voz)
    for i, sc in enumerate(scenes):
        progress(f"Imagem da cena {i+1}/{n}", 3 + 30*i/n)
        ip = sc.get("image_prompt")
        if ip:
            p = os.path.join(work, f"img{i}.jpg")
            if make_image(ip, ratio, p): sc["image_path"] = p
        elif sc.get("image_b64"):
            p = os.path.join(work, f"img{i}.jpg"); open(p, "wb").write(base64.b64decode(sc["image_b64"])); sc["image_path"] = p
    # 2) narracao e montagem de cada cena
    for i, sc in enumerate(scenes):
        sc = dict(sc)
        progress(f"Narração da cena {i+1}/{n}", 35 + 50*i/n)
        txt = (sc.get("narration") or "").strip()
        alen = 0.0
        if txt:
            ap = os.path.join(work, f"a{i}.wav"); narrate(txt, ap); sc["audio_path"] = ap; alen = audio_len(ap)
        base = float(sc.get("duration") or 0)
        sc["dur"] = max(base, 0.3 + alen + T + 0.4, 2.5 + T)
        progress(f"Montando a cena {i+1}/{n}", 35 + 50*(i+0.6)/n)
        clips.append(make_clip(i, sc, size, fps, accent, c1, c2, textc, logo, work, ratio))
        durs.append(sc["dur"]); trans.append(sc.get("transition","fade"))
    progress("Juntando cenas com transições", 90)
    out = os.path.join(outdir, os.path.basename(work) + ".mp4")
    join_clips(clips, durs, trans, out, fps, size)
    shutil.rmtree(work, ignore_errors=True)
    return out
