# Mesin Lucy Studio v2: semua proses berat (ComfyUI, skor wajah, prompt enhancer, video).
# Dipakai oleh studio_web.py. Data disimpan di /root/studio (karakter, hasil); paket zip untuk dibawa ke laptop.
import glob, json, os, random, re, shutil, subprocess, time, urllib.request, uuid, zipfile
import numpy as np
import cv2
from PIL import Image

API = "http://127.0.0.1:8188"
C = "/ComfyUI"
ROOT = "/root/studio"
KAR = f"{ROOT}/karakter"
HASIL = f"{ROOT}/hasil"
TEMPLATE = f"{C}/user/default/lucy_api_Qwen_MultiAngle_image_edit.json"
VLM_DIR = "/root/models/qwen-vl-3b"
for d in (KAR, f"{HASIL}/gambar", f"{HASIL}/video"):
    os.makedirs(d, exist_ok=True)

_INFO = None
def info():
    global _INFO
    if _INFO is None:
        _INFO = json.load(urllib.request.urlopen(API + "/object_info", timeout=120))
    return _INFO

def _post(wf):
    r = urllib.request.Request(API + "/prompt", json.dumps({"prompt": wf}).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=60))["prompt_id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError("ComfyUI menolak workflow: " + e.read().decode()[:1500])

def _tunggu(pid, node, batas=3600):
    t0 = time.time()
    while time.time() - t0 < batas:
        h = json.load(urllib.request.urlopen(f"{API}/history/{pid}", timeout=60))
        if pid in h:
            st = h[pid]["status"]
            if st.get("status_str") == "error":
                m = [x for x in st["messages"] if x[0] == "execution_error"]
                raise RuntimeError("Gagal di ComfyUI: " + (m[0][1].get("exception_message", "") if m else "?"))
            return [os.path.join(C, "output", f["subfolder"], f["filename"]) for f in h[pid]["outputs"][node]["images"]]
        time.sleep(2)
    raise RuntimeError("Waktu habis")

def pilih(node, inp, *kata):
    for f in info()[node]["input"]["required"][inp][0]:
        if all(k.lower() in f.lower() for k in kata):
            return f
    raise RuntimeError(f"Model {kata} belum ada ({node}). Jalankan setup_studio.sh")

def lengkapi(wf):
    for n in wf.values():
        for k, spec in info()[n["class_type"]]["input"].get("required", {}).items():
            if k in n["inputs"]:
                continue
            t = spec[0]; opt = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            n["inputs"][k] = (t[0] if t else "") if isinstance(t, list) else opt.get("default")
    return wf

def ke_input(path):
    """Salin file ke folder input ComfyUI, kembalikan namanya."""
    n = f"st_{uuid.uuid4().hex[:8]}{os.path.splitext(path)[1] or '.png'}"
    shutil.copy(path, f"{C}/input/{n}")
    return n

# ------------------------------------------------------------------ wajah
_FA = None
def fa():
    global _FA
    if _FA is None:
        from insightface.app import FaceAnalysis
        _FA = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        _FA.prepare(ctx_id=0, det_size=(640, 640))
    return _FA

def _wajah(path):
    f = fa().get(cv2.imread(path))
    return max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])) if f else None

def emb(path):
    w = _wajah(path); return None if w is None else w.normed_embedding

def skor(path, ref):
    e = emb(path)
    return -1.0 if (e is None or ref is None) else float(e @ ref)

# ------------------------------------------------------------------ prompt enhancer (Qwen2.5-VL-3B)
_VLM = None
def _vlm():
    global _VLM
    if _VLM is None:
        import torch
        from transformers import AutoProcessor
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as K
        except ImportError:
            from transformers import AutoModelForImageTextToText as K
        m = K.from_pretrained(VLM_DIR, torch_dtype=torch.bfloat16, device_map="cuda")
        _VLM = (m, AutoProcessor.from_pretrained(VLM_DIR))
    return _VLM

def tanya(sistem, teks, gambar=(), maks=450):
    import torch
    m, p = _vlm()
    isi = [{"type": "image", "image": Image.open(g).convert("RGB")} for g in gambar] + [{"type": "text", "text": teks}]
    msg = [{"role": "system", "content": [{"type": "text", "text": sistem}]}, {"role": "user", "content": isi}]
    prompt = p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    imgs = [Image.open(g).convert("RGB") for g in gambar] or None
    if imgs:
        for im in imgs: im.thumbnail((896, 896))
    x = p(text=[prompt], images=imgs, return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(**x, max_new_tokens=maks, do_sample=False)
    return p.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip().strip('"')

FOKUS = {
    "orang": "the PERSON: face shape, eyes, eyebrows, nose, lips, skin tone, hair (exact color, length, parting, texture), body build, outfit (each garment with color), accessories.",
    "produk": "the PRODUCT: type, shape and proportions, every color, material, cap/lid, ALL readable label text copied exactly in quotes, logo position, approximate size.",
    "tempat": "the SCENE: location type, main objects and positions, colors, materials, light direction, time of day.",
}

def deskripsi(path, fokus):
    """Image-to-text: deskripsi faktual yang dikunci (tidak boleh diubah kecuali diminta)."""
    return tanya("You write short factual reference descriptions for image generation. Only what is visible. English. "
                 "Labeled lines like 'HAIR: ...'. No opinions.", f"Describe {FOKUS[fokus]} 5-10 labeled lines.", [path], 350)

def prompt_gambar(identitas, permintaan, desk_produk="", desk_tempat="", ada_produk=False, ada_tempat=False):
    aturan = ("You write ONE prompt in English for an image-EDIT model. Image 1 is the character"
              + (", image 2 is the product" if ada_produk else "") + (", image 3 is the place/pose reference" if ada_tempat else "") + ". Rules: "
              "Start with 'Keep the person from image 1 exactly identical: same face, same hair, same body proportions.' "
              + ("Then 'Keep the product from image 2 exactly the same: same shape, colors, logo and label text.' " if ada_produk else "")
              + "Apply ONLY what the user asks (the request may be Indonesian; translate it). Copy locked details word for word; never invent a new "
              "hair color, face or product detail. Describe pose, hands (natural, correct fingers), place, light and a natural smartphone-photo look "
              "with real skin texture. Phrases about who/what takes the photo (e.g. 'difoto teman pakai HP', 'selfie', 'shot on phone') describe the "
              "PHOTO STYLE only: never show that phone, camera or photographer in the image unless the user explicitly asks to see it "
              "(a selfie may show her arm). 80-150 words, one paragraph, no lists.")
    teks = (f"CHARACTER (locked): {identitas}\n" + (f"PRODUCT (locked): {desk_produk}\n" if desk_produk else "")
            + (f"PLACE (locked): {desk_tempat}\n" if desk_tempat else "") + f"USER REQUEST: {permintaan}\nFinal prompt:")
    return tanya(aturan, teks, maks=300)

def prompt_video(permintaan, desk_awal="", desk_akhir="", mundur=False, desk_produk=""):
    aturan = ("You write ONE motion prompt in English for an image-to-video model; the frames are given, so do not re-describe the "
              "person's look in detail. Always add: 'Her face, hair color and hair style, and clothes stay exactly the same as in the first frame; "
              "consistent lighting.' Normal real-time speed (not slow motion), 1-3 clear actions, natural blinking, handheld phone camera. "
              + ("The product in the frame keeps exactly the same shape, colors and label text in every frame. " if desk_produk else "")
              + ("IMPORTANT: the clip will be played BACKWARDS, so describe the motion in reverse order so that when reversed it shows the user's request. " if mundur else "")
              + "40-80 words, one paragraph.")
    teks = (f"FIRST FRAME: {desk_awal}\n" if desk_awal else "") + (f"LAST FRAME: {desk_akhir}\n" if desk_akhir else "") \
        + (f"PRODUCT: {desk_produk}\n" if desk_produk else "") + f"USER REQUEST (may be Indonesian): {permintaan}\nMotion prompt:"
    return tanya(aturan, teks, maks=200)

def lepas_vlm():
    global _VLM
    _VLM = None
    import gc, torch
    gc.collect(); torch.cuda.empty_cache()

# ------------------------------------------------------------------ gambar (Qwen-Image-Edit-2511, workflow Hearmeman)
SUDUT = {
    "kiri 45°": "将镜头向左旋转45度 (Rotate the camera 45 degrees to the left.)",
    "kanan 45°": "将镜头向右旋转45度 (Rotate the camera 45 degrees to the right.)",
    "samping kiri": "将镜头转为侧面视角 (Turn the camera to a side view.) Her face points toward the LEFT edge of the image. Keep the image upright.",
    "samping kanan": "将镜头转为侧面视角 (Turn the camera to a side view.) Her face points toward the RIGHT edge of the image. Keep the image upright.",
    "dari atas (menengadah)": "将镜头转为俯视 (Turn the camera to a high angle.) She tilts her head up and looks up directly into the camera above her. Keep her outfit exactly the same.",
    "dari bawah": "将镜头转为仰视 (Turn the camera to a low angle.)",
    "close-up": "将镜头转为特写镜头 (Turn the camera to a close-up.)",
    "lebih jauh": "将镜头拉远 (Pull the camera back / dolly out.)",
}

def edit(images, prompt, w, h, seed=None, prefix="gambar", angle=False):
    wf = json.load(open(TEMPLATE))
    for k in ("189", "103"):
        wf.pop(k, None)
    wf["124"]["inputs"].update({"lora_01": pilih("LoraLoaderModelOnly", "lora_name", "multiangle") if angle else "None",
                                "strength_01": 1.0, "lora_02": pilih("LoraLoaderModelOnly", "lora_name", "lightning", "8steps"),
                                "strength_02": 0.9 if angle else 1.0})
    wf["169"]["inputs"]["shift"] = 2.4 if angle else 3.0
    wf["179"]["inputs"]["prompt"] = prompt
    wf["192"]["inputs"]["seed"] = seed or random.randint(1, 2**31)
    wf["166"]["inputs"]["image"] = images[0]
    if angle:
        wf["191"]["inputs"]["width"], wf["191"]["inputs"]["height"] = w, h
    else:
        wf["14"]["inputs"]["width"], wf["14"]["inputs"]["height"] = w, h
        for i, img in enumerate(images, 1):
            wf[f"5{i}0"] = {"class_type": "LoadImage", "inputs": {"image": img}}
            wf[f"5{i}1"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [f"5{i}0", 0], "upscale_method": "lanczos", "megapixels": 1.0}}
            wf["179"]["inputs"][f"image{i}"] = [f"5{i}1", 0]
    wf["999"] = {"class_type": "SaveImage", "inputs": {"images": ["145", 0], "filename_prefix": f"studio/{prefix}"}}
    return _tunggu(_post(lengkapi(wf)), "999")[0]

def ukuran_dari(path, mp=1.2, kelipatan=16):
    w0, h0 = Image.open(path).size; s = (mp * 1e6 / (w0 * h0)) ** 0.5
    return int(w0 * s) // kelipatan * kelipatan, int(h0 * s) // kelipatan * kelipatan

# ------------------------------------------------------------------ karakter
def slug(n):
    return re.sub(r"[^a-z0-9]+", "-", n.lower()).strip("-") or "karakter"

def daftar_karakter():
    out = []
    for d in sorted(glob.glob(f"{KAR}/*/profil.json")):
        p = json.load(open(d)); p["dir"] = os.path.dirname(d); out.append(p)
    return out

def ambil_karakter(nama):
    for p in daftar_karakter():
        if p["nama"] == nama:
            return p
    raise RuntimeError(f"Karakter '{nama}' tidak ada")

def simpan_karakter(nama, anchor, badan=None, catatan=""):
    d = f"{KAR}/{slug(nama)}"; os.makedirs(d, exist_ok=True)
    Image.open(anchor).convert("RGB").save(f"{d}/anchor.png")
    if badan:
        Image.open(badan).convert("RGB").save(f"{d}/badan.png")
    identitas = deskripsi(f"{d}/anchor.png", "orang")
    prof = {"nama": nama, "identitas": identitas + (f"\nNOTES: {catatan}" if catatan else ""), "catatan": catatan,
            "badan": bool(badan), "dibuat": time.strftime("%Y-%m-%d %H:%M")}
    json.dump(prof, open(f"{d}/profil.json", "w"), indent=1, ensure_ascii=False)
    return prof

# ------------------------------------------------------------------ video (Wan 2.2 I2V 14B + Lightning, 3 tahap)
def _wf_video(awal, akhir, prompt, w, h, frames, seed, prefix):
    I = info()
    lh = pilih("LoraLoaderModelOnly", "lora_name", "I2V", "HIGH"); ll = pilih("LoraLoaderModelOnly", "lora_name", "I2V", "LOW")
    wf = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": pilih("UNETLoader", "unet_name", "i2v_high"), "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": pilih("UNETLoader", "unet_name", "i2v_low"), "weight_dtype": "default"}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lh, "strength_model": 1.0}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": ll, "strength_model": 1.0}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
        "30": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 5.0}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": pilih("CLIPLoader", "clip_name", "umt5"), "type": "wan"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": pilih("VAELoader", "vae_name", "wan_2.1")}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": prompt}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text":
               "slow motion, morphing, distorted face, changing face, extra fingers, blurry, flicker, static image, text, watermark"}},
        "11": {"class_type": "LoadImage", "inputs": {"image": awal}},
    }
    if akhir and "WanFirstLastFrameToVideo" in I:
        wf["21"] = {"class_type": "LoadImage", "inputs": {"image": akhir}}
        wf["12"] = {"class_type": "WanFirstLastFrameToVideo", "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["8", 0],
                    "start_image": ["11", 0], "end_image": ["21", 0], "width": w, "height": h, "length": frames, "batch_size": 1}}
    else:
        wf["12"] = {"class_type": "WanImageToVideo", "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["8", 0],
                    "start_image": ["11", 0], "width": w, "height": h, "length": frames, "batch_size": 1}}
    ks = lambda m, lat, add, a, b, cfg, left: {"class_type": "KSamplerAdvanced", "inputs": {
        "model": [m, 0], "positive": ["12", 0], "negative": ["12", 1], "latent_image": lat, "add_noise": add, "noise_seed": seed,
        "steps": 8, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple", "start_at_step": a, "end_at_step": b,
        "return_with_leftover_noise": left}}
    wf["13"] = ks("30", ["12", 2], "enable", 0, 2, 3.5, "enable")       # tanpa Lightning: gerak tidak slow-motion
    wf["31"] = ks("5", ["13", 0], "disable", 2, 4, 1.0, "enable")
    wf["14"] = ks("6", ["31", 0], "disable", 4, 10000, 1.0, "disable")
    wf["15"] = {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["8", 0]}}
    wf["16"] = {"class_type": "SaveImage", "inputs": {"images": ["15", 0], "filename_prefix": f"studio_vid/{prefix}"}}
    return wf

def ukuran_video(path):
    w0, h0 = Image.open(path).size; r = w0 / h0
    return (480, 832) if r < 0.85 else ((832, 480) if r > 1.2 else (640, 640))

def _ke_mp4(frames, out, halus=True, balik=False):
    tmp = out + "_frames"; os.makedirs(tmp, exist_ok=True)
    urut = list(reversed(frames)) if balik else frames
    for i, f in enumerate(urut):
        shutil.copy(f, f"{tmp}/{i:04d}.png")
    vf = "minterpolate=fps=32:mi_mode=mci:mc_mode=aobmc:vsbmc=1," if halus else ""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "16", "-i", f"{tmp}/%04d.png", "-vf",
                    f"{vf}format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", out], check=True)
    terakhir = f"{out[:-4]}_akhir.png"; shutil.copy(f"{tmp}/{len(urut)-1:04d}.png", terakhir)
    shutil.rmtree(tmp)
    return out, terakhir

def buat_video(prompt, awal=None, akhir=None, detik=5, halus=True, seed=None):
    """Mode: awal saja / akhir saja (dibuat terbalik lalu dibalik) / awal+akhir."""
    if not awal and not akhir:
        raise RuntimeError("Butuh minimal satu frame (awal atau akhir)")
    balik = bool(akhir and not awal)
    acuan = awal or akhir
    w, h = ukuran_video(acuan)
    frames = 16 * detik + 1
    pid = uuid.uuid4().hex[:6]
    wf = _wf_video(ke_input(acuan), ke_input(akhir) if (awal and akhir) else None, prompt, w, h, frames,
                   seed or random.randint(1, 2**31), pid)
    fr = sorted(_tunggu(_post(lengkapi(wf)), "16", batas=5400))
    out = f"{HASIL}/video/video_{time.strftime('%m%d_%H%M%S')}_{pid}.mp4"
    return _ke_mp4(fr, out, halus, balik)

def gabung_video(paths, out):
    lst = out + ".txt"
    open(lst, "w").write("".join(f"file '{p}'\n" for p in paths))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", out], check=True)
    os.remove(lst)
    return out

# ------------------------------------------------------------------ paket (bawa ke/dari laptop)
def buat_paket():
    out = f"/root/paket_studio_{time.strftime('%Y%m%d_%H%M')}"
    return shutil.make_archive(out, "zip", ROOT)

def muat_paket(zp):
    with zipfile.ZipFile(zp) as z:
        z.extractall(ROOT)
    return len(daftar_karakter())
