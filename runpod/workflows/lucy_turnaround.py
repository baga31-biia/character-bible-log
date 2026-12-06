# CATATAN: ComfyUI harus jalan TANPA --use-sage-attention (Qwen + sage di A40 = gambar hitam).
# Turnaround Lucy dari 1 anchor (template Hearmeman: Qwen-Image-Edit-2511 + MultiAngle LoRA + Lightning 8 langkah)
#   A. sudut kamera wajah (MultiAngle LoRA)          B. ekspresi
#   C. full body (anchor wajah + acuan badan)         D. sudut full body (depan/3-4/samping/belakang)
#   E. pose                                           -> semua diberi skor ArcFace vs anchor, terbaik disimpan
# Pemakaian:  python lucy_turnaround.py ANCHOR_WAJAH.png ACUAN_BADAN.png [--seed-per-shot 2]
import json, os, random, shutil, sys, time, urllib.request, glob, argparse
import numpy as np, cv2

API = "http://127.0.0.1:8188"; COMFY = "/ComfyUI"; OUT = os.environ.get("LUCY_OUT", "/root/lucy/turnaround")
os.makedirs(OUT, exist_ok=True)
INFO = json.load(urllib.request.urlopen(API + "/object_info", timeout=120))

def post(d):
    r = urllib.request.Request(API + "/prompt", json.dumps(d).encode(), {"Content-Type": "application/json"})
    try: return json.load(urllib.request.urlopen(r, timeout=60))
    except urllib.error.HTTPError as e: print(e.read().decode()[:2000]); raise

def pilih(node, inp, *kata):
    for f in INFO[node]["input"]["required"][inp][0]:
        if all(k.lower() in f.lower() for k in kata): return f
    raise SystemExit(f"tidak ada {kata} di {node}")

L_ANGLE = pilih("LoraLoaderModelOnly", "lora_name", "multiangle")
L_FAST = pilih("LoraLoaderModelOnly", "lora_name", "lightning", "8steps")

from insightface.app import FaceAnalysis
FA = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
FA.prepare(ctx_id=0, det_size=(640, 640))

def emb(path):
    f = FA.get(cv2.imread(path))
    if not f: return None
    return max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])).normed_embedding

def arah(path):
    """'kiri' bila hidung lebih ke kiri frame daripada mata (wajah menghadap kiri frame), 'kanan' sebaliknya."""
    f = FA.get(cv2.imread(path))
    if not f: return None
    k = max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])).kps
    mata = (k[0][0] + k[1][0]) / 2; hidung = k[2][0]
    lebar = abs(k[1][0] - k[0][0]) + 1e-6
    d = (hidung - mata) / lebar
    return "kiri" if d < -0.15 else ("kanan" if d > 0.15 else "depan")

def dongak(path):
    """True bila wajah menengadah (pitch dari landmark 3D insightface). Tanda pitch dicek & dicatat di log."""
    f = FA.get(cv2.imread(path))
    if not f: return None
    x = max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    pose = getattr(x, "pose", None)
    if pose is None: return None
    return float(pose[0])   # pitch (derajat)

def lengkapi(wf):
    """Isi input wajib yang belum diisi dengan default dari ComfyUI (beda versi = beda input)."""
    for node in wf.values():
        for k, spec in INFO[node["class_type"]]["input"].get("required", {}).items():
            if k in node["inputs"]: continue
            t = spec[0]; opt = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            node["inputs"][k] = (t[0] if t else "") if isinstance(t, list) else opt.get("default")
    return wf

def masuk(path):
    n = "lucy_" + os.path.basename(path); shutil.copy(path, f"{COMFY}/input/{n}"); return n

TEMPLATE = "/ComfyUI/user/default/lucy_api_Qwen_MultiAngle_image_edit.json"   # workflow MultiAngle Hearmeman (format API)

def edit(images, prompt, w, h, seed, prefix, angle=False):
    """Pakai workflow Hearmeman persis (sudah terbukti), hanya ganti gambar, prompt, ukuran, LoRA."""
    wf = json.load(open(TEMPLATE))
    for k in ("189", "103"): wf.pop(k, None)
    wf["124"]["inputs"].update({"lora_01": L_ANGLE if angle else "None", "strength_01": 1.0,
                                "lora_02": L_FAST, "strength_02": 0.9 if angle else 1.0})
    wf["169"]["inputs"]["shift"] = 2.4 if angle else 3.0
    wf["179"]["inputs"]["prompt"] = prompt
    wf["192"]["inputs"]["seed"] = seed
    wf["166"]["inputs"]["image"] = images[0]
    if angle:   # ukuran mengikuti gambar input (seperti aslinya)
        wf["191"]["inputs"]["width"], wf["191"]["inputs"]["height"] = w, h
    else:       # gambar acuan tidak di-stretch; ukuran hasil bebas
        wf["14"]["inputs"]["width"], wf["14"]["inputs"]["height"] = w, h
        for i, img in enumerate(images, 1):
            wf[f"5{i}0"] = {"class_type": "LoadImage", "inputs": {"image": img}}
            wf[f"5{i}1"] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [f"5{i}0", 0], "upscale_method": "lanczos", "megapixels": 1.0}}
            wf["179"]["inputs"][f"image{i}"] = [f"5{i}1", 0]
    wf["999"] = {"class_type": "SaveImage", "inputs": {"images": ["145", 0], "filename_prefix": "lucyTA/" + prefix}}
    pid = post({"prompt": lengkapi(wf)})["prompt_id"]
    while True:
        h_ = json.load(urllib.request.urlopen(f"{API}/history/{pid}", timeout=60))
        if pid in h_:
            if h_[pid]["status"].get("status_str") == "error":
                print("GAGAL", [m for m in h_[pid]["status"]["messages"] if m[0] == "execution_error"][0][1].get("exception_message")); return None
            f = h_[pid]["outputs"]["999"]["images"][0]
            return os.path.join(COMFY, "output", f["subfolder"], f["filename"])
        time.sleep(2)

HANYA = []   # diisi dari --hanya, mis. ["A02","A04","C","D"]

def shot(nama, images, prompt, w, h, n, angle=False, ref=None, hadap=None):
    if HANYA and not any(nama.startswith(x) for x in HANYA):
        lama = sorted(glob.glob(f"{OUT}/{nama}_*.png")); return (lama[-1] if lama else None), -1
    best = None; cadangan = None
    for k in range(n + (2 if hadap else 0)):
        p = edit(images, prompt, w, h, random.randint(1, 2**31), nama, angle)
        if not p: continue
        e = emb(p); s = -1.0 if e is None else float(e @ ref)
        if hadap == "dongak":
            pt = dongak(p); a = "dongak" if (pt is not None and abs(pt) >= 12) else f"datar({pt})"
            print(f"  {nama} #{k+1}: skor {s:.2f} pitch {pt}")
            if a != hadap:
                if cadangan is None or s > cadangan[0]: cadangan = (s, p)
                continue
        elif hadap:
            a = arah(p); print(f"  {nama} #{k+1}: skor {s:.2f} hadap {a}")
            if a != hadap:
                if cadangan is None or s > cadangan[0]: cadangan = (s, p)
                continue
        else:
            print(f"  {nama} #{k+1}: skor {s:.2f}")
        if best is None or s > best[0]: best = (s, p)
    if best is None and cadangan:
        print(f"  ! {nama}: arah {hadap} tidak tercapai, pakai cadangan"); best = cadangan
    if best:
        dst = f"{OUT}/{nama}_{best[0]:.2f}.png"; shutil.copy(best[1], dst)
        print(f"[OK] {nama} -> skor {best[0]:.2f}"); return dst, best[0]
    return None, -1

def wajah_tajam(path, anchor_name, ref):
    """Potong area wajah, perbaiki dengan anchor (Qwen Edit), tempel balik dengan tepi halus. Untuk full body/pose."""
    from PIL import Image, ImageFilter
    f = FA.get(cv2.imread(path))
    if not f: return path
    b = max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1])).bbox
    im = Image.open(path).convert("RGB"); W_, H_ = im.size
    cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; sz = max(b[2]-b[0], b[3]-b[1]) * 2.4
    x0, y0 = int(max(0, cx-sz/2)), int(max(0, cy-sz/2)); x1, y1 = int(min(W_, cx+sz/2)), int(min(H_, cy+sz/2))
    crop = im.crop((x0, y0, x1, y1)); cw, ch = crop.size
    tmp = f"{COMFY}/input/lucy_crop_tmp.png"; crop.resize((1024, int(1024*ch/cw))).save(tmp)
    pr = ("Make the face of the woman in image 1 exactly identical to the woman in image 2: same eyes, nose, lips, face "
          "shape, eyebrows and skin. Keep the head angle, expression, hair, lighting, clothing and background of image 1 "
          "unchanged. Photorealistic, sharp natural skin texture.")
    out = edit(["lucy_crop_tmp.png", anchor_name], pr, 1024, (int(1024*ch/cw)//16)*16, random.randint(1, 2**31), "tajam_tmp")
    if not out: return path
    baru = Image.open(out).convert("RGB").resize((cw, ch))
    mask = Image.new("L", (cw, ch), 0); m = int(min(cw, ch) * 0.12)
    from PIL import ImageDraw
    ImageDraw.Draw(mask).rectangle((m, m, cw-m, ch-m), fill=255); mask = mask.filter(ImageFilter.GaussianBlur(m/2))
    im.paste(baru, (x0, y0), mask)
    e0 = emb(path); im.save(path + ".tajam.png"); e1 = emb(path + ".tajam.png")
    s0 = -1 if e0 is None else float(e0 @ ref); s1 = -1 if e1 is None else float(e1 @ ref)
    print(f"  tajam {os.path.basename(path)}: {s0:.2f} -> {s1:.2f}")
    if s1 >= s0:
        dst = path.rsplit("_", 1)[0] + f"_{s1:.2f}.png"; os.replace(path + ".tajam.png", dst)
        if dst != path: os.remove(path)
        return dst
    os.remove(path + ".tajam.png"); return path

KEEP = ("Keep her face, facial features, skin tone, hairstyle, hair color and hair length exactly identical to the "
        "reference. Photorealistic, natural skin texture with pores, sharp focus.")
# Default = Lucy. Untuk karakter lain diisi lewat env (CHAR_BODY, CHAR_OUTFIT) oleh Lucy Studio.
BODY = os.environ.get("CHAR_BODY") or ("healthy natural feminine figure, full rounded bust in proportion, slim defined waist, "
        "balanced moderate hips, slightly fuller and lifted buttocks, slim straight legs, upright posture")
OUTFIT = os.environ.get("CHAR_OUTFIT") or "navy turtleneck sweater, cream beige high-waist trousers, white sneakers"
SUDUT = [
    ("A01_kiri45", "将镜头向左旋转45度 (Rotate the camera 45 degrees to the left.)"),
    ("A02_kiri90", "将镜头转为侧面视角 (Turn the camera to a side view.) Her face points toward the LEFT edge of the image. Keep the image upright."),
    ("A03_kanan45", "将镜头向右旋转45度 (Rotate the camera 45 degrees to the right.)"),
    ("A04_kanan90", "将镜头转为侧面视角 (Turn the camera to a side view.) Her face points toward the RIGHT edge of the image. Keep the image upright."),
    ("A05_atas", "将镜头转为俯视 (Turn the camera to a high angle.) She tilts her head up and looks up directly into the camera above her. Keep the outfit exactly the same: " + OUTFIT + "."),
    ("A06_bawah", "将镜头转为仰视 (Turn the camera to a low angle.)"),
    ("A07_closeup", "将镜头转为特写镜头 (Turn the camera to a close-up.)"),
]
EKSPRESI = [
    ("B01_senyum", "Make this person smile warmly showing her upper teeth, eyes slightly squinted from smiling."),
    ("B02_tertawa", "Make this person laugh joyfully with an open mouth, head tilted slightly back."),
    ("B03_kaget", "Make this person look surprised with raised eyebrows and slightly open mouth."),
    ("B04_serius", "Make this person look serious and stern: furrowed eyebrows pulled together, visible creases on her forehead and between the brows, lips pressed, intense direct gaze."),
    ("B05_mikir", "Make this person look thoughtful, eyes glancing up to the side, lips gently pressed."),
    ("B06_ngobrol", "Make this person talk to the camera mid-sentence, mouth open naturally, eyebrows raised."),
]
POSE = [
    ("E01_duduk", "Make this person sit on a simple wooden chair, legs crossed, hands resting on her knee, full body visible."),
    ("E02_jalan", "Make this person walk toward the camera mid-stride, arms swinging naturally, full body visible."),
    ("E03_selfie", "Make this person hold a smartphone at arm's length taking a selfie, smiling, upper body visible."),
    ("E04_pinggang", "Make this person stand with one hand on her hip and weight on one leg, confident, full body visible."),
    ("E05_pegang_produk", "Make this person hold a small product bottle near her cheek with both hands, smiling at the camera, upper body visible."),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("wajah"); ap.add_argument("badan")
    ap.add_argument("--n", type=int, default=2); ap.add_argument("--tahap", default="ABCDET")
    ap.add_argument("--hanya", default="", help="mis. A02,A04,A05,B04,C,D,E (kosong = semua)")
    a = ap.parse_args()
    HANYA[:] = [x.strip() for x in a.hanya.split(",") if x.strip()]
    ref = emb(a.wajah); assert ref is not None, "wajah anchor tidak terdeteksi"
    W = masuk(a.wajah); B = masuk(a.badan)
    hasil = []
    if "A" in a.tahap:
        for nm, pr in SUDUT:
            hd = {"A02_kiri90": "kiri", "A04_kanan90": "kanan", "A05_atas": "dongak"}.get(nm)
            hasil.append((nm,) + shot(nm, [W], pr, 1104, 1472, a.n, angle=True, ref=ref, hadap=hd))
    if "B" in a.tahap:
        for nm, pr in EKSPRESI: hasil.append((nm,) + shot(nm, [W], pr + " " + KEEP + " Same clothing, same background, same framing.", 1104, 1472, a.n, ref=ref))
    full = None
    if "C" in a.tahap:
        pr = ("Create a full-body photo of the woman from image 1, standing straight and facing the camera, the whole body "
              "from head to shoes visible, arms relaxed. Her face and hair must be exactly the same as image 1. Her body "
              "proportions must match image 2. Outfit: " + OUTFIT + ". Body: " + BODY + ". Plain light grey studio background, soft even studio light. " + KEEP)
        full, s = shot("C01_fullbody_depan", [W, B], pr, 896, 1600, max(a.n, 3), ref=ref); hasil.append(("C01_fullbody_depan", full, s))
    if full is None:
        prev = sorted(glob.glob(f"{OUT}/C01_fullbody_depan_*.png")); full = prev[-1] if prev else None
    if full and "D" in a.tahap:
        F = masuk(full)
        def samping(teks):
            return (f"Show the woman from image 1 in a full-body {teks}, posed exactly like the matching figure in image 2. "
                    f"Same face and hair as image 1. Same body proportions as image 2: {BODY}. Same outfit: {OUTFIT}. Whole body from head to shoes visible, plain light grey studio "
                    "background, image upright. " + KEEP)
        for nm, teks, hd in [("D01_full_kiri45", "three-quarter view, her face turned toward the LEFT edge of the image", "kiri"),
                             ("D02_full_kiri90", "side profile view, her face pointing toward the LEFT edge of the image", "kiri"),
                             ("D03_full_kanan45", "three-quarter view, her face turned toward the RIGHT edge of the image", "kanan"),
                             ("D04_full_kanan90", "side profile view, her face pointing toward the RIGHT edge of the image", "kanan")]:
            hasil.append((nm,) + shot(nm, [F, B], samping(teks), 896, 1600, a.n, ref=ref, hadap=hd))
        pr = ("Show the woman from image 1 from directly behind (back view), full body from head to shoes, same hair length "
              f"and color, same outfit, same body proportions as image 2: {BODY}. Plain light grey studio background.")
        hasil.append(("D05_full_belakang",) + shot("D05_full_belakang", [F, B], pr, 896, 1600, 1, ref=ref))
    if full and "E" in a.tahap:
        F = masuk(full)
        for nm, pr in POSE: hasil.append((nm,) + shot(nm, [F], pr + f" Body proportions: {BODY}. " + KEEP + " Same outfit, same studio background.", 896, 1600, a.n, ref=ref))
    if "T" in a.tahap:   # penajam wajah untuk full body & pose
        for f in sorted(glob.glob(f"{OUT}/C*.png") + glob.glob(f"{OUT}/D0[1-4]*.png") + glob.glob(f"{OUT}/E*.png")):
            wajah_tajam(f, W, ref)
    print("\n===== RINGKASAN =====")
    for nm, p, s in hasil: print(f"{nm:22s} {s:.2f}  {os.path.basename(p) if p else '-'}")
