# Pipeline Lucy ala platform generate: upload gambar + permintaan singkat -> hasil.
#   FOTO : Describe (orang/produk/tempat, DIKUNCI) -> Prompt Builder -> Qwen-Image-Edit (multi gambar)
#          -> buat N variasi -> pilih wajah paling mirip (skor) -> simpan
#   VIDEO: gambar awal (hasil FOTO) + Describe produk -> Prompt Builder gerak -> Wan 2.2 3 tahap -> RIFE 32 fps
# Contoh (di pod):
#   python lucy_pipeline.py foto --orang /workspace/lucy/acuan/ACUAN_wajah_depan_utama.png \
#        --produk /workspace/lucy/produk/depan.jpg --minta "Lucy di kamar kos pegang produk, senyum ke kamera"
#   python lucy_pipeline.py video --gambar /workspace/lucy/hasil/FOTO_terbaik_00001_.png \
#        --produk /workspace/lucy/produk/depan.jpg --minta "review singkat, angkat produk ke kamera"
# Setiap workflow juga disimpan ke menu Workflows ComfyUI (Lucy_FOTO_api / Lucy_VIDEO_api) supaya bisa
# dipakai langsung dari layar ComfyUI: ganti gambar di node Load Image, tulis permintaan, klik Run.
import argparse, json, os, random, shutil, sys, time, urllib.request, glob

API = "http://127.0.0.1:18188"
COMFY = "/workspace/runpod-slim/ComfyUI"
LUCY = "/workspace/lucy"


def get(p):
    return json.load(urllib.request.urlopen(API + p, timeout=60))


def post(p, d):
    r = urllib.request.Request(API + p, json.dumps(d).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=60))
    except urllib.error.HTTPError as e:
        print("ERROR dari ComfyUI:", e.read().decode()[:3000]); raise


INFO = get("/object_info")


def pilihan(node, inp):
    return INFO[node]["input"]["required"][inp][0]


def cari_file(node, inp, *kata, wajib=True):
    for f in pilihan(node, inp):
        if all(k.lower() in f.lower() for k in kata):
            return f
    if wajib:
        raise SystemExit(f"File model {kata} tidak ada di {node}.{inp}. Jalankan: bash setup_lucy.sh edit")
    return None


def lengkapi(wf):
    for node in wf.values():
        ct = node["class_type"]
        if ct not in INFO:
            raise SystemExit(f"Node tidak ada: {ct} (cek custom node / restart ComfyUI)")
        for k, spec in INFO[ct]["input"].get("required", {}).items():
            if k in node["inputs"]:
                continue
            t = spec[0]; opt = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(t, list):
                node["inputs"][k] = t[0] if t else ""
            elif "default" in opt:
                node["inputs"][k] = opt["default"]
    return wf


def jalankan(nama, wf, batas=2400):
    wf = lengkapi(wf)
    os.makedirs(f"{LUCY}/hasil", exist_ok=True)
    os.makedirs(f"{COMFY}/user/default/workflows", exist_ok=True)
    json.dump(wf, open(f"{COMFY}/user/default/workflows/Lucy_{nama}_api.json", "w"), indent=1)
    t0 = time.time(); pid = post("/prompt", {"prompt": wf})["prompt_id"]
    print(f"[{nama}] antre {pid}")
    while time.time() - t0 < batas:
        h = get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                for m in st.get("messages", []):
                    if m[0] == "execution_error":
                        print(m[1].get("node_type"), m[1].get("exception_message"))
                raise SystemExit(f"[{nama}] GAGAL")
            files, teks = [], []
            for out in h[pid]["outputs"].values():
                for t in out.get("text", []) or []:
                    teks.append(t)
                for key in ("images", "gifs", "videos", "animated"):
                    for f in out.get(key, []) or []:
                        if isinstance(f, dict) and "filename" in f and f.get("type") == "output":
                            src = os.path.join(COMFY, "output", f.get("subfolder", ""), f["filename"])
                            dst = f"{LUCY}/hasil/{f['filename']}"
                            if os.path.exists(src):
                                shutil.copy(src, dst); files.append(dst)
            for t in teks:
                print("-" * 60); print(t)
            print(f"[{nama}] SELESAI {time.time()-t0:.0f} dtk -> {files}")
            open(f"{LUCY}/hasil/{nama}_catatan.txt", "a").write("\n\n".join(teks) + "\n")
            return files
        time.sleep(3)
    raise SystemExit(f"[{nama}] waktu habis")


def masukkan(path):
    nama = os.path.basename(path)
    shutil.copy(path, f"{COMFY}/input/{nama}")
    return nama


def vlm():
    return pilihan("LucyDescribe", "vlm")[0]


# ------------------------------------------------------------------ FOTO
def wf_foto(orang, produk, tempat, minta, gaya, jumlah, lebar, tinggi, langkah):
    V = vlm()
    unet = cari_file("UNETLoader", "unet_name", "qwen", "edit")
    clip = cari_file("CLIPLoader", "clip_name", "qwen_2.5_vl")
    vae = cari_file("VAELoader", "vae_name", "qwen_image")
    lora = cari_file("LoraLoaderModelOnly", "lora_name", "qwen", "edit", "lightning", wajib=False)
    seed = random.randint(1, 2**31)
    wf = {
        # ===== INPUT (yang diganti user) =====
        "1": {"class_type": "LoadImage", "inputs": {"image": orang}, "_meta": {"title": "INPUT 1 - Foto Lucy"}},
        "50": {"class_type": "LucyPromptBuilder", "_meta": {"title": "INPUT - Permintaan (bahasa Indonesia boleh)"},
               "inputs": {"permintaan": minta, "mode": "foto_edit", "gaya": gaya, "vlm": V, "lepas_vram": True}},
        # ===== 1. image-to-text, dikunci =====
        "40": {"class_type": "LucyDescribe", "inputs": {"image": ["1", 0], "fokus": "orang", "vlm": V}},
        # ===== 3. Qwen-Image-Edit =====
        "10": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "11": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip, "type": "qwen_image"}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "14": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["10", 0], "shift": 3.0}},
        "20": {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": ["1", 0], "upscale_method": "lanczos", "megapixels": 1.0}},
        "30": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["11", 0], "vae": ["12", 0],
               "prompt": ["50", 0], "image1": ["20", 0]}},
        "31": {"class_type": "TextEncodeQwenImageEditPlus", "inputs": {"clip": ["11", 0], "vae": ["12", 0],
               "prompt": "blurry, deformed hands, extra fingers, changed face, different hair color, changed product label, text artifacts",
               "image1": ["20", 0]}},
        "32": {"class_type": "EmptySD3LatentImage", "inputs": {"width": lebar, "height": tinggi, "batch_size": jumlah}},
        "33": {"class_type": "KSampler", "inputs": {"model": ["14", 0], "positive": ["30", 0], "negative": ["31", 0],
               "latent_image": ["32", 0], "seed": seed, "steps": langkah, "cfg": 1.0 if lora else 2.5,
               "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "34": {"class_type": "VAEDecode", "inputs": {"samples": ["33", 0], "vae": ["12", 0]}},
        # ===== 4. pilih wajah terbaik =====
        "60": {"class_type": "LucyFaceSelect", "inputs": {"gambar": ["34", 0], "acuan_wajah": ["1", 0], "batas": 0.80}},
        "61": {"class_type": "SaveImage", "inputs": {"images": ["60", 0], "filename_prefix": "FOTO_terbaik"}},
        "62": {"class_type": "SaveImage", "inputs": {"images": ["34", 0], "filename_prefix": "FOTO_semua"}},
        "70": {"class_type": "LucyShowText", "inputs": {"teks": ["50", 0]}},
        "71": {"class_type": "LucyShowText", "inputs": {"teks": ["60", 2]}},
        "72": {"class_type": "LucyShowText", "inputs": {"teks": ["50", 1]}},
    }
    wf["50"]["inputs"]["desk_orang"] = ["40", 0]
    if lora:
        wf["13"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["10", 0], "lora_name": lora, "strength_model": 1.0}}
        wf["14"]["inputs"]["model"] = ["13", 0]
    for no, (path, fokus, slot) in enumerate([(produk, "produk", "image2"), (tempat, "tempat", "image3")]):
        if not path:
            continue
        li, sc, ds = str(2 + no), str(21 + no), str(41 + no)
        wf[li] = {"class_type": "LoadImage", "inputs": {"image": path},
                  "_meta": {"title": f"INPUT {2+no} - Foto {fokus}"}}
        wf[sc] = {"class_type": "ImageScaleToTotalPixels", "inputs": {"image": [li, 0], "upscale_method": "lanczos", "megapixels": 1.0}}
        wf[ds] = {"class_type": "LucyDescribe", "inputs": {"image": [li, 0], "fokus": fokus, "vlm": V}}
        wf["50"]["inputs"][f"desk_{fokus}"] = [ds, 0]
        wf["30"]["inputs"][slot] = [sc, 0]
        wf["31"]["inputs"][slot] = [sc, 0]
    return wf


# ------------------------------------------------------------------ VIDEO
def wf_video(gambar, produk, minta, gaya, detik):
    V = vlm()
    lh = cari_file("LoraLoaderModelOnly", "lora_name", "I2V", "HIGH")
    ll = cari_file("LoraLoaderModelOnly", "lora_name", "I2V", "LOW")
    seed = random.randint(1, 2**31)
    frames = 16 * detik + 1
    wf = {
        "11": {"class_type": "LoadImage", "inputs": {"image": gambar}, "_meta": {"title": "INPUT 1 - Gambar awal (hasil FOTO)"}},
        "50": {"class_type": "LucyPromptBuilder", "_meta": {"title": "INPUT - Permintaan gerak"},
               "inputs": {"permintaan": minta, "mode": "video_gerak", "gaya": gaya, "vlm": V, "lepas_vram": True}},
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
        "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lh, "strength_model": 1.0}},
        "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": ll, "strength_model": 1.0}},
        "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
        "30": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 5.0}},
        "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
        "8": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": ["50", 0]}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text":
               "slow motion, morphing product, changing label text, distorted face, extra fingers, blurry, flicker, static image, watermark"}},
        "12": {"class_type": "WanImageToVideo", "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["8", 0],
               "start_image": ["11", 0], "width": 480, "height": 832, "length": frames, "batch_size": 1}},
        "13": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["30", 0], "positive": ["12", 0], "negative": ["12", 1],
               "latent_image": ["12", 2], "add_noise": "enable", "noise_seed": seed, "steps": 8, "cfg": 3.5,
               "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "end_at_step": 2, "return_with_leftover_noise": "enable"}},
        "31": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["5", 0], "positive": ["12", 0], "negative": ["12", 1],
               "latent_image": ["13", 0], "add_noise": "disable", "noise_seed": seed, "steps": 8, "cfg": 1.0,
               "sampler_name": "euler", "scheduler": "simple", "start_at_step": 2, "end_at_step": 4, "return_with_leftover_noise": "enable"}},
        "14": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["6", 0], "positive": ["12", 0], "negative": ["12", 1],
               "latent_image": ["31", 0], "add_noise": "disable", "noise_seed": seed, "steps": 8, "cfg": 1.0,
               "sampler_name": "euler", "scheduler": "simple", "start_at_step": 4, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["8", 0]}},
        "70": {"class_type": "LucyShowText", "inputs": {"teks": ["50", 0]}},
    }
    if produk:
        wf["21"] = {"class_type": "LoadImage", "inputs": {"image": produk}, "_meta": {"title": "INPUT 2 - Foto produk"}}
        wf["41"] = {"class_type": "LucyDescribe", "inputs": {"image": ["21", 0], "fokus": "produk", "vlm": V}}
        wf["50"]["inputs"]["desk_produk"] = [ "41", 0]
    img, fps = ["15", 0], 16
    if "RIFE VFI" in INFO:
        wf["18"] = {"class_type": "RIFE VFI", "inputs": {"frames": ["15", 0], "multiplier": 2}}
        img, fps = ["18", 0], 32
    if "CreateVideo" in INFO and "SaveVideo" in INFO:
        wf["16"] = {"class_type": "CreateVideo", "inputs": {"images": img, "fps": fps}}
        wf["17"] = {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": "video/VIDEO_lucy", "format": "mp4", "codec": "h264"}}
    else:
        wf["17"] = {"class_type": "VHS_VideoCombine", "inputs": {"images": img, "frame_rate": fps, "loop_count": 0,
                    "filename_prefix": "VIDEO_lucy", "format": "video/h264-mp4", "pingpong": False, "save_output": True}}
    return wf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["foto", "video"])
    ap.add_argument("--orang", default=f"{LUCY}/acuan/ACUAN_wajah_depan_utama.png")
    ap.add_argument("--produk"); ap.add_argument("--tempat"); ap.add_argument("--gambar")
    ap.add_argument("--minta", required=True)
    ap.add_argument("--gaya", default="foto HP candid", choices=["foto HP candid", "foto studio produk", "konten review TikTok"])
    ap.add_argument("--jumlah", type=int, default=4)
    ap.add_argument("--ukuran", default="896x1152", help="lebar x tinggi foto (4:5 = 896x1152, 9:16 = 768x1344)")
    ap.add_argument("--langkah", type=int, default=8)
    ap.add_argument("--detik", type=int, default=5)
    a = ap.parse_args()
    pr = masukkan(a.produk) if a.produk else None
    if a.mode == "foto":
        w, h = map(int, a.ukuran.split("x"))
        tp = masukkan(a.tempat) if a.tempat else None
        jalankan("FOTO", wf_foto(masukkan(a.orang), pr, tp, a.minta, a.gaya, a.jumlah, w, h, a.langkah))
    else:
        if not a.gambar:
            a.gambar = sorted(glob.glob(f"{LUCY}/hasil/FOTO_terbaik_*.png"))[-1]
        jalankan("VIDEO", wf_video(masukkan(a.gambar), pr, a.minta, a.gaya, a.detik))
