# Uji produksi Lucy di RunPod: 2 gambar (SDXL+LoRA+ReActor, FLUX+PuLID) + 1 video Wan 2.2 I2V.
# Jalankan di pod:  python uji_lucy.py [gambar|video|semua]
import json, os, random, sys, time, urllib.request, shutil, glob

API = "http://127.0.0.1:18188"
COMFY = "/workspace/runpod-slim/ComfyUI"
LUCY = "/workspace/lucy"
MODE = sys.argv[1] if len(sys.argv) > 1 else "semua"

def get(p):
    return json.load(urllib.request.urlopen(API + p, timeout=60))

def post(p, d):
    r = urllib.request.Request(API + p, json.dumps(d).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=60))
    except urllib.error.HTTPError as e:
        print("ERROR dari ComfyUI:", e.read().decode()[:3000]); raise

INFO = get("/object_info")

def cari(*nama):
    for n in nama:
        if n in INFO: return n
    for n in nama:
        for k in INFO:
            if k.lower() == n.lower(): return k
    return None

def lengkapi(wf):
    """Isi input wajib yang belum diisi dengan nilai default dari object_info."""
    for nid, node in wf.items():
        ct = node["class_type"]
        if ct not in INFO:
            raise SystemExit(f"Node tidak ada di ComfyUI: {ct}")
        req = INFO[ct]["input"].get("required", {})
        for k, spec in req.items():
            if k in node["inputs"]: continue
            t = spec[0]; opt = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(t, list):
                node["inputs"][k] = t[0] if t else ""
            elif "default" in opt:
                node["inputs"][k] = opt["default"]
            else:
                print(f"  ! {ct}.{k} ({t}) belum diisi")
    return wf

def jalankan(nama, wf, batas=1800):
    wf = lengkapi(wf)
    os.makedirs(f"{LUCY}/hasil", exist_ok=True)
    json.dump(wf, open(f"{LUCY}/hasil/{nama}_workflow_api.json", "w"), indent=1)
    os.makedirs(f"{COMFY}/user/default/workflows", exist_ok=True)
    json.dump(wf, open(f"{COMFY}/user/default/workflows/Lucy_{nama}_api.json", "w"), indent=1)
    t0 = time.time()
    pid = post("/prompt", {"prompt": wf})["prompt_id"]
    print(f"[{nama}] antre {pid}")
    while time.time() - t0 < batas:
        h = get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                for m in st.get("messages", []):
                    if m[0] == "execution_error": print(json.dumps(m[1], indent=1)[:3000])
                raise SystemExit(f"[{nama}] GAGAL")
            files = []
            for out in h[pid]["outputs"].values():
                for key in ("images", "gifs", "videos", "animated"):
                    for f in out.get(key, []) or []:
                        if isinstance(f, dict) and "filename" in f:
                            src = os.path.join(COMFY, "output", f.get("subfolder", ""), f["filename"])
                            dst = f"{LUCY}/hasil/{f['filename']}"
                            if os.path.exists(src): shutil.copy(src, dst); files.append(dst)
            print(f"[{nama}] SELESAI {time.time()-t0:.0f} dtk -> {files}")
            return files
        time.sleep(3)
    raise SystemExit(f"[{nama}] waktu habis")

def salin_input(path):
    nama = os.path.basename(path)
    shutil.copy(path, f"{COMFY}/input/{nama}")
    return nama

ACUAN = salin_input(f"{LUCY}/acuan/ACUAN_wajah_depan_utama.png")
NEG = ("hijab, headscarf, blurry, lowres, plastic skin, overly smooth skin, glowing skin, airbrushed, "
       "deformed eyes, asymmetric pupils, extra fingers, bad hands, watermark, text, cartoon, 3d render")
POS_SDXL = ("lcyvx woman, three-quarter view turned to the right, soft natural smile, looking at the camera, "
            "long dark hair, wearing a cream knit cardigan over a white t-shirt, standing in a cozy minimalist "
            "Indonesian coffee shop, warm afternoon window light, casual phone photo, natural skin texture, "
            "visible pores, realistic eyes")
HAIR = ("shoulder-to-chest length layered hair in warm dark chocolate brown with subtle lighter brown highlights, "
        "soft side part slightly off-center, natural volume at the crown, ends softly curving inward, "
        "a few loose face-framing strands, not black, not center part, not sleek straight")
POS_FLUX = ("candid smartphone photo of a young Indonesian woman with " + HAIR + ", three-quarter view, "
            "soft natural smile looking at the camera, wearing a cream knit cardigan over a white t-shirt, "
            "standing in a cozy minimalist Indonesian coffee shop, warm afternoon window light, natural skin "
            "texture with visible pores, realistic eyes, no makeup look")
SEED = random.randint(1, 2**31)

# ---------- A. SDXL RealVisXL + LoRA Lucy v3 + ReActor (kunci wajah) ----------
def wf_sdxl():
    reactor = cari("ReActorFaceSwap")
    wf = {
      "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "RealVisXL_V5.0_fp16.safetensors"}},
      "2": {"class_type": "LoraLoader", "inputs": {"model": ["1", 0], "clip": ["1", 1],
            "lora_name": "lucy_lora_v3.safetensors", "strength_model": 0.85, "strength_clip": 0.85}},
      "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": POS_SDXL}},
      "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 1], "text": NEG}},
      "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
      "6": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0],
            "latent_image": ["5", 0], "seed": SEED, "steps": 30, "cfg": 5.0,
            "sampler_name": "dpmpp_2m", "scheduler": "karras", "denoise": 1.0}},
      "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
      "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "A_sdxl_mentah"}},
    }
    if reactor:
        wf["9"] = {"class_type": "LoadImage", "inputs": {"image": ACUAN}}
        wf["10"] = {"class_type": reactor, "inputs": {"enabled": True, "input_image": ["7", 0], "source_image": ["9", 0],
                    "swap_model": "inswapper_128.onnx", "face_restore_model": "GFPGANv1.4.pth",
                    "face_restore_visibility": 0.35, "codeformer_weight": 0.5,
                    "input_faces_index": "0", "source_faces_index": "0"}}
        wf["11"] = {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "A_sdxl_kunci"}}
    else:
        print("  ! ReActor tidak ditemukan, hanya hasil mentah")
    return wf

# ---------- B. FLUX dev + PuLID (kunci wajah saat generate) ----------
def wf_flux():
    ml = cari("PulidFluxModelLoader"); ev = cari("PulidFluxEvaClipLoader")
    fa = cari("PulidFluxInsightFaceLoader"); ap = cari("ApplyPulidFlux")
    wf = {
      "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux1-dev-fp8.safetensors"}},
      "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": POS_FLUX}},
      "4": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["3", 0], "guidance": 3.0}},
      "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
      "6": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 0],
            "latent_image": ["5", 0], "seed": SEED, "steps": 25, "cfg": 1.0,
            "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
      "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
      "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "B_flux_pulid"}},
    }
    if all([ml, ev, fa, ap]):
        wf["20"] = {"class_type": ml, "inputs": {"pulid_file": "pulid_flux_v0.9.1.safetensors"}}
        wf["21"] = {"class_type": ev, "inputs": {}}
        wf["22"] = {"class_type": fa, "inputs": {"provider": "CUDA"}}
        wf["23"] = {"class_type": "LoadImage", "inputs": {"image": ACUAN}}
        wf["24"] = {"class_type": ap, "inputs": {"model": ["1", 0], "pulid_flux": ["20", 0], "eva_clip": ["21", 0],
                    "face_analysis": ["22", 0], "image": ["23", 0], "weight": 0.95, "start_at": 0.0, "end_at": 1.0}}
        wf["6"]["inputs"]["model"] = ["24", 0]
    else:
        print("  ! Node PuLID tidak lengkap:", ml, ev, fa, ap)
    return wf

# ---------- C. Wan 2.2 I2V 14B + Lightning 4 langkah ----------
def wf_video(gambar_awal):
    W = 480; H = 832; FRAMES = 81
    lora_h = sorted(glob.glob(f"{COMFY}/models/loras/*I2V*HIGH*"))[0].split("/")[-1]
    lora_l = sorted(glob.glob(f"{COMFY}/models/loras/*I2V*LOW*"))[0].split("/")[-1]
    pos = ("the young woman talks cheerfully to the camera at a normal lively pace, quick natural head turns, "
           "she tucks her hair behind her ear, expressive eyebrows, natural blinking, real-time speed, "
           "handheld phone camera with slight natural shake, realistic")
    neg = "slow motion, distorted face, morphing, extra fingers, blurry, flicker, static image, text, watermark"
    wf = {
      "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
      "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}},
      "3": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": lora_h, "strength_model": 1.0}},
      "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": lora_l, "strength_model": 1.0}},
      "5": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["3", 0], "shift": 5.0}},
      "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["4", 0], "shift": 5.0}},
      "7": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan"}},
      "8": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
      "9": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": pos}},
      "10": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["7", 0], "text": neg}},
      "11": {"class_type": "LoadImage", "inputs": {"image": gambar_awal}},
      "12": {"class_type": "WanImageToVideo", "inputs": {"positive": ["9", 0], "negative": ["10", 0], "vae": ["8", 0],
             "start_image": ["11", 0], "width": W, "height": H, "length": FRAMES, "batch_size": 1}},
      "30": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 5.0}},
      # tahap 1: high-noise TANPA Lightning, cfg 3.5 -> gerak lebih hidup
      "13": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["30", 0], "positive": ["12", 0], "negative": ["12", 1],
             "latent_image": ["12", 2], "add_noise": "enable", "noise_seed": SEED, "steps": 8, "cfg": 3.5,
             "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "end_at_step": 2,
             "return_with_leftover_noise": "enable"}},
      # tahap 2: high-noise + Lightning
      "31": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["5", 0], "positive": ["12", 0], "negative": ["12", 1],
             "latent_image": ["13", 0], "add_noise": "disable", "noise_seed": SEED, "steps": 8, "cfg": 1.0,
             "sampler_name": "euler", "scheduler": "simple", "start_at_step": 2, "end_at_step": 4,
             "return_with_leftover_noise": "enable"}},
      # tahap 3: low-noise + Lightning (detail)
      "14": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["6", 0], "positive": ["12", 0], "negative": ["12", 1],
             "latent_image": ["31", 0], "add_noise": "disable", "noise_seed": SEED, "steps": 8, "cfg": 1.0,
             "sampler_name": "euler", "scheduler": "simple", "start_at_step": 4, "end_at_step": 10000,
             "return_with_leftover_noise": "disable"}},
      "15": {"class_type": "VAEDecode", "inputs": {"samples": ["14", 0], "vae": ["8", 0]}},
    }
    gambar = ["15", 0]; fps = 16
    if "RIFE VFI" in INFO:   # tambah frame 2x -> 32 fps, gerak lebih halus
        wf["18"] = {"class_type": "RIFE VFI", "inputs": {"frames": ["15", 0], "multiplier": 2}}
        gambar = ["18", 0]; fps = 32
    if "CreateVideo" in INFO and "SaveVideo" in INFO:
        wf["16"] = {"class_type": "CreateVideo", "inputs": {"images": gambar, "fps": fps}}
        wf["17"] = {"class_type": "SaveVideo", "inputs": {"video": ["16", 0], "filename_prefix": "video/C_wan22_lucy", "format": "mp4", "codec": "h264"}}
    else:
        wf["17"] = {"class_type": "VHS_VideoCombine", "inputs": {"images": gambar, "frame_rate": fps, "loop_count": 0,
                    "filename_prefix": "C_wan22_lucy", "format": "video/h264-mp4", "pingpong": False, "save_output": True}}
    return wf

hasil = []
if MODE in ("gambar", "semua"):
    hasil += jalankan("B_flux", wf_flux())   # jalur utama gambar (SDXL+ReActor tidak dipakai lagi)
if MODE in ("video", "semua"):
    awal = salin_input(f"{LUCY}/acuan/GAYA_jalan_kota_senyum.png")
    hasil += jalankan("C_video", wf_video(awal), batas=2400)
print("SEMUA HASIL:", hasil)
