# Cari & unduh model Qwen-Image-Edit terbaru (fp8) + Lightning + VLM penulis deskripsi (Qwen-VL).
# Dipanggil oleh setup_lucy.sh. Nama file dicari otomatis dari API Hugging Face (tidak di-hardcode).
import os, re, sys, json, subprocess, urllib.request
M = sys.argv[1]
os.environ["HF_HUB_DISABLE_XET"] = "1"
def daftar(repo):
    return [s["rfilename"] for s in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60))["siblings"]]
def versi(f):
    m = re.findall(r"(25\d\d|26\d\d)", f); return max(m) if m else "0"
def unduh(repo, f, dir_):
    os.makedirs(dir_, exist_ok=True); nama = os.path.basename(f); tujuan = os.path.join(dir_, nama)
    if os.path.exists(tujuan) and os.path.getsize(tujuan) > 0: print("  ada:", nama); return
    print("  unduh:", nama)
    r = subprocess.run(["aria2c", "-q", "-x16", "-s16", "-k1M", "-d", dir_, "-o", nama, f"https://huggingface.co/{repo}/resolve/main/{f}"])
    if r.returncode: print("  GAGAL:", nama); open("/workspace/GAGAL_edit.txt", "a").write(nama + "\n")
gagal = 0
try:
    R = "Comfy-Org/Qwen-Image-Edit_ComfyUI"; fs = daftar(R)
    cand = [f for f in fs if "diffusion_models" in f and "fp8" in f and "edit" in f.lower()]
    best = max(cand, key=versi); print("Qwen-Image-Edit:", best); unduh(R, best, f"{M}/diffusion_models")
    R2 = "Comfy-Org/Qwen-Image_ComfyUI"; fs2 = daftar(R2)
    te = [f for f in fs2 if "text_encoders" in f and "qwen_2.5_vl_7b" in f and "fp8" in f][0]; unduh(R2, te, f"{M}/text_encoders")
    va = [f for f in fs2 if f.endswith("qwen_image_vae.safetensors")][0]; unduh(R2, va, f"{M}/vae")
    R3 = "lightx2v/Qwen-Image-Lightning"; fs3 = daftar(R3)
    v = versi(best)
    lc = [f for f in fs3 if "Edit" in f and v in f and "8steps" in f and f.endswith(".safetensors") and "fp8" not in f.lower()] \
      or [f for f in fs3 if "Edit" in f and "8steps" in f and f.endswith(".safetensors")]
    if lc: l = max(lc, key=versi); print("Lightning:", l); unduh(R3, l, f"{M}/loras")
except Exception as e:
    print("GAGAL Qwen-Image-Edit:", e); gagal = 1
try:
    from huggingface_hub import snapshot_download
    for repo in ["Qwen/Qwen2.5-VL-7B-Instruct"]:
        d = f"{M}/LLM/{repo.split('/')[1]}"
        if not os.path.exists(f"{d}/config.json"):
            print("  unduh VLM:", repo); snapshot_download(repo, local_dir=d, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"])
        else: print("  ada VLM:", repo)
except Exception as e:
    print("GAGAL VLM:", e); gagal = 1
sys.exit(gagal)
