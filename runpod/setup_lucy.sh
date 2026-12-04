#!/usr/bin/env bash
# =============================================================================
# Setup ComfyUI produksi Lucy di RunPod (Community Cloud, RTX 4090, tanpa network volume)
# Dipakai SETIAP kali pod baru dinyalakan (pod dihapus setelah selesai kerja).
#
# Cara pakai (di Terminal/Jupyter pod):
#   wget -qO setup_lucy.sh https://raw.githubusercontent.com/baga31-biia/character-bible-log/main/runpod/setup_lucy.sh
#   bash setup_lucy.sh gambar     # FLUX + SDXL + kunci wajah (±25 GB)
#   bash setup_lucy.sh video      # Wan 2.2 image-to-video + gerak halus (±40 GB)
#   bash setup_lucy.sh semua      # keduanya (±65 GB, butuh container disk ≥ 100 GB)
#
# CATATAN KEAMANAN: repo ini publik. Skrip ini TIDAK berisi foto/LoRA/wajah Lucy
# dan TIDAK berisi token. File privat (LoRA, foto acuan) diunggah manual dari laptop.
# =============================================================================
set -u
MODE="${1:-gambar}"
# Lokasi ComfyUI: template RunPod "ComfyUI" (runpod-slim) memakai /workspace/runpod-slim/ComfyUI.
# Template itu HANYA menyalakan ComfyUI jika env COMFYUI_PASSWORD diisi minimal 12 karakter.
COMFY="${COMFY:-}"
if [ -z "$COMFY" ]; then
  for d in /workspace/runpod-slim/ComfyUI /workspace/ComfyUI /ComfyUI; do [ -d "$d" ] && { COMFY=$d; break; }; done
  [ -z "$COMFY" ] && [ -d /opt/comfyui-baked ] && { mkdir -p /workspace/runpod-slim; cp -a /opt/comfyui-baked /workspace/runpod-slim/ComfyUI; COMFY=/workspace/runpod-slim/ComfyUI; }
  COMFY="${COMFY:-/workspace/ComfyUI}"
fi
M="$COMFY/models"
# Python yang dipakai ComfyUI. Template runpod-slim menjalankan ComfyUI dengan /usr/bin/python3.12
# (BUKAN venv yang aktif di terminal), jadi paket node harus dipasang ke sana.
if [ -d /opt/comfyui-baked ] && [ -x /usr/bin/python3.12 ]; then PY=/usr/bin/python3.12; else PY=$(command -v python3); fi
PIP="$PY -m pip"
GAGAL=()
mulai=$(date +%s)

log(){ echo -e "\n\033[1;36m[LUCY] $*\033[0m"; }

# unduh URL -> folder [nama]; dilewati jika sudah ada; tidak menghentikan skrip bila gagal
dl(){
  local url="$1" dir="$2" name="${3:-$(basename "${1%%\?*}")}"
  mkdir -p "$dir"
  if [ -s "$dir/$name" ]; then echo "  ada: $name"; return; fi
  echo "  unduh: $name"
  if command -v aria2c >/dev/null; then
    aria2c -q -x16 -s16 -k1M --allow-overwrite=true -d "$dir" -o "$name" "$url" || { rm -f "$dir/$name"; GAGAL+=("$name"); }
  else
    wget -q -O "$dir/$name" "$url" || { rm -f "$dir/$name"; GAGAL+=("$name"); }
  fi
}
HF=https://huggingface.co

# ---------- 1. ComfyUI + alat dasar ----------
log "1/5 ComfyUI ($COMFY)"
command -v aria2c >/dev/null || (apt-get update -qq && apt-get install -y -qq aria2 >/dev/null) || true
if [ ! -d "$COMFY" ]; then
  git clone -q https://github.com/comfyanonymous/ComfyUI "$COMFY"
  $PIP install -q -r "$COMFY/requirements.txt"
fi

# ---------- 2. Custom nodes ----------
log "2/5 Custom nodes"
cd "$COMFY/custom_nodes"
node(){ local repo="$1"; local d; d=$(basename "$repo")
  [ -d "$d" ] || git clone -q --depth 1 "https://github.com/$repo" "$d"
  [ -f "$d/requirements.txt" ] && $PIP install -q -r "$d/requirements.txt" >/dev/null 2>&1 || true; }
node ltdrdata/ComfyUI-Manager
node kijai/ComfyUI-KJNodes
node rgthree/rgthree-comfy
node Kosinkadink/ComfyUI-VideoHelperSuite
node Fannovel16/comfyui_controlnet_aux          # pose (DWPose/OpenPose), depth
if [ "$MODE" != "video" ]; then
  node cubiq/ComfyUI_IPAdapter_plus             # IP-Adapter FaceID
  node cubiq/ComfyUI_InstantID                  # InstantID
  node lldacing/ComfyUI_PuLID_Flux_ll           # PuLID untuk FLUX
  node ltdrdata/ComfyUI-Impact-Pack             # FaceDetailer
  node ltdrdata/ComfyUI-Impact-Subpack
  node Gourieff/ComfyUI-ReActor                 # tukar wajah + restore
  # Tambalan: PuLID_Flux_ll belum cocok dengan ComfyUI >= 0.45 (argumen timestep_zero_index)
  grep -q 'attn_mask: Tensor = None, \*\*kwargs' ComfyUI_PuLID_Flux_ll/PulidFluxHook.py 2>/dev/null || \
    sed -i 's/^\(    attn_mask: Tensor = None,\)$/\1 **kwargs,/' ComfyUI_PuLID_Flux_ll/PulidFluxHook.py 2>/dev/null || true
fi
if [ "$MODE" != "gambar" ]; then
  node Fannovel16/ComfyUI-Frame-Interpolation   # RIFE (gerak lebih mulus)
  node kijai/ComfyUI-LivePortraitKJ             # mikro-ekspresi
fi
$PIP install -q insightface onnxruntime-gpu facexlib pykalman >/dev/null 2>&1 || true
$PIP install -q --no-deps facenet-pytorch >/dev/null 2>&1 || true   # PuLID FLUX; --no-deps agar torch tidak diturunkan

# ---------- 3. Model gambar ----------
if [ "$MODE" != "video" ]; then
  log "3/5 Model gambar: FLUX, SDXL, pengunci wajah"
  dl $HF/Comfy-Org/flux1-dev/resolve/main/flux1-dev-fp8.safetensors            "$M/checkpoints"
  dl $HF/SG161222/RealVisXL_V5.0/resolve/main/RealVisXL_V5.0_fp16.safetensors   "$M/checkpoints"
  dl $HF/guozinan/PuLID/resolve/main/pulid_flux_v0.9.1.safetensors              "$M/pulid"
  dl $HF/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl.bin   "$M/ipadapter"
  dl $HF/h94/IP-Adapter-FaceID/resolve/main/ip-adapter-faceid-plusv2_sdxl_lora.safetensors "$M/loras"
  dl $HF/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors     "$M/clip_vision" CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors
  dl $HF/InstantX/InstantID/resolve/main/ip-adapter.bin                         "$M/instantid"
  dl $HF/InstantX/InstantID/resolve/main/ControlNetModel/diffusion_pytorch_model.safetensors "$M/controlnet" instantid_controlnet.safetensors
  dl https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128.onnx "$M/insightface"
  dl https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth "$M/facerestore_models"
  # EVA-CLIP untuk PuLID FLUX (kalau tidak, diunduh saat generate pertama & bikin lama)
  dl $HF/QuanSun/EVA-CLIP/resolve/main/EVA02_CLIP_L_336_psz14_s6B.pt "$M/clip"
  # antelopev2 (dibutuhkan InstantID/PuLID)
  if [ ! -f "$M/insightface/models/antelopev2/glintr100.onnx" ]; then
    for f in 1k3d68.onnx 2d106det.onnx genderage.onnx glintr100.onnx scrfd_10g_bnkps.onnx; do
      dl $HF/DIAMONIK7777/antelopev2/resolve/main/$f "$M/insightface/models/antelopev2"
    done
  fi
fi

# ---------- 3b. Pipeline edit (Qwen-Image-Edit + VLM deskripsi) + node Lucy ----------
if [ "$MODE" != "video" ]; then
  log "3b/5 Qwen-Image-Edit + Qwen-VL (image-to-text) + node Lucy"
  RAW=https://raw.githubusercontent.com/baga31-biia/character-bible-log/main
  mkdir -p "$COMFY/custom_nodes/ComfyUI-Lucy"
  wget -qO "$COMFY/custom_nodes/ComfyUI-Lucy/__init__.py" $RAW/comfyui_lucy/__init__.py || GAGAL+=("node-Lucy")
  wget -qO /workspace/lucy_pipeline.py $RAW/runpod/workflows/lucy_pipeline.py || true
  wget -qO /tmp/unduh_edit.py $RAW/runpod/unduh_edit.py && $PY /tmp/unduh_edit.py "$M" || GAGAL+=("qwen-edit/vlm")
  $PIP install -q "qwen-vl-utils" accelerate >/dev/null 2>&1 || true
fi

# ---------- 4. Model video ----------
if [ "$MODE" != "gambar" ]; then
  log "4/5 Model video: Wan 2.2 I2V 14B (fp8) + Lightning 4 langkah"
  W=$HF/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files
  dl $W/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors "$M/diffusion_models"
  dl $W/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors  "$M/diffusion_models"
  dl $W/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors              "$M/text_encoders"
  dl $W/vae/wan_2.1_vae.safetensors                                       "$M/vae"
  K=$HF/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_Lightx2v
  dl $K/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_64_fp16.safetensors "$M/loras"
  dl $K/Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_64_fp16.safetensors  "$M/loras"
fi

# ---------- 5. Folder kerja Lucy ----------
log "5/5 Folder kerja"
mkdir -p /workspace/lucy/{acuan,lora,masuk,hasil}
echo "  Unggah manual dari laptop (JANGAN ke GitHub):"
echo "   - LoRA Lucy  -> /workspace/lucy/lora/  lalu salin ke $M/loras/"
echo "   - Foto acuan -> /workspace/lucy/acuan/"

selesai=$(( ($(date +%s) - mulai) / 60 ))
log "SELESAI dalam ${selesai} menit. Mode: $MODE"
if [ ${#GAGAL[@]} -gt 0 ]; then
  echo -e "\033[1;31m  GAGAL diunduh: ${GAGAL[*]}\033[0m  (laporkan ke Claude)"
else
  echo "  Semua file terunduh."
fi
# Muat ulang ComfyUI agar node baru terbaca (template runpod-slim tidak me-restart otomatis)
if pgrep -f "main.py --enable-manager" >/dev/null; then
  log "Restart ComfyUI"
  pkill -f "main.py --enable-manager"; sleep 3
  (cd "$COMFY" && nohup $PY main.py --enable-manager --listen 127.0.0.1 --port 18188 > /workspace/comfy.log 2>&1 &)
  echo "  Log: /workspace/comfy.log (cek baris IMPORT FAILED)"
fi
df -h /workspace | tail -1
echo "  Jalankan / restart ComfyUI dari menu pod, lalu buka port 8188."
