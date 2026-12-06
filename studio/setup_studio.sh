#!/bin/bash
# Setup Lucy Studio v2 di pod template Hearmeman (hearmeman/comfyui-qwen-template:v18)
#   bash setup_studio.sh            -> semua (gambar + video + prompt enhancer)
# Catatan penting: ComfyUI dijalankan ulang TANPA --use-sage-attention (Qwen + sage di A40 = gambar hitam).
set -u
C=/ComfyUI; M=$C/models; HF=https://huggingface.co
export HF_HUB_DISABLE_XET=1
log(){ echo -e "\n[STUDIO] $*"; }
dl(){ # dl URL FOLDER [NAMA]
  local n=${3:-$(basename "$1")}; mkdir -p "$2"
  [ -s "$2/$n" ] && { echo "  ada: $n"; return; }
  echo "  unduh: $n"; aria2c -q -x16 -s16 -k1M -d "$2" -o "$n" "$1" || echo "GAGAL $n" >> /root/GAGAL_studio.txt
}
T0=$(date +%s)
log "1/5 Paket Python"
pip install -q gradio insightface onnxruntime-gpu "transformers>=4.49" accelerate qwen-vl-utils >/dev/null 2>&1 || true
log "2/5 Restart ComfyUI tanpa sage attention"
pkill -f 'ComfyUI/main.py'; sleep 4
(cd / && nohup python3 $C/main.py --listen --enable-cors-header '*' --disable-pinned-memory --cache-none > /root/comfy.log 2>&1 &)
log "3/5 Model video Wan 2.2 I2V 14B (fp8) + Lightning"
R=$HF/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files
dl $R/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors $M/diffusion_models &
dl $R/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors $M/diffusion_models &
dl $HF/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors $M/text_encoders &
dl $HF/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors $M/vae &
K=$HF/Kijai/WanVideo_comfy/resolve/main/LoRAs/Wan22_Lightx2v
dl $K/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_64_fp16.safetensors $M/loras &
dl $K/Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_64_fp16.safetensors $M/loras &
log "4/5 Prompt enhancer (Qwen2.5-VL-3B, membaca gambar + menulis prompt)"
python3 - <<'PY' &
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct", local_dir="/root/models/qwen-vl-3b",
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
print("  VLM siap")
PY
wait
log "5/5 Folder studio"
mkdir -p /root/studio/karakter /root/studio/hasil/gambar /root/studio/hasil/video
for i in $(seq 60); do curl -s -o /dev/null 127.0.0.1:8188/system_stats && break; sleep 3; done
echo "SELESAI dalam $(( ($(date +%s)-T0)/60 )) menit. Gagal: $(cat /root/GAGAL_studio.txt 2>/dev/null || echo tidak ada)"
