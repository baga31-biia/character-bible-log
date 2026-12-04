# Produksi Lucy di RunPod

**Penyedia:** RunPod Community Cloud, RTX 4090 (±$0,34/jam), tanpa network volume.
**Pola kerja:** nyalakan pod, jalankan `setup_lucy.sh`, kerjakan, unduh hasil ke laptop, lalu **Terminate** (bukan Stop), supaya tidak ada biaya diam.

## Pengaturan pod
- Template: ComfyUI (resmi RunPod) atau PyTorch. Skrip memasang ComfyUI sendiri bila belum ada.
- Container disk: 100 GB (mode `semua`) atau 50 GB (mode `gambar`).
- Volume/Network volume: tidak dipakai.

## Setup setiap sesi
```bash
wget -qO setup_lucy.sh https://raw.githubusercontent.com/baga31-biia/character-bible-log/main/runpod/setup_lucy.sh
bash setup_lucy.sh gambar   # atau: video / semua
```

| Mode | Isi | Perkiraan |
|---|---|---|
| gambar | FLUX dev fp8, RealVisXL V5, PuLID-FLUX, IP-Adapter FaceID, InstantID, ReActor+GFPGAN, FaceDetailer | ±25 GB |
| video | Wan 2.2 I2V 14B fp8 (high/low) + Lightning 4 langkah, RIFE, LivePortrait | ±40 GB |
| semua | keduanya | ±65 GB |

## Privasi
Repo ini **publik**. LoRA Lucy, foto acuan, dan hasil konten **tidak pernah** disimpan di sini, dan diunggah manual dari laptop ke `/workspace/lucy/`.

## Workflow
Workflow ComfyUI yang lolos uji disimpan di `runpod/workflows/` (format kanvas + API), lengkap dengan catatan hasil di `LOG.md`.

## Alat
- `tools/kunci_wajah.py`: pengunci wajah mandiri (inswapper + GFPGAN + kembalikan tekstur, lewati profil). Model & foto acuan tidak disertakan.
