# Log Character Bible v2 — Prompt, Perubahan & Hasil Ukur

Semua prompt untuk generator ditulis dalam bahasa Inggris. Catatan dalam bahasa Indonesia.
Skor identitas = kemiripan wajah ArcFace (insightface buffalo_l, 0–1). Pembanding utama: `jangkar_depan_turtleneck_s2001.png` (foto depan) dan `acuan_wajah_final.png`.

## Lingkungan
- Kaggle, 2× Tesla T4 16 GB, RAM 30 GB, ComfyUI 0.46.0
- Model: `flux1-dev-kontext_fp8_scaled`, CLIP `clip_l` + `t5xxl_fp8_e4m3fn`, VAE `flux-vae-bf16`
- Sampler: euler / simple, 20 steps, CFG 1, FluxGuidance 2.5, denoise 1

## Perubahan optimasi (urut waktu)

| # | Perubahan | Alasan | Hasil |
|---|---|---|---|
| O1 | Acuan wajah = `acuan_wajah_final.png` resolusi penuh (FluxKontextImageScale ~1 MP), bukan acuan gabungan 0,6 MP | Wajah di acuan gabungan hanya ~80 px, identitas melenceng | Jangkar depan skor 0.868 |
| O2 | Hapus "fine lines" dari prompt kulit | Dibaca sebagai kerutan → wajah tampak tua | Kulit natural, tidak menua |
| O3 | Text encoder di CPU (`DualCLIPLoader device=cpu`) | Percobaan menghindari macet | Membantu sebagian, bukan akar masalah |
| O4 | Dua acuan: jangkar + acuan wajah final (ReferenceLatent berantai) | Penguat identitas saat wajah menoleh | ¾ kiri menoleh 33° dengan skor tetap ~0.66; waktu naik ~4 → ~6,5 menit/gambar |
| O5 | Acuan wajah final dipotong sampai leher (`ImageCrop 1071×900`) | Kemeja putih acuan ikut terbawa ke baju | Turtleneck konsisten |
| O6 | Teknik mirror-sandwich untuk sisi kanan (balik input → putar ke kiri → balik hasil) | Kontext cenderung selalu memutar ke kiri; mirror hasil akhir memindah belahan rambut | Sisi kanan arah benar, belahan rambut tetap |
| O7 | **`--disable-dynamic-vram`** saat menjalankan ComfyUI | Akar masalah macet: fitur dynamic VRAM (comfy-aimdo) membuat proses diam (CPU 3%) saat memuat model | Tidak macet lagi |
| O8 | Tunnel cloudflared di background + link dicetak | Kernel bebas → Console bisa dipakai saat ComfyUI berjalan | Diagnosa & perbaikan tanpa restart sesi |
| O9 | Dataset Kaggle "Alat Ukur Wajah" (wheel insightface + ukur.py), dipasang SEBELUM ComfyUI menyala | Ukur langsung di Kaggle; pip saat ComfyUI berjalan berisiko | Notebook versi #6 |
| O10 | **Panaskan model**: baca T5, CLIP, VAE berurutan (`cat ... > /dev/null`) sebelum ComfyUI | Akar masalah macet yang sebenarnya: di sesi baru Kaggle mengunduh isi dataset secara malas (lazy); ComfyUI membaca acak per potongan → sangat lambat/diam. Terbukti: saat file dibaca berurutan dari Console, ComfyUI langsung lanjut | Notebook versi #7 |
| O11 | Dataset Wan 2.1 (23,5 GB) dilepas dari notebook Character Bible | Tidak dipakai; memperlambat mulai sesi | Mulai sesi lebih cepat |
| O12 | Sel alat ukur pakai path pasti (bukan `$(find ...)`) | `$(...)` tidak terproses di sel Jupyter | Notebook versi #7 |
| O13 | Workflow dimuat ke kanvas ComfyUI + disimpan format kanvas (`workflows_kanvas/`), workflow tertanam di PNG hasil | User perlu melihat workflow | Menu Workflows ComfyUI berisi CB-v2-01..05 |

## Prompt yang dipakai

### Akhiran wajib (KEEP) untuk semua sudut
```
Keep the exact same woman with an identical face: same facial features and proportions, same eyes, eyelids, eyebrows, nose, lips, jawline and face shape, same youthful age, same skin tone, same hairstyle and hair color, same small stud earrings, same dark navy knit turtleneck sweater, neutral relaxed expression. Close-up head and shoulders portrait, same plain light grey background, same soft even studio lighting. Natural realistic skin with subtle visible pores, matte finish, no glow, no shine, no added wrinkles.
```

### Jangkar depan (seed 2001) — edit langsung acuan_wajah_final
```
Change only the clothing: replace the white collared shirt with a dark navy fitted knit turtleneck sweater with a high rolled neck. Keep everything else exactly the same: identical face, identical facial features and proportions, same eyes, eyelids, eyebrows, nose, lips, jawline and face shape, same youthful age, same skin tone, same hairstyle and hair color, same small stud earrings, same neutral expression, same head position, same framing, same plain light grey background. Natural realistic skin with subtle visible pores, matte finish, no glow, no shine, no added wrinkles.
```

### Tiga-perempat kiri (seed 3001, 2 acuan)
```
Rotate the camera so her head and shoulders are seen in a three-quarter view, her face turned about 45 degrees toward the left side of the image. + KEEP
```

### Profil (seed 3003 kiri langsung / 3004 kanan sandwich)
```
Rotate the camera to a full side profile: her head and shoulders turned 90 degrees so she faces the left side of the image, only one side of her face visible. + KEEP
```

### Tiga-perempat kanan (seed 3012, sandwich) — versi putaran tegas
```
Rotate the camera clearly to a three-quarter view: her head and shoulders turned a full 45 degrees toward the left side of the image, the far cheek partly hidden and the nose pointing toward the left edge, eyes looking in the same direction as the face. + KEEP
```

## Hasil ukur & keputusan

| Gambar | vs jangkar depan | vs acuan final | Sudut (yaw) | Status |
|---|---|---|---|---|
| Jangkar depan s2001 | – | 0.868 | 0° | KUNCI |
| ¾ kiri (Uji C, s3001) | 0.717 | 0.660 | −33° | KUNCI |
| ¾ kanan (sandwich, s3012) | 0.645 | 0.628 | +34° | KUNCI |
| Profil kanan (sandwich, s3004) | 0.571 | 0.540 | +49° | KUNCI |
| Profil kiri (C2, s3003) | 0.477 | 0.389 | −61° | **DICABUT** — bentuk wajah/rahang bergeser (dikoreksi user); kesalahan: dulu diukur vs ¾ kiri, bukan vs depan |
| **Profil kiri (F, s3103)** — acuan 1 = ¾ kiri terkunci (langkah kecil) + acuan wajah final | **0.576** | – | −57° | **KUNCI** (pengganti). s3113 ditolak: menghadap kanan |
| Belakang kepala (G, s3211/s3201) | n/a | – | 180° | **DICABUT** (koreksi user): panjang rambut 743px vs jangkar 899px = 83%, ujung rata seperti bob |
| Belakang kepala v2 (G2, s3221) — prompt panjang + ujung berlapis | panjang 885px = **98.4%** | – | 180° | KANDIDAT — ujung sedikit meruncing tapi belum mengembang keluar seperti depan |
| Belakang kepala v2 (G2, s3231) | panjang 834px = 92.8% | – | 180° | ditolak: terlalu pendek (ujung mengembang sudah bagus) |

### Prompt profil kiri versi F
```
Rotate the camera further to a full side profile: her head and shoulders turned another 45 degrees toward the left side of the image, so she faces the left edge in a clean 90 degree profile, only one side of her face visible. + KEEP
```

### Ditolak (ringkas)
- Uji awal 1 acuan: ¾ kanan & profil kanan salah arah (Kontext memutar ke kiri)
- Profil kiri Uji C: kemeja putih terbawa dari acuan
- ¾ kanan s3002: hanya menoleh 19° (skor 0.693 tapi putaran kurang)
- ¾ kanan s3022: 0.538

### Prompt belakang kepala versi G (workflow CB-v2-06-BelakangKepala)
```
Rotate the camera to a view from directly behind her: we see the back of her head and shoulders, her hair falling from behind, the back of the turtleneck collar, her face is not visible at all. Keep the exact same woman: same hairstyle, same shoulder-length dark brown hair with the same length, color, volume and side part, same dark navy knit turtleneck sweater, same body proportions. Head and shoulders framing, same plain light grey background, same soft even studio lighting. Photorealistic, natural hair texture, no glow.
```
Ukur sudut belakang: ArcFace tidak bisa (tanpa wajah) → dipakai warna rambut (hue/saturasi piksel gelap) vs jangkar + cek visual panjang/belahan. Catatan: ujung rambut belakang lebih rata (bob) dibanding ujung berlapis di depan.

### Prompt belakang kepala versi G2 (workflow CB-v2-06b-BelakangKepala-Panjang)
```
Rotate the camera to a view from directly behind her: we see the back of her head and shoulders, her face is not visible at all. Her hair is exactly as long as in the reference image: it falls well past her shoulders down onto her upper back, the hair ends reaching the middle of the shoulder blades, far below the top of the shoulders. The hair ends are softly layered and feathered with uneven tapered tips that flick slightly outward, exactly like the reference, not a blunt straight-cut bob. Keep the exact same woman: same hairstyle, same dark brown hair color, same volume and side part, same dark navy knit turtleneck sweater, same body proportions. Head and shoulders framing, same plain light grey background, same soft even studio lighting. Photorealistic, natural hair texture, no glow.
```
Alat ukur baru `tools/ukur_rambut.py`: panjang rambut = baris piksel rambut (coklat, R>B+12) teratas s/d terbawah. Jangkar 899px; semua sudut terkunci 898–901px. Target ≥ 99%.

O14: Kaggle mematikan sesi saat idle ("Are you still there?") di tengah sampling → dipasang skrip keepalive di tab Kaggle yang otomatis klik "Continue editing".

### Percobaan memperbaiki ujung rambut s3221 (belum berhasil)
| Versi | Teknik | Hasil |
|---|---|---|
| G3 (s3241/3251, CB-v2-06c) | Kontext edit seluruh gambar, acuan = s3221 | Ujung hampir tak berubah; framing membesar → panjang turun ke 857px (95%). Ditolak |
| G4 (s3261/3271, CB-v2-06d) | Inpaint mask area ujung, denoise 0.75, tempel balik | Perubahan rata-rata 0.6/255 di area ujung → praktis identik. Ditolak |
| G5 (s3281/3291, CB-v2-06e) | Mask diperluas ke bawah, denoise 0.95, prompt "outward flip" | Perubahan 0.9/255 → identik. Ditolak |

Diagnosis: ReferenceLatent memakai gambar yang sama dengan yang di-inpaint, sehingga Kontext menyalin ulang ujung lama apa pun promptnya. Perbaikan berikutnya: acuan diganti (mis. jangkar depan yang ujungnya mengembang) atau inpaint tanpa ReferenceLatent.

O15: Simulasi aktivitas berkala di tab Kaggle (tombol "Continue editing" ternyata muncul setelah sesi berhenti, jadi auto-klik saja tidak mencegah).

### Evaluasi tekstur rambut (koreksi user, 27 Nov)
Rambut harus seperti acuan final: tipis-ringan, sedikit messy, ada flyaway, ujung runcing lentik ke luar (lihat profil kiri), tidak tebal/smooth/kilap iklan. Alat baru `tools/ukur_tekstur.py`.

| Gambar | detail helai | variasi terang | saturasi | R/G | panjang (ujung di bawah bahu) |
|---|---|---|---|---|---|
| Acuan final | 6.87 | 38.0 | 0.44 | 1.61 | – |
| Profil kiri | 7.47 | 28.8 | 0.62 | 2.03 | 0.053 |
| G2 s3221 | 4.78 | 11.7 | 0.74 | 2.32 | 0.028 |
| H s3301/3311/3321 (CB-v2-06f: acuan 2 = acuan final asli + prompt tekstur eksplisit) | 4.9–5.2 | 11–13 | 0.73–0.75 | 2.36–2.47 | 0.015–0.023 |

Kesimpulan H: prompt tekstur & acuan final hampir tidak berpengaruh — Kontext untuk tampak belakang selalu jatuh ke gaya "rambut iklan" (tebal, licin, kemerahan). Drift juga terlihat bertahap di rantai acuan→jangkar→profil.

O16: Sel penjaga (heartbeat loop) ditambahkan di akhir notebook: sesi Kaggle mati tiap kali ComfyUI selesai & kernel idle.

### Arah baru rambut (keputusan user, 27 Nov 15:38)
I1 (inpaint panjang, CB-v2-07a) dinilai buruk oleh user. **Acuan rambut baru untuk belakang, kiri, kanan = `turnaround_belakang.png`** (sebahu, berlapis, ujung melengkung keluar, coklat netral). Tampak depan tetap.
Ukur acuan baru: detail 6.99, sebaran 19.2, satur 0.32, R/G 1.32 (lebih netral dari acuan final).

| Versi | Teknik | Hasil |
|---|---|---|
| J s3501 (CB-v3-01) | crop kepala-bahu acuan → perbesar 880x1184 → Kontext denoise 1.0, prompt "add fine strands" | Warna & bentuk pas, tapi helai kusut seperti basah (detail 10.9) & framing terpotong. Ditolak |
| J2 s3502 | sama, denoise 0.45, prompt "keep identical" | Bentuk, panjang, ujung, framing & warna (satur 0.29, R/G 1.29) sesuai acuan; sedikit lebih halus. KANDIDAT |

### Revisi rambut sudut samping (v3)
- J2 belakang **DIKUNCI** (disetujui user). Folder PC: `Downloads/ComfyUI/CHARACTER_BIBLE_FIX/` (0_ACUAN, 1_FIX, 3_PERLU_REVISI_rambut, STATUS.txt).
- ¾ kanan: user menilai wajah tidak mirip → buat ulang wajah + rambut.
- ¾ kiri K s3601 (Kontext edit, acuan1 = ¾ kiri, acuan2 = J2): wajah ikut berubah (0.717→0.669). Ditolak.
- ¾ kiri K3 s3611 (CB-v3-02): **inpaint hanya area rambut** (mask dibuat di browser dari piksel rambut, wajah = poligon 106 landmark dilindungi), acuan rambut J2 via ReferenceLatent, tempel balik → piksel wajah 100% asli. Rambut sebahu berlapis, ujung keluar; sedikit lebih bergelombang & hangat dari J2; anting tertutup rambut. Menunggu penilaian user.

### Evaluasi user 27 Nov 16:22 — K dan K3 sama-sama GAGAL
Koreksi user: prompt terlalu panjang & mendeskripsikan rambut ("ujung curly", dst.) padahal tujuannya hanya **memindahkan rambut dari gambar acuan ke gambar yang diubah**.
Aturan prompt ganti rambut berikutnya:
- Prompt pendek, tanpa deskripsi gaya/warna rambut (rambut ditentukan oleh gambar acuan, bukan teks).
- Isi prompt: ganti rambut dengan rambut pada gambar acuan; pertahankan SEMUA hal lain pada gambar yang diubah (wajah, pose, sudut, telinga & anting, baju, latar, cahaya).
- Contoh: `Replace only her hair with the exact hair from the reference image. Keep everything else in the image unchanged.`
Pekerjaan dihentikan; lanjut malam ini. Notebook Kaggle: sel penjaga (heartbeat) ada di draft, belum Quick Save versi baru. Catatan teknis: Cancel Run mematikan ComfyUI & tunnel (satu grup proses) → jalankan keduanya dengan `start_new_session=True` (perlu dimasukkan ke sel 2).

## Aturan ukur (mulai sekarang)
- Selalu dibandingkan dengan **foto depan (jangkar)**, bukan hanya sudut tetangga.
- Panjang rambut (ukur_rambut.py) harus ≥ 99% jangkar (≈ 890px), ujung berlapis & mengembang keluar.
- Ambang awal per sudut (vs jangkar): 15–30° ≥ 0.70, 45° ≥ 0.60, 60–90° ≥ 0.50, plus cek rasio rahang.

## Rencana berikutnya
1. Menoleh ke belakang lewat bahu kanan, lalu bahu kiri (satu per satu, tunggu instruksi user).
2. Ekspresi: senyum, sedih ingin menangis, marah tegas, terkejut.
3. Kumpulkan 15–25 gambar terkunci → latih LoRA karakter.

## 2026-12-04 — Pindah ke RunPod (persiapan)
- Kaggle T4: LoRA v3 SDXL (15 foto satu versi wajah) skor 0,32–0,57; FaceID Plus v2 menaikkan ke 0,50–0,69; OpenPose/InstantID gagal karena VRAM T4.
- Gemini (generate/edit) 0,60–0,62 → kalah dari Copilot (0,70–0,80).
- **Kunci wajah lokal** (inswapper + GFPGAN 0,35 + kembalikan tekstur asli, profil dilewati): 0,60→0,87–0,90. Dipakai di laptop user (Python 3.12 via uv).
- Lembar karakter Lucy (tanpa hijab) dirakit per sudut, bukan generate sekali jadi.
- Keputusan: RunPod Community Cloud RTX 4090, budget ±Rp50rb/minggu, tanpa network volume, setup ulang tiap sesi (`runpod/setup_lucy.sh`).
- Sesi pertama malam ini: uji FLUX/SDXL + pengunci wajah dan 1 video Wan 2.2; workflow yang lolos disimpan di `runpod/workflows/`.

## 2026-12-04 (malam) — Uji pod pertama RunPod
- Pod: Secure Cloud, 1× A40 48 GB, container disk 150 GB, $0,61/jam, template ComfyUI (runpod-slim).
- Cek semua link model dari dalam pod: 19 file OK (FLUX fp8, RealVisXL, PuLID, FaceID, InstantID, inswapper, GFPGAN, antelopev2, Wan 2.2 I2V + umt5 + VAE).
- Gagal (404): LoRA Wan2.2-Lightning lama → diganti ke `LoRAs/Wan22_Lightx2v/..._4step_lora_260412_rank_64_fp16`.
- Temuan: ComfyUI template tidak menyala jika `COMFYUI_PASSWORD` kosong/< 12 karakter. Skrip kini mendeteksi `/workspace/runpod-slim/ComfyUI` dan menyalin dari `/opt/comfyui-baked` bila belum ada.
- Pod dihapus setelah uji (tanpa network volume).
- Uji ulang (pod ke-2, password ComfyUI ≥ 12 karakter): ComfyUI menyala; `bash setup_lucy.sh semua` SELESAI 13 menit, semua file terunduh (models 66 GB, 13 custom node). Pod dihapus setelah uji.

## 2026-12-04 (21.00) — Uji produksi pertama di RunPod (RTX A6000, A40 habis)
- Gambar A — SDXL RealVisXL + LoRA Lucy v3 + ReActor (inswapper + GFPGAN 0.35): ±40 dtk/gambar, skor ArcFace 0,78–0,79.
- Gambar B — FLUX dev fp8 + PuLID 0.9.1 (weight 0.95): ±60 dtk/gambar.
- Video C — Wan 2.2 I2V 14B fp8 + LoRA Lightx2v 4 langkah, 480×832, 81 frame (5 dtk): 112 dtk.
- Workflow: `runpod/workflows/uji_lucy.py` (kirim workflow API ke ComfyUI, otomatis isi default node). Skor: `tools/skor_wajah.py`.
- Perbaikan skrip setup: paket node dipasang ke Python ComfyUI (/usr/bin/python3.12, bukan venv terminal), + facenet-pytorch --no-deps, pykalman, EVA-CLIP diunduh langsung (unduhan xet macet), tambalan PuLID untuk ComfyUI 0.45, restart ComfyUI otomatis di akhir.
- Upload LoRA privat ke pod: lewat Jupyter (dipotong 3,6 MB), cek sha256 cocok. LoRA/foto TIDAK masuk GitHub.

## 2026-12-04 (21.45) — Rancangan pipeline "upload + prompt" (disetujui user)
- FOTO: Lucy Describe (Qwen2.5-VL, image-to-text, deskripsi DIKUNCI per orang/produk/tempat) → Lucy Prompt Builder
  (permintaan singkat Indonesia → prompt Inggris; hanya bagian yang diminta yang berubah) → Qwen-Image-Edit (multi gambar:
  Lucy + produk + tempat) → 4 variasi → Lucy Face Select (skor ArcFace, batas 0,80) → simpan.
- VIDEO: gambar awal (hasil FOTO) + deskripsi produk terkunci → prompt gerak → Wan 2.2 3 tahap → RIFE 32 fps.
- Kode: `comfyui_lucy/` (node), `runpod/workflows/lucy_pipeline.py`, `runpod/unduh_edit.py`. BELUM DIUJI di pod.

## 2026-12-04 (22.30) — ROMBAK: turnaround dari 1 anchor (template Hearmeman qwen v18, A40)
- Mesin: Qwen-Image-Edit-2511 (int8) + LoRA MultiAngle + Lightning 8 langkah, memakai workflow MultiAngle Hearmeman
  yang dikonversi ke format API (`lucy_api_Qwen_MultiAngle_image_edit.json` di pod).
- MASALAH: semua hasil hitam karena ComfyUI dijalankan dengan `--use-sage-attention` (Qwen + sage di A40).
  SOLUSI: restart ComfyUI tanpa flag itu: `python3 /ComfyUI/main.py --listen --enable-cors-header '*'`.
- Uji sudut kiri 45°: identik dengan anchor (skor ArcFace 0,80).
- Skrip: `runpod/workflows/lucy_turnaround.py` (sudut, ekspresi, full body + acuan badan, sudut full body, pose; 2 seed/shot,
  pilih skor tertinggi) dan `lucy_sheet.py` (susun character sheet).
- HASIL (25 gambar, 2 seed/shot): sudut wajah 0,52–0,90 (profil wajar lebih rendah), ekspresi 0,58–0,95, full body depan 0,80,
  sudut full body & pose 0,34–0,62 (wajah kecil → skor ArcFace kurang akurat; visual tetap konsisten).
- "Rotate 90 degrees" kadang memutar FRAME (gambar miring). Ganti prompt: "Turn the camera to a side view from her right/left side.
  Keep the image upright" → tegak.
- Waktu ±45 dtk/gambar di A40. Sesi ±1,5 jam, biaya ±$0,70. Hasil di laptop: Downloads\LUCY_turnaround_1anchor.zip.

## PR untuk 2026-12-05 (dari user)
1. Perbaikan turnaround:
   - sudut kanan 90° harus berlawanan dengan kiri (sekarang sama; pakai cek arah hadap, atau flip/prompt eksplisit);
   - sudut atas: dada mengecil dan celana jadi hitam (pakai high angle ringan + kunci warna celana);
   - bokong lebih berisi dan naik;
   - ekspresi serius dengan dahi berkerut;
   - full body sudut samping: proporsi dada sama dengan tampak depan, sedikit berisi dan bulat;
   - tambah tahap penajam wajah untuk full body (disetujui).
2. Web sederhana (upload gambar + kotak prompt) dengan mesin tetap ComfyUI. Kalau tidak bisa: latih user memakai workflow ComfyUI dengan cepat.
3. Setelah itu: uji produk + video berbicara/bersuara.

## 2026-12-05 — Perbaikan turnaround + Lucy Studio (web)
- Pod lucy-studio (A40, template Hearmeman) + port 7860 untuk web. ComfyUI dijalankan ulang TANPA sage attention.
- `lucy_turnaround.py`:
  - cek arah hadap wajah (5 titik insightface) supaya kiri dan kanan tidak tertukar;
  - prompt sudut samping "face points toward the LEFT/RIGHT edge";
  - sudut atas dibuat ringan dan warna baju dikunci;
  - ekspresi serius dengan dahi berkerut;
  - blok BODY di full body;
  - sudut full body memakai acuan badan 5 sudut sebagai gambar 2;
  - penajam wajah (`--tahap T`);
  - argumen `--hanya` untuk mengulang shot tertentu.
- Hasil: kiri90 menghadap kiri 0,46; kanan90 menghadap kanan 0,52; atas 0,93; serius (dahi berkerut) 0,82; full body depan 0,82.
- `lucy_web.py` (Gradio, port 7860):
  - tab Foto: upload 3 gambar + prompt + mode (edit bebas / sudut kamera / ekspresi), jumlah variasi, ukuran, kunci wajah; hasil diurutkan berdasarkan skor;
  - tab Turnaround: sekali klik, langsung menjadi character sheet.
  - Uji Lucy di kafe Bandung: berhasil.

## 2026-12-05 (13.30) — Koreksi user + aturan perbaikan
- Sudut atas v2 ditolak (jadi foto depan). v3: perintah kamera atas asli + "tilts her head up and looks up into the camera"
  + celana krem dan sepatu kets putih dikunci + bingkai seperti v1 + saring otomatis pitch (|pitch| >= 12°, perlu dicek arah tandanya di pod).
- ATURAN dari user: percobaan 1 gagal lalu percobaan 2 berhasil → selesai; percobaan 2 lebih buruk dari percobaan 1 → kembali ke cara percobaan 1;
  dua kali tidak sesuai → cari pendekatan lain.
