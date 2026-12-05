# Lucy Studio: web sederhana (upload gambar + kotak prompt), mesin tetap ComfyUI (Qwen-Image-Edit-2511).
# Jalankan di pod:  python3 lucy_web.py   lalu buka port 7860 dari halaman pod RunPod.
import os, sys, glob, random, shutil, subprocess, time
sys.argv = [sys.argv[0]]
import gradio as gr
import lucy_turnaround as T

UKURAN = {"4:5 (feed IG/FB)": (896, 1120), "9:16 (Story/TikTok)": (768, 1360), "1:1": (1024, 1024),
          "Full body 9:16": (896, 1600), "Ikuti gambar 1": None}
SUDUT = {nm.split("_", 1)[1]: pr for nm, pr in T.SUDUT}
EKSPRESI = {nm.split("_", 1)[1]: pr for nm, pr in T.EKSPRESI}


def simpan_input(path, nama):
    if not path:
        return None
    n = f"lucyweb_{nama}_{int(time.time())}{os.path.splitext(path)[1] or '.png'}"
    shutil.copy(path, f"{T.COMFY}/input/{n}")
    return n


def buat(img1, img2, img3, prompt, mode, pilihan_sudut, pilihan_ekspresi, ukuran, jumlah, kunci_wajah):
    if not img1:
        raise gr.Error("Upload minimal Gambar 1 (foto Lucy / anchor).")
    imgs = [x for x in [simpan_input(img1, "1"), simpan_input(img2, "2"), simpan_input(img3, "3")] if x]
    angle = False
    if mode == "Sudut kamera":
        teks = SUDUT[pilihan_sudut] + (" " + prompt if prompt else ""); angle = True; imgs = imgs[:1]
    elif mode == "Ekspresi":
        teks = EKSPRESI[pilihan_ekspresi] + " " + T.KEEP + " Same clothing, same background, same framing. " + (prompt or "")
    else:
        if not prompt:
            raise gr.Error("Tulis prompt dulu.")
        teks = prompt + (" " + T.KEEP if kunci_wajah else "")
    if UKURAN[ukuran] is None or angle:
        from PIL import Image
        w0, h0 = Image.open(img1).size; s = (1_400_000 / (w0 * h0)) ** 0.5
        w, h = int(w0 * s) // 16 * 16, int(h0 * s) // 16 * 16
    else:
        w, h = UKURAN[ukuran]
    ref = T.emb(img1)
    hasil = []
    for k in range(int(jumlah)):
        p = T.edit(imgs, teks, w, h, random.randint(1, 2**31), "web/hasil", angle)
        if not p:
            continue
        if kunci_wajah and ref is not None and not angle and w * h > 1_200_000:
            p = T.wajah_tajam(p, imgs[0], ref) if "full" in ukuran.lower() else p
        e = T.emb(p); s_ = -1.0 if (e is None or ref is None) else float(e @ ref)
        hasil.append((p, s_))
    hasil.sort(key=lambda x: -x[1])
    lap = "\n".join(f"#{i+1}: kemiripan wajah {s_:.2f}" + ("  ✅" if s_ >= 0.75 else "") for i, (_, s_) in enumerate(hasil))
    return [(p, f"skor {s_:.2f}") for p, s_ in hasil], f"PROMPT YANG DIKIRIM:\n{teks}\n\n{lap}"


def turnaround(anchor, badan, n):
    if not anchor or not badan:
        raise gr.Error("Upload foto anchor wajah dan acuan badan.")
    a = f"/root/lucy/web_anchor{os.path.splitext(anchor)[1]}"; b = f"/root/lucy/web_badan{os.path.splitext(badan)[1]}"
    os.makedirs("/root/lucy", exist_ok=True); shutil.copy(anchor, a); shutil.copy(badan, b)
    proc = subprocess.Popen([sys.executable, "-u", os.path.join(os.path.dirname(__file__), "lucy_turnaround.py"), a, b,
                             "--n", str(int(n))], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log = ""
    for line in proc.stdout:
        if any(k in line for k in ("skor", "OK", "GAGAL", "tajam", "!")):
            log += line; yield None, log
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "lucy_sheet.py"), T.OUT])
    yield f"{T.OUT}/LUCY_character_sheet.jpg", log + "\nSELESAI. File ada di " + T.OUT


with gr.Blocks(title="Lucy Studio") as app:
    gr.Markdown("## Lucy Studio\nUpload gambar, tulis prompt, klik **Buat**. Mesin: ComfyUI + Qwen-Image-Edit-2511.")
    with gr.Tab("Foto"):
        with gr.Row():
            img1 = gr.Image(type="filepath", label="Gambar 1 - Lucy (wajib)")
            img2 = gr.Image(type="filepath", label="Gambar 2 - produk / baju / acuan badan (opsional)")
            img3 = gr.Image(type="filepath", label="Gambar 3 - tempat / latar (opsional)")
        prompt = gr.Textbox(lines=3, label="Prompt (bahasa Inggris paling akurat)",
                            placeholder="Make this woman sit on her bed in a cozy kos room, holding the product from image 2 near her face, smiling")
        with gr.Row():
            mode = gr.Radio(["Edit bebas", "Sudut kamera", "Ekspresi"], value="Edit bebas", label="Mode")
            sudut = gr.Dropdown(list(SUDUT), value=list(SUDUT)[0], label="Sudut kamera")
            eks = gr.Dropdown(list(EKSPRESI), value=list(EKSPRESI)[0], label="Ekspresi")
        with gr.Row():
            ukuran = gr.Dropdown(list(UKURAN), value="4:5 (feed IG/FB)", label="Ukuran")
            jumlah = gr.Slider(1, 4, value=2, step=1, label="Jumlah variasi")
            kunci = gr.Checkbox(value=True, label="Kunci wajah & rambut")
        tombol = gr.Button("Buat", variant="primary")
        galeri = gr.Gallery(label="Hasil (urut dari paling mirip)", columns=4, height=600, object_fit="contain", preview=False)
        info = gr.Textbox(label="Info", lines=6)
        tombol.click(buat, [img1, img2, img3, prompt, mode, sudut, eks, ukuran, jumlah, kunci], [galeri, info])
    with gr.Tab("Turnaround / Character sheet"):
        with gr.Row():
            ta = gr.Image(type="filepath", label="Anchor wajah")
            tb = gr.Image(type="filepath", label="Acuan badan (lembar 5 sudut)")
        tn = gr.Slider(1, 3, value=2, step=1, label="Percobaan per shot")
        tt = gr.Button("Buat turnaround lengkap (±35 menit)", variant="primary")
        tsheet = gr.Image(label="Character sheet"); tlog = gr.Textbox(label="Progres", lines=14)
        tt.click(turnaround, [ta, tb, tn], [tsheet, tlog])

app.queue().launch(server_name="0.0.0.0", server_port=7860, allowed_paths=["/ComfyUI/output", "/root/lucy"])
