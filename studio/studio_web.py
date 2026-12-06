# Lucy Studio v2 - tampilan ala Google Flow: Karakter | Gambar | Video | UGC
# Jalankan di pod: python3 studio_web.py  -> buka port 7860
import os, sys, json, glob, subprocess, time, shutil, traceback
import gradio as gr
import studio_engine as E

TA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lucy_turnaround.py")
SHEET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lucy_sheet.py")
RASIO = {"4:5 feed": (896, 1120), "9:16 story/TikTok": (768, 1360), "1:1": (1024, 1024), "16:9": (1360, 768), "Full body 9:16": (896, 1600)}

CSS = """
.gradio-container {max-width: 1280px !important; margin: auto; background: #0e0f12;}
#judul h1 {font-size: 26px; margin: 4px 0 0 0;} #judul p {color: #9aa0aa; margin: 2px 0 10px 0;}
.kartu {border-radius: 14px !important; border: 1px solid #23262d !important; background: #15171c !important;}
button.primary {background: linear-gradient(90deg,#7b5cff,#4f8bff) !important; border: none !important;}
.tab-nav button {font-size: 16px !important; padding: 10px 18px !important;}
"""

def nama_karakter():
    return [p["nama"] for p in E.daftar_karakter()]

def galeri_karakter():
    return [(f"{p['dir']}/anchor.png", p["nama"]) for p in E.daftar_karakter()]

def err(e):
    traceback.print_exc()
    raise gr.Error(str(e)[:400])

# ------------------------------------------------------------------ KARAKTER
def k_simpan(nama, anchor, badan, catatan):
    try:
        if not nama or not anchor:
            raise RuntimeError("Isi nama dan foto anchor")
        p = E.simpan_karakter(nama.strip(), anchor, badan, catatan or "")
        E.lepas_vlm()
        return galeri_karakter(), gr.update(choices=nama_karakter(), value=p["nama"]), gr.update(choices=nama_karakter(), value=p["nama"]), \
            f"✅ Karakter '{p['nama']}' tersimpan.\n\nIDENTITAS TERKUNCI:\n{p['identitas']}"
    except Exception as e:
        err(e)

def k_turnaround(nama, percobaan):
    try:
        p = E.ambil_karakter(nama)
        d = p["dir"]; out = f"{d}/sheet"; os.makedirs(out, exist_ok=True)
        badan = f"{d}/badan.png" if os.path.exists(f"{d}/badan.png") else f"{d}/anchor.png"
        env = dict(os.environ, LUCY_OUT=out)
        if p.get("catatan"):
            env["CHAR_OUTFIT"] = p["catatan"]
        proc = subprocess.Popen([sys.executable, "-u", TA, f"{d}/anchor.png", badan, "--n", str(int(percobaan))],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=os.path.dirname(TA))
        log = ""
        for line in proc.stdout:
            if any(k in line for k in ("[OK]", "GAGAL", "tajam", "!", "Error")):
                log += line; yield None, log
        subprocess.run([sys.executable, SHEET, out])
        yield f"{out}/LUCY_character_sheet.jpg", log + "\n✅ SELESAI"
    except Exception as e:
        err(e)

def k_lihat(nama):
    try:
        p = E.ambil_karakter(nama)
        s = f"{p['dir']}/sheet/LUCY_character_sheet.jpg"
        return (s if os.path.exists(s) else f"{p['dir']}/anchor.png"), p["identitas"]
    except Exception as e:
        err(e)

# ------------------------------------------------------------------ GAMBAR
def g_buat(nama, produk, tempat, permintaan, rasio, jumlah, perjelas, sudut):
    try:
        p = E.ambil_karakter(nama)
        anchor = f"{p['dir']}/anchor.png"
        ref = E.emb(anchor)
        imgs = [E.ke_input(anchor)]
        if sudut != "(tidak)":
            prompt = E.SUDUT[sudut] + (" " + permintaan if permintaan else "")
            w, h = E.ukuran_dari(anchor, 1.4); angle = True
            info = f"MODE SUDUT KAMERA: {sudut}"
        else:
            if not permintaan:
                raise RuntimeError("Tulis permintaan dulu")
            dp = E.deskripsi(produk, "produk") if produk else ""
            dt = E.deskripsi(tempat, "tempat") if tempat else ""
            if produk: imgs.append(E.ke_input(produk))
            if tempat:
                if not produk: imgs.append(E.ke_input(anchor))   # jaga urutan: gambar 3 = tempat
                imgs.append(E.ke_input(tempat))
            prompt = E.prompt_gambar(p["identitas"], permintaan, dp, dt, bool(produk), bool(tempat)) if perjelas else permintaan
            E.lepas_vlm()
            w, h = RASIO[rasio]; angle = False
            info = (f"PRODUK TERKUNCI:\n{dp}\n\n" if dp else "") + (f"TEMPAT TERKUNCI:\n{dt}\n\n" if dt else "")
        hasil = []
        for _ in range(int(jumlah)):
            f = E.edit(imgs, prompt, w, h, prefix="gambar", angle=angle)
            dst = f"{E.HASIL}/gambar/{p['nama'].replace(' ', '_')}_{time.strftime('%m%d_%H%M%S')}.png"
            shutil.copy(f, dst); hasil.append((dst, E.skor(dst, ref)))
        hasil.sort(key=lambda x: -x[1])
        lap = "  ".join(f"#{i+1}: {s:.2f}" for i, (_, s) in enumerate(hasil))
        return [(f, f"kemiripan {s:.2f}") for f, s in hasil], [f for f, _ in hasil], \
            f"SKOR WAJAH: {lap}\n\nPROMPT DIKIRIM:\n{prompt}\n\n{info}"
    except Exception as e:
        err(e)

def g_pilih(daftar, evt: gr.SelectData):
    return daftar[evt.index] if daftar else None

# ------------------------------------------------------------------ VIDEO
def v_buat(mode, awal, akhir, permintaan, produk, detik, halus, perjelas):
    try:
        if mode == "Frame awal" and not awal: raise RuntimeError("Upload frame awal")
        if mode == "Frame akhir" and not akhir: raise RuntimeError("Upload frame akhir")
        if mode == "Awal + akhir" and not (awal and akhir): raise RuntimeError("Upload frame awal dan akhir")
        a = awal if mode in ("Frame awal", "Awal + akhir") else None
        b = akhir if mode in ("Frame akhir", "Awal + akhir") else None
        prompt = permintaan
        if perjelas:
            da = E.deskripsi(a, "orang") if a else ""
            db = E.deskripsi(b, "orang") if b else ""
            dp = E.deskripsi(produk, "produk") if produk else ""
            prompt = E.prompt_video(permintaan, da, db, mundur=(mode == "Frame akhir"), desk_produk=dp)
            E.lepas_vlm()
        out, terakhir = E.buat_video(prompt, a, b, int(detik), halus)
        return out, terakhir, f"PROMPT GERAK:\n{prompt}"
    except Exception as e:
        err(e)

def v_storyboard(produk, detik, halus, perjelas, *adegan):
    try:
        n = len(adegan) // 3
        scenes = [(adegan[i*3], adegan[i*3+1], adegan[i*3+2]) for i in range(n)]
        scenes = [s for s in scenes if s[1] or s[0]]
        if not scenes: raise RuntimeError("Isi minimal adegan 1 (gambar + prompt)")
        dp = E.deskripsi(produk, "produk") if (produk and perjelas) else ""
        klip, sebelumnya, log = [], None, ""
        for i, (img, teks, akhir) in enumerate(scenes, 1):
            awal = img or sebelumnya
            if not awal: raise RuntimeError(f"Adegan {i}: butuh gambar (adegan 1 wajib punya gambar)")
            prompt = E.prompt_video(teks or "natural small movement", E.deskripsi(awal, "orang"),
                                    E.deskripsi(akhir, "orang") if akhir else "", desk_produk=dp) if perjelas else (teks or "")
            E.lepas_vlm()
            out, sebelumnya = E.buat_video(prompt, awal, akhir, int(detik), halus)
            klip.append(out); log += f"Adegan {i} ✅  {prompt[:160]}...\n"
            yield None, klip, log
        final = E.gabung_video(klip, f"{E.HASIL}/video/storyboard_{time.strftime('%m%d_%H%M%S')}.mp4")
        yield final, klip, log + "\n✅ Storyboard digabung jadi satu video"
    except Exception as e:
        err(e)

# ------------------------------------------------------------------ PAKET
def p_simpan():
    return E.buat_paket()

def p_muat(f):
    try:
        n = E.muat_paket(f)
        return f"✅ Paket dimuat: {n} karakter", galeri_karakter(), gr.update(choices=nama_karakter()), gr.update(choices=nama_karakter())
    except Exception as e:
        err(e)

# ------------------------------------------------------------------ UI
with gr.Blocks(title="Lucy Studio") as app:
    with gr.Row(elem_id="judul"):
        gr.Markdown("# 🎬 Lucy Studio\nKarakter konsisten • Gambar • Video • UGC — mesin ComfyUI (Qwen-Image-Edit-2511 + Wan 2.2)")
    with gr.Accordion("📦 Paket: simpan ke laptop / muat dari laptop", open=False):
        with gr.Row():
            b_simpan = gr.Button("💾 Buat paket untuk disimpan ke laptop")
            f_paket = gr.File(label="Unduh paket (klik nama file)")
            f_muat = gr.File(label="Muat paket (.zip dari laptop)", file_types=[".zip"])
            t_paket = gr.Markdown()

    with gr.Tabs():
        # ---------------- KARAKTER
        with gr.Tab("👤 Karakter"):
            with gr.Row():
                with gr.Column(scale=3, elem_classes="kartu"):
                    gr.Markdown("### Perpustakaan karakter")
                    gal_k = gr.Gallery(value=galeri_karakter(), columns=4, height=330, object_fit="cover", show_label=False)
                    with gr.Row():
                        dd_k = gr.Dropdown(nama_karakter(), label="Pilih karakter")
                        b_lihat = gr.Button("Lihat")
                    img_sheet = gr.Image(label="Character sheet / anchor", height=420)
                    txt_ident = gr.Textbox(label="Identitas terkunci (dibaca AI dari anchor)", lines=5)
                    with gr.Row():
                        n_coba = gr.Slider(1, 3, 2, step=1, label="Percobaan per shot")
                        b_ta = gr.Button("🔄 Buat turnaround lengkap (±40 menit)", variant="primary")
                    log_ta = gr.Textbox(label="Progres turnaround", lines=8)
                with gr.Column(scale=2, elem_classes="kartu"):
                    gr.Markdown("### ➕ Karakter baru")
                    k_nama = gr.Textbox(label="Nama karakter", placeholder="mis. Lucy Andriana")
                    k_anchor = gr.Image(type="filepath", label="Foto anchor wajah (depan, jelas)", height=260)
                    k_badan = gr.Image(type="filepath", label="Acuan badan (opsional)", height=200)
                    k_cat = gr.Textbox(label="Pakaian default / catatan (bahasa Inggris)", placeholder="navy turtleneck, cream trousers, white sneakers")
                    b_ksimpan = gr.Button("Simpan karakter", variant="primary")
                    t_k = gr.Textbox(label="Status", lines=6)

        # ---------------- GAMBAR
        with gr.Tab("🖼️ Gambar"):
            with gr.Row():
                with gr.Column(scale=2, elem_classes="kartu"):
                    g_kar = gr.Dropdown(nama_karakter(), label="Karakter")
                    with gr.Row():
                        g_produk = gr.Image(type="filepath", label="Produk (opsional)", height=180)
                        g_tempat = gr.Image(type="filepath", label="Tempat / pose (opsional)", height=180)
                    g_prompt = gr.Textbox(lines=4, label="Permintaan (boleh bahasa Indonesia)",
                                          placeholder="Lucy duduk di kasur kamar kos, pegang produk dekat pipi, senyum, sore hari")
                    with gr.Row():
                        g_sudut = gr.Dropdown(["(tidak)"] + list(E.SUDUT), value="(tidak)", label="Atau: ubah sudut kamera anchor")
                        g_rasio = gr.Dropdown(list(RASIO), value="4:5 feed", label="Rasio")
                    with gr.Row():
                        g_jml = gr.Slider(1, 4, 2, step=1, label="Jumlah")
                        g_perjelas = gr.Checkbox(True, label="Perjelas prompt otomatis (AI)")
                    b_g = gr.Button("✨ Buat gambar", variant="primary")
                with gr.Column(scale=3, elem_classes="kartu"):
                    g_gal = gr.Gallery(label="Hasil (urut dari paling mirip) — klik untuk memilih", columns=2, height=560, object_fit="contain")
                    g_daftar = gr.State([]); g_dipilih = gr.State(None)
                    with gr.Row():
                        b_ke_awal = gr.Button("➡️ Jadikan frame awal video")
                        b_ke_akhir = gr.Button("➡️ Jadikan frame akhir video")
                    g_info = gr.Textbox(label="Detail (skor, prompt, deskripsi terkunci)", lines=8)

        # ---------------- VIDEO
        with gr.Tab("🎞️ Video"):
            with gr.Tabs():
                with gr.Tab("Satu klip"):
                    with gr.Row():
                        with gr.Column(scale=2, elem_classes="kartu"):
                            v_mode = gr.Radio(["Frame awal", "Frame akhir", "Awal + akhir"], value="Frame awal", label="Mode")
                            with gr.Row():
                                v_awal = gr.Image(type="filepath", label="Frame awal", height=220)
                                v_akhir = gr.Image(type="filepath", label="Frame akhir", height=220)
                            v_produk = gr.Image(type="filepath", label="Produk (opsional, dikunci)", height=150)
                            v_prompt = gr.Textbox(lines=3, label="Gerakan (boleh bahasa Indonesia)", placeholder="Lucy senyum ke kamera lalu merapikan rambut")
                            with gr.Row():
                                v_detik = gr.Slider(2, 5, 5, step=1, label="Durasi (detik)")
                                v_halus = gr.Checkbox(True, label="Halus 32 fps")
                                v_perjelas = gr.Checkbox(True, label="Perjelas prompt (AI)")
                            b_v = gr.Button("🎬 Buat video", variant="primary")
                        with gr.Column(scale=3, elem_classes="kartu"):
                            v_out = gr.Video(label="Hasil", height=520)
                            v_last = gr.Image(label="Frame terakhir (bisa dipakai untuk klip berikutnya)", height=160, type="filepath")
                            v_info = gr.Textbox(label="Prompt gerak", lines=4)
                with gr.Tab("Storyboard"):
                    gr.Markdown("Isi adegan berurutan. Adegan tanpa gambar memakai **frame terakhir adegan sebelumnya**. "
                                "Frame akhir opsional (bila diisi, adegan berakhir tepat di gambar itu).")
                    sb_inputs = []
                    with gr.Row():
                        for i in range(1, 5):
                            with gr.Column(elem_classes="kartu"):
                                gr.Markdown(f"**Adegan {i}**")
                                a_img = gr.Image(type="filepath", label="Gambar awal" + (" (wajib)" if i == 1 else " (opsional)"), height=170)
                                a_txt = gr.Textbox(lines=3, label="Gerakan")
                                a_end = gr.Image(type="filepath", label="Frame akhir (opsional)", height=120)
                                sb_inputs += [a_img, a_txt, a_end]
                    with gr.Row():
                        sb_produk = gr.Image(type="filepath", label="Produk (opsional)", height=120)
                        sb_detik = gr.Slider(2, 5, 4, step=1, label="Durasi per adegan")
                        sb_halus = gr.Checkbox(True, label="Halus 32 fps")
                        sb_perjelas = gr.Checkbox(True, label="Perjelas prompt (AI)")
                    b_sb = gr.Button("🎬 Buat storyboard", variant="primary")
                    with gr.Row():
                        sb_out = gr.Video(label="Video gabungan", height=480)
                        sb_klip = gr.Files(label="Klip per adegan")
                    sb_log = gr.Textbox(label="Progres", lines=6)

        # ---------------- UGC
        with gr.Tab("🛍️ UGC (segera)"):
            gr.Markdown("### Video UGC dengan suara — sesi berikutnya\n- Upload **produk** (dikunci bentuk, warna, label)\n"
                        "- Pilih karakter + tulis skrip (bahasa Indonesia)\n- **Suara**: upload sampel suara (boleh berisik), dibersihkan "
                        "lalu ditiru, terdengar natural\n- Video berbicara dengan gerak bibir sesuai suara")

    # ---------------- events
    b_ksimpan.click(k_simpan, [k_nama, k_anchor, k_badan, k_cat], [gal_k, dd_k, g_kar, t_k])
    b_lihat.click(k_lihat, [dd_k], [img_sheet, txt_ident])
    b_ta.click(k_turnaround, [dd_k, n_coba], [img_sheet, log_ta])
    b_g.click(g_buat, [g_kar, g_produk, g_tempat, g_prompt, g_rasio, g_jml, g_perjelas, g_sudut], [g_gal, g_daftar, g_info])
    g_gal.select(g_pilih, [g_daftar], [g_dipilih])
    b_ke_awal.click(lambda x: x, [g_dipilih], [v_awal])
    b_ke_akhir.click(lambda x: x, [g_dipilih], [v_akhir])
    b_v.click(v_buat, [v_mode, v_awal, v_akhir, v_prompt, v_produk, v_detik, v_halus, v_perjelas], [v_out, v_last, v_info])
    b_sb.click(v_storyboard, [sb_produk, sb_detik, sb_halus, sb_perjelas] + sb_inputs, [sb_out, sb_klip, sb_log])
    b_simpan.click(p_simpan, None, f_paket)
    f_muat.upload(p_muat, [f_muat], [t_paket, gal_k, dd_k, g_kar])

app.queue(default_concurrency_limit=1).launch(server_name="0.0.0.0", server_port=7860, allowed_paths=["/root", "/ComfyUI/output"],
                                              css=CSS, theme=gr.themes.Base(primary_hue="violet", neutral_hue="slate"))
