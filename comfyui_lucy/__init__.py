# ComfyUI-Lucy: node bantu untuk pipeline "upload + prompt sederhana" ala platform generate berbayar.
#   Lucy Describe (image-to-text) -> Lucy Prompt Builder (kunci deskripsi + ubah yang diminta saja)
#   -> (Qwen-Image-Edit / Wan 2.2) -> Lucy Face Select (pilih hasil dengan wajah paling mirip)
# Tidak berisi foto/LoRA/data pribadi. Model VLM dimuat dari models/LLM/<nama folder>.
import os, json, re, gc
import numpy as np
import torch
import folder_paths

LLM_DIR = os.path.join(folder_paths.models_dir, "LLM")
_VLM = {}

LUCY_IDENTITY = (
    "young Indonesian woman named Lucy, oval face, natural light-tan skin with visible pores, dark brown almond eyes, "
    "straight natural eyebrows, small nose, soft pink lips, shoulder-to-chest length layered hair in warm dark chocolate "
    "brown with subtle lighter brown highlights, soft side part slightly off-center, natural volume at the crown, "
    "ends softly curving inward, slim natural build, no hijab unless requested"
)

DESC_FOKUS = {
    "orang": "the PERSON: face shape, eyes, eyebrows, nose, lips, skin tone and texture, hair (exact color, length, "
             "parting, texture, style), body build, outfit (each garment, color, material, fit), accessories, pose.",
    "produk": "the PRODUCT: exact type, shape and proportions, every color, material and finish, cap/lid, "
              "ALL visible label text copied verbatim in quotes, logo shape and position, size relative to a hand.",
    "tempat": "the SCENE: location type, background objects and their positions, colors, materials, "
              "light source direction, time of day, mood.",
    "semua": "the PERSON, any PRODUCT (copy label text verbatim in quotes), the SCENE, LIGHTING and CAMERA "
             "(angle, distance, lens feel, phone or studio look).",
}


def _cari_model():
    if not os.path.isdir(LLM_DIR):
        return []
    return sorted(d for d in os.listdir(LLM_DIR) if os.path.isdir(os.path.join(LLM_DIR, d)))


def _muat(nama):
    if nama in _VLM:
        return _VLM[nama]
    from transformers import AutoProcessor
    try:
        from transformers import AutoModelForImageTextToText as Kelas
    except ImportError:
        from transformers import Qwen2_5_VLForConditionalGeneration as Kelas
    path = os.path.join(LLM_DIR, nama)
    model = Kelas.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")
    proc = AutoProcessor.from_pretrained(path)
    _VLM.clear(); _VLM[nama] = (model, proc)
    return _VLM[nama]


def _lepas():
    _VLM.clear(); gc.collect(); torch.cuda.empty_cache()


def _ke_pil(img):
    from PIL import Image
    a = (img[0].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(a)
    im.thumbnail((1024, 1024))
    return im


def _tanya(nama, sistem, teks, gambar=None, maks=600):
    model, proc = _muat(nama)
    isi = []
    for g in gambar or []:
        isi.append({"type": "image", "image": g})
    isi.append({"type": "text", "text": teks})
    pesan = [{"role": "system", "content": [{"type": "text", "text": sistem}]},
             {"role": "user", "content": isi}]
    prompt = proc.apply_chat_template(pesan, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[prompt], images=gambar or None, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=maks, do_sample=False)
    jawab = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return jawab.strip()


class LucyDescribe:
    """Image-to-text: deskripsi faktual yang akan DIKUNCI (tidak diubah kecuali diminta)."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "fokus": (list(DESC_FOKUS.keys()),),
                             "vlm": (_cari_model() or ["(belum ada model di models/LLM)"],)},
                "optional": {"lepas_vram": ("BOOLEAN", {"default": False})}}
    RETURN_TYPES = ("STRING",); RETURN_NAMES = ("deskripsi_terkunci",)
    FUNCTION = "run"; CATEGORY = "Lucy"

    def run(self, image, fokus, vlm, lepas_vram=False):
        sistem = ("You write precise, factual reference descriptions for image generation. Describe only what is "
                  "visible. No opinions, no beauty words, no guessing brand names that are not readable. "
                  "Use short labeled lines in English.")
        teks = f"Describe {DESC_FOKUS[fokus]} Output 6-14 labeled lines like 'HAIR: ...'."
        hasil = _tanya(vlm, sistem, teks, [_ke_pil(image)])
        if lepas_vram:
            _lepas()
        return (f"[{fokus.upper()} - LOCKED]\n{hasil}",)


class LucyPromptBuilder:
    """Gabungkan deskripsi terkunci + permintaan singkat (boleh bahasa Indonesia) -> prompt Inggris yang detail."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                    "permintaan": ("STRING", {"multiline": True, "default": "Lucy di kamar kos, pegang produk, senyum ke kamera"}),
                    "mode": (["foto_edit", "video_gerak"],),
                    "gaya": (["foto HP candid", "foto studio produk", "konten review TikTok"],),
                    "vlm": (_cari_model() or ["(belum ada model di models/LLM)"],)},
                "optional": {
                    "desk_orang": ("STRING", {"forceInput": True}),
                    "desk_produk": ("STRING", {"forceInput": True}),
                    "desk_tempat": ("STRING", {"forceInput": True}),
                    "identitas_lucy": ("STRING", {"multiline": True, "default": LUCY_IDENTITY}),
                    "lepas_vram": ("BOOLEAN", {"default": True})}}
    RETURN_TYPES = ("STRING", "STRING"); RETURN_NAMES = ("prompt_final", "catatan")
    FUNCTION = "run"; CATEGORY = "Lucy"

    def run(self, permintaan, mode, gaya, vlm, desk_orang="", desk_produk="", desk_tempat="",
            identitas_lucy=LUCY_IDENTITY, lepas_vram=True):
        kunci = "\n\n".join(x for x in [desk_orang, desk_produk, desk_tempat] if x)
        if mode == "foto_edit":
            aturan = (
                "You write ONE prompt for an image-EDIT model that receives reference images: image 1 = the person, "
                "image 2 = the product (if any), image 3 = the scene (if any).\n"
                "Rules:\n1. Start with: 'Keep the woman from image 1 exactly the same: same face, same hair, same "
                "skin.' If a product exists add: 'Keep the product from image 2 exactly the same: same shape, colors, "
                "logo and label text.'\n2. Copy every LOCKED attribute word-for-word unless the user request "
                "explicitly changes that attribute. Never invent new hair color, new outfit or new product details.\n"
                "3. Apply ONLY the changes in the user request (translate Indonesian to English).\n"
                "4. Describe pose, hands holding the product naturally (correct finger count), camera and light for "
                f"the style: {gaya}.\n5. 90-170 words, plain English, no lists, no quotes around the whole prompt.")
        else:
            aturan = (
                "You write ONE motion prompt for an image-to-video model (the first frame is given). Rules:\n"
                "1. Do not describe a new person or product; say 'the woman' and 'the product in her hand'.\n"
                "2. Copy product colors/label from LOCKED text and add: 'the product keeps the exact same shape, "
                "colors and label text in every frame, label facing the camera'.\n"
                "3. Motion at normal real-time speed (NOT slow motion), 2-3 clear actions in 5 seconds, natural "
                f"blinking, lip movement if talking, handheld phone camera. Style: {gaya}.\n"
                "4. 50-90 words, plain English.")
        teks = (f"CHARACTER IDENTITY (always true):\n{identitas_lucy}\n\nLOCKED DESCRIPTIONS:\n{kunci or '(none)'}\n\n"
                f"USER REQUEST (may be Indonesian):\n{permintaan}\n\nWrite the final prompt now.")
        hasil = _tanya(vlm, aturan, teks, maks=400)
        hasil = re.sub(r"^\s*(final prompt|prompt)\s*:\s*", "", hasil, flags=re.I).strip().strip('"')
        if lepas_vram:
            _lepas()
        return (hasil, f"KUNCI DIPAKAI:\n{kunci}\n\nPERMINTAAN: {permintaan}")


class LucyFaceSelect:
    """Hitung kemiripan wajah (ArcFace antelopev2) tiap gambar vs acuan, keluarkan yang terbaik."""
    _app = None

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"gambar": ("IMAGE",), "acuan_wajah": ("IMAGE",),
                             "batas": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.01})}}
    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING"); RETURN_NAMES = ("terbaik", "skor", "laporan")
    FUNCTION = "run"; CATEGORY = "Lucy"

    def _emb(self, arr):
        import cv2
        if LucyFaceSelect._app is None:
            from insightface.app import FaceAnalysis
            app = FaceAnalysis(name="antelopev2", root=os.path.join(folder_paths.models_dir, "insightface"),
                               providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_size=(640, 640)); LucyFaceSelect._app = app
        bgr = cv2.cvtColor((arr * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        f = LucyFaceSelect._app.get(bgr)
        if not f:
            return None
        f = max(f, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        return f.normed_embedding

    def run(self, gambar, acuan_wajah, batas):
        ref = [e for e in (self._emb(a) for a in acuan_wajah.cpu().numpy()) if e is not None]
        if not ref:
            raise ValueError("Wajah di gambar acuan tidak terdeteksi")
        c = np.mean(ref, 0); c /= np.linalg.norm(c)
        skor = []
        for g in gambar.cpu().numpy():
            e = self._emb(g); skor.append(-1.0 if e is None else float(e @ c))
        i = int(np.argmax(skor))
        lap = "  ".join(f"#{k+1}:{s:.2f}{'*' if k == i else ''}" for k, s in enumerate(skor))
        lap += f"  | terbaik #{i+1} = {skor[i]:.2f} " + ("LULUS" if skor[i] >= batas else f"DI BAWAH BATAS {batas}")
        print("[LucyFaceSelect]", lap)
        return (gambar[i:i+1], skor[i], lap)


class LucyShowText:
    """Tampilkan teks (deskripsi/prompt) di layar ComfyUI."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"teks": ("STRING", {"forceInput": True})}}
    RETURN_TYPES = (); FUNCTION = "run"; OUTPUT_NODE = True; CATEGORY = "Lucy"

    def run(self, teks):
        print("[Lucy]", teks[:2000])
        return {"ui": {"text": [teks]}}


NODE_CLASS_MAPPINGS = {"LucyDescribe": LucyDescribe, "LucyPromptBuilder": LucyPromptBuilder,
                       "LucyFaceSelect": LucyFaceSelect, "LucyShowText": LucyShowText}
NODE_DISPLAY_NAME_MAPPINGS = {"LucyDescribe": "Lucy 1. Describe (image→text, dikunci)",
                              "LucyPromptBuilder": "Lucy 2. Prompt Builder (permintaan → prompt detail)",
                              "LucyFaceSelect": "Lucy 4. Pilih Wajah Terbaik (skor)",
                              "LucyShowText": "Lucy Tampilkan Teks"}
