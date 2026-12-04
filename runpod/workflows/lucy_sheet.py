# Susun hasil turnaround menjadi character sheet (1 gambar) + versi kecil untuk dikirim.
import glob, os, sys
from PIL import Image, ImageDraw, ImageFont
D = sys.argv[1] if len(sys.argv) > 1 else "/root/lucy/turnaround"
fs = sorted(glob.glob(f"{D}/*_*.png"))
def font(n):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if os.path.exists(p): return ImageFont.truetype(p, n)
    return ImageFont.load_default()
def baris(prefix, tinggi):
    out = []
    for f in [x for x in fs if os.path.basename(x).startswith(prefix)]:
        im = Image.open(f).convert("RGB"); im = im.resize((int(im.width * tinggi / im.height), tinggi))
        nama = os.path.basename(f)[:-4]; lab = nama.rsplit("_", 1); out.append((im, f"{lab[0][4:]}  {lab[1]}"))
    return out
rows = [("SUDUT WAJAH", baris("A", 520)), ("EKSPRESI", baris("B", 520)),
        ("FULL BODY + SUDUT", baris("C", 640) + baris("D", 640)), ("POSE", baris("E", 640))]
F1, F2 = font(34), font(22); pad = 16
W = max(sum(im.width + pad for im, _ in r) + pad for _, r in rows if r)
H = sum((r[0][0].height if r else 0) + 90 for _, r in rows) + 80
sheet = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(sheet)
d.text((pad, 15), "LUCY ANDRIANA - CHARACTER SHEET (dari 1 anchor)", fill="black", font=F1); y = 70
for judul, r in rows:
    if not r: continue
    d.text((pad, y), judul, fill=(60, 60, 60), font=F2); y += 32; x = pad
    for im, lab in r:
        sheet.paste(im, (x, y)); d.text((x + 6, y + im.height + 4), lab, fill="black", font=F2); x += im.width + pad
    y += r[0][0].height + 58
sheet.save(f"{D}/LUCY_character_sheet.jpg", quality=90)
k = sheet.copy(); k.thumbnail((2400, 2400)); k.save(f"{D}/LUCY_character_sheet_kecil.jpg", quality=82)
print("OK", sheet.size, len(fs), "gambar")
