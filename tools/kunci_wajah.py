r"""Pengunci wajah Lucy (versi mandiri, tanpa paket insightface).
Cara pakai: klik dua kali JALANKAN.bat
  acuan\        foto wajah Lucy (sumber identitas)
  Lucy_mentah\  gambar dasar dari ModelScope/Gemini/dll
  Lucy_jadi\    hasil (nama file diberi tanda OK/CEK + skor)
  models\       file model .onnx / .npy
"""
import os, glob, sys
import numpy as np, cv2, onnxruntime as ort
ort.set_default_logger_severity(3)   # sembunyikan peringatan kuning

DIR = os.path.dirname(os.path.abspath(__file__))
P = lambda *a: os.path.join(DIR, *a)
BATAS = 0.70      # skor minimal "Lucy"
BLEND = 0.35
os.makedirs(P('Lucy_jadi'), exist_ok=True)
CPU = ['CPUExecutionProvider']

def sesi(nama):
    return ort.InferenceSession(P('models', nama), providers=CPU)

# ---------- deteksi wajah (SCRFD det_10g) ----------
det = sesi('det_10g.onnx'); det_in = det.get_inputs()[0].name; det_out = [o.name for o in det.get_outputs()]
def nms(d, th=0.4):
    x1, y1, x2, y2, s = d.T; area = (x2 - x1 + 1) * (y2 - y1 + 1); order = s.argsort()[::-1]; keep = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        order = order[np.where(inter / (area[i] + area[order[1:]] - inter) <= th)[0] + 1]
    return keep
def deteksi(img, th=0.5, size=640):
    h, w = img.shape[:2]; r = min(size / w, size / h); nw, nh = int(w * r), int(h * r)
    canvas = np.zeros((size, size, 3), np.uint8); canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
    blob = cv2.dnn.blobFromImage(canvas, 1 / 128, (size, size), (127.5, 127.5, 127.5), swapRB=True)
    outs = det.run(det_out, {det_in: blob}); B, K, S = [], [], []
    for i, st in enumerate((8, 16, 32)):
        sc = outs[i].reshape(-1); bb = outs[i + 3].reshape(-1, 4) * st; kp = outs[i + 6].reshape(-1, 10) * st
        g = size // st; c = np.stack(np.mgrid[:g, :g][::-1], -1).astype(np.float32).reshape(-1, 2) * st
        c = np.repeat(c, 2, axis=0); idx = np.where(sc >= th)[0]
        b = np.hstack([c - bb[:, :2], c + bb[:, 2:]])[idx]
        k = (np.repeat(c, 5, axis=0).reshape(-1, 5, 2) + kp.reshape(-1, 5, 2))[idx]
        B.append(b); K.append(k); S.append(sc[idx])
    B, K, S = np.vstack(B) / r, np.vstack(K) / r, np.hstack(S)
    if not len(S): return []
    d = np.hstack([B, S[:, None]]); keep = nms(d)
    return [(d[i, :4], K[i]) for i in keep]
def wajah_terbesar(img):
    f = deteksi(img)
    return max(f, key=lambda x: (x[0][2] - x[0][0]) * (x[0][3] - x[0][1])) if f else None

# ---------- penyelarasan wajah ----------
ARC = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
def umeyama(src, dst):
    n = src.shape[0]; mu_s, mu_d = src.mean(0), dst.mean(0); s, d = src - mu_s, dst - mu_d
    A = d.T @ s / n; U, Sg, Vt = np.linalg.svd(A); D = np.eye(2)
    if np.linalg.det(A) < 0: D[1, 1] = -1
    R = U @ D @ Vt; scale = (Sg * np.diag(D)).sum() / s.var(0).sum()
    M = np.zeros((2, 3), np.float32); M[:, :2] = scale * R; M[:, 2] = mu_d - scale * R @ mu_s
    return M
def matriks(kps, size):
    if size % 112 == 0: dst = ARC * (size / 112)
    else: dst = ARC * (size / 128); dst[:, 0] += 8 * size / 128
    return umeyama(kps.astype(np.float32), dst)

# ---------- pengenal wajah (ArcFace w600k) ----------
rec = sesi('w600k_r50.onnx'); rec_in = rec.get_inputs()[0].name
def embedding(img, kps):
    a = cv2.warpAffine(img, matriks(kps, 112), (112, 112))
    blob = cv2.dnn.blobFromImage(a, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
    e = rec.run(None, {rec_in: blob})[0][0]; return e / np.linalg.norm(e)

# ---------- identitas Lucy ----------
E = []
for p in sorted(glob.glob(P('acuan', '*.*'))):
    img = cv2.imread(p)
    if img is None: continue
    f = wajah_terbesar(img)
    if f is not None: E.append(embedding(img, f[1]))
if not E: sys.exit('Folder acuan kosong atau wajah tidak terdeteksi')
cen = np.mean(E, 0); cen /= np.linalg.norm(cen)
print(f'Identitas Lucy dari {len(E)} foto acuan')

# ---------- tukar wajah (inswapper) ----------
sw = sesi('inswapper_128.onnx'); emap = np.load(P('models', 'inswapper_emap.npy'))
latent = (cen.reshape(1, -1) @ emap); latent = (latent / np.linalg.norm(latent)).astype(np.float32)
def tukar(img, kps):
    M = matriks(kps, 128); a = cv2.warpAffine(img, M, (128, 128))
    blob = cv2.dnn.blobFromImage(a, 1 / 255, (128, 128), (0, 0, 0), swapRB=True)
    y = sw.run(None, {'target': blob, 'source': latent})[0][0].transpose(1, 2, 0)
    fake = np.clip(255 * y, 0, 255).astype(np.uint8)[:, :, ::-1]
    IM = cv2.invertAffineTransform(M); h, w = img.shape[:2]
    back = cv2.warpAffine(fake, IM, (w, h)); white = cv2.warpAffine(np.full((128, 128), 255, np.float32), IM, (w, h))
    white[white > 20] = 255; ys, xs = np.where(white == 255)
    size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min()))); k = max(size // 10, 10)
    m = cv2.erode(white, np.ones((k, k), np.uint8)); k = max(size // 20, 5)
    m = cv2.GaussianBlur(m, (2 * k + 1, 2 * k + 1), 0)[..., None] / 255
    return (m * back + (1 - m) * img).astype(np.uint8)

# ---------- penajam (GFPGAN 1.4) ----------
gf = sesi('gfpgan_1.4.onnx'); gf_in = gf.get_inputs()[0].name
FFHQ = np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                 [0.39308822, 0.72541100], [0.61150205, 0.72490465]], np.float32) * 512
def tajamkan(img, kps):
    M = umeyama(kps.astype(np.float32), FFHQ); crop = cv2.warpAffine(img, M, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    x = (crop[:, :, ::-1].astype(np.float32) / 255 - 0.5) / 0.5
    y = gf.run(None, {gf_in: x.transpose(2, 0, 1)[None]})[0][0]
    y = ((np.clip(y, -1, 1) + 1) / 2 * 255).transpose(1, 2, 0)[:, :, ::-1]
    y = cv2.addWeighted(y.astype(np.float32), BLEND, crop.astype(np.float32), 1 - BLEND, 0)
    IM = cv2.invertAffineTransform(M); h, w = img.shape[:2]
    mask = np.zeros((512, 512), np.float32); cv2.rectangle(mask, (48, 48), (464, 464), 1, -1); mask = cv2.GaussianBlur(mask, (0, 0), 20)
    back = cv2.warpAffine(y, IM, (w, h)); m = cv2.warpAffine(mask, IM, (w, h))[..., None]
    return (back * m + img * (1 - m)).astype(np.uint8)

TEKSTUR = 1.0   # kembalikan pori & noise foto asli (0 = mati)
def kembalikan_tekstur(asli, hasil, kps):
    # detail halus (pori, noise HP) diambil dari foto asli, bentuk wajah dari hasil tukar
    h, w = asli.shape[:2]; M = umeyama(kps.astype(np.float32), FFHQ); IM = cv2.invertAffineTransform(M)
    mask = np.zeros((512, 512), np.float32); cv2.rectangle(mask, (60, 60), (452, 452), 1, -1)
    m = cv2.warpAffine(cv2.GaussianBlur(mask, (0, 0), 22), IM, (w, h))[..., None]
    a, b = asli.astype(np.float32), hasil.astype(np.float32)
    sig = max(1.2, (np.linalg.norm(kps[0] - kps[1]) / 60))
    detail = a - cv2.GaussianBlur(a, (0, 0), sig)
    baru = cv2.GaussianBlur(b, (0, 0), sig) + TEKSTUR * detail
    return np.clip(baru * m + b * (1 - m), 0, 255).astype(np.uint8)

def skor(img):
    f = wajah_terbesar(img); return float(embedding(img, f[1]) @ cen) if f is not None else None

# ---------- proses ----------
files = sorted(sum((glob.glob(P('Lucy_mentah', e)) for e in ('*.png', '*.jpg', '*.jpeg', '*.webp')), []))
print(f'{len(files)} gambar di Lucy_mentah')
for p in files:
    nama = os.path.splitext(os.path.basename(p))[0]
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    f = wajah_terbesar(img) if img is not None else None
    if f is None: print(f'  {nama}: wajah tidak terdeteksi, dilewati'); continue
    k = f[1]; lebar = f[0][2] - f[0][0]
    if np.linalg.norm(k[0] - k[1]) / max(lebar, 1) < 0.28:
        # wajah menyamping (profil): tukar wajah justru membuat buram, jadi foto asli dipakai apa adanya
        awal = skor(img) or 0
        cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(P('Lucy_jadi', f'{nama}_PROFIL-ASLI_{awal:.2f}.jpg'))
        print(f'  {nama}: profil samping, dipakai asli ({awal:.2f})'); continue
    awal = skor(img); out = tukar(img, f[1])
    f2 = wajah_terbesar(out)
    if f2 is not None and BLEND > 0: out = tajamkan(out, f2[1])
    if TEKSTUR > 0: out = kembalikan_tekstur(img, out, f[1])
    akhir = skor(out) or 0
    tanda = 'OK' if akhir >= BATAS else 'CEK'
    cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(P('Lucy_jadi', f'{nama}_{tanda}_{akhir:.2f}.jpg'))
    print(f'  {nama}: {awal:.2f} -> {akhir:.2f} [{tanda}]')
print('Selesai. Hasil ada di folder Lucy_jadi')
