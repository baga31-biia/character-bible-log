# Skor kemiripan wajah (ArcFace antelopev2) hasil vs foto acuan Lucy.  python skor_wajah.py
import glob, os, sys, cv2, numpy as np
from insightface.app import FaceAnalysis
app = FaceAnalysis(name="antelopev2", root="/workspace/runpod-slim/ComfyUI/models/insightface",
                   providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))
def emb(p):
    f = app.get(cv2.imread(p))
    if not f: return None
    f = max(f, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]))
    return f.normed_embedding
acuan = [e for e in (emb(p) for p in glob.glob("/workspace/lucy/acuan/*")) if e is not None]
c = np.mean(acuan, 0); c /= np.linalg.norm(c)
for p in sorted(glob.glob("/workspace/lucy/hasil/*.png")):
    e = emb(p)
    print(f"{os.path.basename(p):40s}", "wajah tidak terdeteksi" if e is None else f"skor {float(e @ c):.2f}")
