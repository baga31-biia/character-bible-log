import sys, glob, os
sys.argv = ["x", "ACUAN_wajah_depan_utama.png", "ACUAN_badan_5_sudut.png"]
import lucy_turnaround as T
ref = T.emb("ACUAN_wajah_depan_utama.png")
W = T.masuk("ACUAN_wajah_depan_utama.png")
F = T.masuk(sorted(glob.glob(f"{T.OUT}/C01_fullbody_depan_*.png"))[-1])
SAMPING_KANAN = "将镜头转为侧面视角，从她的右侧拍摄 (Turn the camera to a side view from her right side.) Keep the image upright, no rotation of the frame."
SAMPING_KIRI = "将镜头转为侧面视角，从她的左侧拍摄 (Turn the camera to a side view from her left side.) Keep the image upright, no rotation of the frame."
for f in glob.glob(f"{T.OUT}/A04_*") + glob.glob(f"{T.OUT}/D02_*") + glob.glob(f"{T.OUT}/D04_*"):
    os.remove(f)
T.shot("A04_kanan90", [W], SAMPING_KANAN, 1104, 1472, 3, angle=True, ref=ref)
T.shot("D02_full_kiri90", [F], SAMPING_KIRI, 896, 1600, 3, angle=True, ref=ref)
T.shot("D04_full_kanan90", [F], SAMPING_KANAN, 896, 1600, 3, angle=True, ref=ref)
print("SELESAI_ULANG")
