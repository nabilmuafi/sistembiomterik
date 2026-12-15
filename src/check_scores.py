# Diagnostik: kenapa kurva same-device laptop tidak turun ke 0%/naik ke 100% di threshold 1.0?
# Skor cosine seharusnya tidak mencapai 1.0 pada suara asli. Script ini mengecek fitur dan skornya.
# Jalankan: python src/check_scores.py LAP        (atau HP)
import sys, numpy as np
from sklearn.preprocessing import StandardScaler
from config import TAB_DIR
from train_eval import templates, trials

dev = sys.argv[1].upper() if len(sys.argv) > 1 else "LAP"
d = np.load(TAB_DIR / f"features_{dev}.npz")
X, spk, take, name = d["X"], d["spk"], d["take"], d["name"]
files = np.array([n.rsplit("_seg", 1)[0] for n in name])
tr, te = take <= 2, take == 3
sc = StandardScaler().fit(X[tr])
Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
print(f"Perangkat {dev} | enrollment {tr.sum()} segmen | uji {te.sum()} segmen")
print("NaN / inf di fitur:", int(np.isnan(X).sum()), "/", int(np.isinf(X).sum()))
sd = X[tr].std(axis=0)
print("Dimensi dengan std enrollment < 1e-6:", int((sd < 1e-6).sum()), "| std terkecil:", f"{sd.min():.2e}")
print("Nilai |fitur terstandar| di data uji: maks", f"{np.abs(Xte).max():.1f}",
      "| persentil 99:", f"{np.percentile(np.abs(Xte), 99):.1f}", "| pada dimensi", int(np.abs(Xte).max(axis=0).argmax()))
nm = np.linalg.norm(Xte, axis=1)
print("Norma segmen uji (min / median / maks):", f"{nm.min():.1f} / {np.median(nm):.1f} / {nm.max():.1f}")
top = np.argsort(np.abs(Xte).mean(axis=0))[::-1][:5]
print("5 dimensi dengan rata-rata |nilai| terbesar di data uji:", top.tolist(), np.round(np.abs(Xte).mean(axis=0)[top], 1).tolist())
ids, T = templates(Xtr, spk[tr])
gen, imp = trials(Xte, spk[te], ids, T)
print(f"Skor genuine : min {gen.min():.3f} | maks {gen.max():.4f} | >= 0.9999: {np.mean(gen >= .9999)*100:.1f}% | NaN {int(np.isnan(gen).sum())}")
print(f"Skor impostor: min {imp.min():.3f} | maks {imp.max():.4f} | >= 0.9999: {np.mean(imp >= .9999)*100:.1f}% | < -0.8: {np.mean(imp < -.8)*100:.1f}% | NaN {int(np.isnan(imp).sum())}")

fte = files[te]
hi = gen >= .9999
print("\nFile uji yang skor genuine-nya >= 0.9999 (segmen bermasalah / segmen file):")
for f in np.unique(fte[hi]):
    print("  ", f, int((fte[hi] == f).sum()), "/", int((fte == f).sum()))
if not hi.any(): print("   (tidak ada)")

# vektor fitur yang persis sama di banyak segmen (tanda rekaman kosong/rusak yang menghasilkan fitur identik)
_, inv, cnt = np.unique(np.round(X, 5), axis=0, return_inverse=True, return_counts=True)
inv = np.asarray(inv).ravel()
dup = np.where(cnt > 1)[0]
print(f"\nVektor fitur yang persis sama pada lebih dari 1 segmen: {len(dup)} kelompok")
for g in dup[:8]:
    fs = sorted(set(files[inv == g]))
    print(f"   {cnt[g]} segmen dari {len(fs)} file:", ", ".join(fs[:6]) + (" ..." if len(fs) > 6 else ""))
print("\nJika file yang sama muncul di dua daftar di atas, rekaman itu kemungkinan kosong/rusak dan fiturnya identik.")
