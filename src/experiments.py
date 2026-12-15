# Uji noise: enrollment bersih (take 1+2), uji take 3 + noise putih (AWGN) pada SNR tertentu.
# Threshold TIDAK dihitung ulang: diambil dari results/tables/threshold_PRO.json.
# Jalankan: python src/experiments.py
import csv, json
from collections import Counter
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from config import CLEAN_DIR, TAB_DIR, FIG_DIR
from preprocess import load_clean, segments
from features import mfcc_stats
from train_eval import templates, trials, far_frr, eer

DEV = "PRO"
SNRS = [None, 40, 35, 30, 25, 20, 10, 0]      
N_REP = 3                     # ulangi noise acak 3x, hasil dirata-rata
FIG_DIR.mkdir(parents=True, exist_ok=True)

th = json.load(open(TAB_DIR / f"threshold_{DEV}.json"))["threshold"]
d = np.load(TAB_DIR / f"features_{DEV}.npz")
X, spk, take = d["X"], d["spk"], d["take"]
tr = take <= 2
sc = StandardScaler().fit(X[tr])
Xtr = sc.transform(X[tr])
ids, T = templates(Xtr, spk[tr])
svm = SVC(kernel="rbf", C=10, gamma="scale").fit(Xtr, spk[tr])

tests = [(int(f.name[3:5]), f, load_clean(f))
         for f in sorted((CLEAN_DIR / DEV).glob(f"SPK*_T3_{DEV}.wav"))]
print(f"Threshold terkunci: {th:.3f} | file uji (take 3): {len(tests)}")

def add_awgn(y, snr_db, rng):
    p = np.mean(y ** 2)
    return y + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(y))

def run(snr, seed):
    rng = np.random.default_rng(seed)
    F, sp, fl = [], [], []
    for s, f, y in tests:
        yy = y if snr is None else add_awgn(y, snr, rng)
        for k, seg in enumerate(segments(yy)):
            F.append(mfcc_stats(seg)); sp.append(s); fl.append(f.stem)
    Xs, sp, fl = sc.transform(np.array(F)), np.array(sp), np.array(fl)
    gen, imp = trials(Xs, sp, ids, T)
    far, frr = far_frr(gen, imp, th)
    e, _ = eer(gen, imp)
    pred = svm.predict(Xs)
    ft, fp = [], []
    for f in np.unique(fl):
        m = fl == f
        ft.append(sp[m][0]); fp.append(Counter(pred[m]).most_common(1)[0][0])
    return dict(n=len(sp), far=far, frr=frr, eer=e, acc_seg=accuracy_score(sp, pred),
                acc_file=accuracy_score(ft, fp)), gen, imp

rows, curves = [], {}
for snr in SNRS:
    label = "Clean" if snr is None else f"SNR {snr} dB"
    res = [run(snr, 100 + r) for r in range(1 if snr is None else N_REP)]
    m = {k: float(np.mean([r[0][k] for r in res])) for k in res[0][0]}
    sd = float(np.std([r[0]["acc_seg"] for r in res]))
    curves[label] = (res[0][1], res[0][2])
    rows.append([label, int(m["n"]), m["acc_seg"], sd, m["acc_file"], m["far"], m["frr"], m["eer"]])
    print(f"{label:10s} | segmen {int(m['n'])} | akurasi segmen {m['acc_seg']*100:5.1f}% (sd {sd*100:.1f}) | "
          f"akurasi file {m['acc_file']*100:5.1f}% | FAR {m['far']*100:5.2f}% | FRR {m['frr']*100:5.2f}% | EER ref {m['eer']*100:5.2f}%")

with open(TAB_DIR / f"noise_{DEV}.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["kondisi", "n_segmen", "acc_segmen", "sd_acc_segmen", "acc_file", "far", "frr", "eer_ref"])
    w.writerows(rows)

lab = [r[0] for r in rows]
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(lab, [r[2] * 100 for r in rows], "o-", label="Akurasi SVM (segmen)")
ax.plot(lab, [r[5] * 100 for r in rows], "s-", color="r", label="FAR @ threshold terkunci")
ax.plot(lab, [r[6] * 100 for r in rows], "^-", color="b", label="FRR @ threshold terkunci")
ax.set_ylabel("%"); ax.set_title("Pengaruh noise (mic proper)"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIG_DIR / f"noise_{DEV}_metrics.png", dpi=200); plt.close()

plt.figure(figsize=(6.5, 4.5))
for name, (g, i) in curves.items():
    ts = np.linspace(-0.8, 1.0, 300)
    p = plt.plot(ts, [np.mean(g < t) * 100 for t in ts], label=f"FRR {name}")
    plt.plot(ts, [np.mean(i >= t) * 100 for t in ts], "--", color=p[0].get_color())
plt.axvline(th, color="g", ls=":", label=f"threshold {th:.2f}")
plt.xlabel("Threshold"); plt.ylabel("Error (%)"); plt.legend(fontsize=7)
plt.title("FAR (putus-putus) dan FRR per kondisi"); plt.tight_layout()
plt.savefig(FIG_DIR / f"noise_{DEV}_curves.png", dpi=200); plt.close()
print("Tersimpan: results/tables/noise_PRO.csv + 2 gambar di results/figures/")
