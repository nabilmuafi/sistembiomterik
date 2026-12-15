# Uji beda mic. Enrollment = mic proper take 1+2 (bersih), uji = take 3 dari tiap perangkat.
# Threshold TIDAK dihitung ulang: dikunci dari baseline PRO (results/tables/threshold_PRO.json).
# Tambahan sebagai pembanding: "same-device" = enrollment dan uji sama-sama dari perangkat itu,
# threshold dipilih dari validasi take 2 perangkat itu sendiri (bukan dari data uji).
#
# Prasyarat: python src/build_dataset.py HP   dan   python src/build_dataset.py LAP
# Jalankan:  python src/experiments_device.py
#            python src/experiments_device.py --exclude 17,18,19,20
#   --exclude mengeluarkan pembicara (nomor SPK) dari SEMUA perangkat, baik enrollment maupun uji, supaya
#   perbandingan antar perangkat memakai himpunan pembicara yang sama. Hasil disimpan dengan akhiran _excl
#   dan tidak menimpa hasil 20 pembicara. Threshold tetap 0.311 dari baseline (tidak dihitung ulang).
import csv, json, sys
from collections import Counter
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from config import TAB_DIR, FIG_DIR
from train_eval import templates, trials, far_frr, eer, pick_threshold

EX = []
if "--exclude" in sys.argv:
    EX = [int(v) for v in sys.argv[sys.argv.index("--exclude") + 1].split(",")]
SUF = "_excl" if EX else ""
FIG_DIR.mkdir(parents=True, exist_ok=True)
th = json.load(open(TAB_DIR / "threshold_PRO.json"))["threshold"]
LABEL = {"PRO": "Mic proper", "HP": "Mic HP", "LAP": "Mic laptop"}

def load(dev):
    p = TAB_DIR / f"features_{dev}.npz"
    return np.load(p) if p.exists() else None

def evaluate(Xs, sp, fl, ids, T, svm, threshold):
    gen, imp = trials(Xs, sp, ids, T)
    far, frr = far_frr(gen, imp, threshold)
    e, _ = eer(gen, imp)
    pred = svm.predict(Xs)
    ft, fp = [], []
    for f in np.unique(fl):
        m = fl == f
        ft.append(sp[m][0]); fp.append(Counter(pred[m]).most_common(1)[0][0])
    return dict(n=len(sp), n_file=len(ft), acc_seg=accuracy_score(sp, pred),
                acc_file=accuracy_score(ft, fp), far=far, frr=frr, eer=e), gen, imp

def split(d):
    X, spk, take, name = d["X"], d["spk"], d["take"], d["name"]
    files = np.array([n.rsplit("_seg", 1)[0] for n in name])
    m = ~np.isin(spk, EX)
    return X[m], spk[m], take[m], files[m]

# enrollment PRO (sama seperti baseline dan uji noise)
Xp, sp_p, tk_p, _ = split(load("PRO"))
tr = tk_p <= 2
sc = StandardScaler().fit(Xp[tr])
ids, T = templates(sc.transform(Xp[tr]), sp_p[tr])
svm = SVC(kernel="rbf", C=10, gamma="scale").fit(sc.transform(Xp[tr]), sp_p[tr])
print(f"Threshold terkunci (PRO): {th:.3f}")
if EX:
    print(f"Pembicara dikeluarkan dari semua perangkat: {EX} | dipakai: {len(ids)} pembicara")
    print("Catatan: baris PRO di sini dihitung pada pembicara yang sama, jadi tidak harus sama dengan baseline 20 pembicara.")
print()

rows, curves = [], {}
def add(kind, dev, r, g, i, threshold):
    name = f"{kind}: {LABEL[dev]}"
    curves[name] = (g, i)
    rows.append([kind, dev, r["n"], r["n_file"], r["acc_seg"], r["acc_file"], r["far"], r["frr"], r["eer"], threshold])
    print(f"{name:26s} | segmen {r['n']:3d} | akurasi segmen {r['acc_seg']*100:5.1f}% | "
          f"akurasi file {r['acc_file']*100:5.1f}% | FAR {r['far']*100:5.2f}% | FRR {r['frr']*100:5.2f}% | "
          f"EER ref {r['eer']*100:5.2f}% | th {threshold:.3f}")

print("A. Beda mic (enrollment PRO, uji perangkat lain, threshold terkunci)")
for dev in ("PRO", "HP", "LAP"):
    d = load(dev)
    if d is None:
        print(f"  {dev}: features_{dev}.npz belum ada, dilewati (jalankan build_dataset.py {dev})"); continue
    X, sp, tk, fl = split(d)
    te = tk == 3
    r, g, i = evaluate(sc.transform(X[te]), sp[te], fl[te], ids, T, svm, th)
    add("Cross-device", dev, r, g, i, th)

print("\nB. Pembanding same-device (enrollment dan uji perangkat yang sama, threshold dari validasi sendiri)")
for dev in ("HP", "LAP"):
    d = load(dev)
    if d is None: continue
    X, sp, tk, fl = split(d)
    e_val, th_dev = pick_threshold(X, sp, tk)
    tr_d, te_d = tk <= 2, tk == 3
    sc_d = StandardScaler().fit(X[tr_d])
    ids_d, T_d = templates(sc_d.transform(X[tr_d]), sp[tr_d])
    svm_d = SVC(kernel="rbf", C=10, gamma="scale").fit(sc_d.transform(X[tr_d]), sp[tr_d])
    r, g, i = evaluate(sc_d.transform(X[te_d]), sp[te_d], fl[te_d], ids_d, T_d, svm_d, th_dev)
    add("Same-device", dev, r, g, i, th_dev)

with open(TAB_DIR / f"device_results{SUF}.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["skenario", "perangkat", "n_segmen", "n_file", "acc_segmen", "acc_file", "far", "frr", "eer_ref", "threshold"])
    w.writerows(rows)

cross = [r for r in rows if r[0] == "Cross-device"]
if cross:
    lab = [LABEL[r[1]] for r in cross]
    x = np.arange(len(cross)); wd = 0.26
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - wd, [r[4] * 100 for r in cross], wd, label="Akurasi SVM (segmen)")
    ax.bar(x, [r[6] * 100 for r in cross], wd, color="r", label="FAR @ threshold terkunci")
    ax.bar(x + wd, [r[7] * 100 for r in cross], wd, color="b", label="FRR @ threshold terkunci")
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("%"); ax.legend(fontsize=8)
    ax.set_title("Pengaruh perbedaan mic (enrollment mic proper)"); ax.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig(FIG_DIR / f"device_metrics{SUF}.png", dpi=200); plt.close()

plt.figure(figsize=(6.5, 4.5))
for name, (g, i) in curves.items():
    ts = np.linspace(-0.8, 1.0, 300)
    p = plt.plot(ts, [np.mean(g < t) * 100 for t in ts], label=f"FRR {name}")
    plt.plot(ts, [np.mean(i >= t) * 100 for t in ts], "--", color=p[0].get_color())
plt.axvline(th, color="g", ls=":", label=f"threshold {th:.2f}")
plt.xlabel("Threshold"); plt.ylabel("Error (%)"); plt.legend(fontsize=6)
plt.title("FAR (putus-putus) dan FRR per perangkat"); plt.tight_layout()
plt.savefig(FIG_DIR / f"device_curves{SUF}.png", dpi=200); plt.close()
print(f"\nTersimpan: results/tables/device_results{SUF}.csv + 2 gambar di results/figures/ (akhiran {SUF or 'tanpa'})")
