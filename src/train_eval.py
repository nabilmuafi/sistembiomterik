import csv, json
from collections import Counter
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score
from config import TAB_DIR, FIG_DIR

def _unit(A): return A / np.linalg.norm(A, axis=1, keepdims=True)

def templates(Xs, spk):
    ids = np.unique(spk)
    return ids, np.array([Xs[spk == s].mean(axis=0) for s in ids])

def trials(Xs, spk, ids, T):
    S = _unit(Xs) @ _unit(T).T
    own = np.searchsorted(ids, spk)
    mask = np.ones_like(S, dtype=bool); mask[np.arange(len(spk)), own] = False
    return S[np.arange(len(spk)), own], S[mask]     # genuine, impostor

def far_frr(gen, imp, th): return float(np.mean(imp >= th)), float(np.mean(gen < th))

def eer(gen, imp):
    best = None
    for t in np.unique(np.concatenate([gen, imp])):
        far, frr = far_frr(gen, imp, t)
        if best is None or abs(far - frr) < best[0]:
            best = (abs(far - frr), t, far, frr)
    return (best[2] + best[3]) / 2, float(best[1])

def pick_threshold(X, spk, take):
    a, v = take == 1, take == 2
    sc = StandardScaler().fit(X[a])
    ids, T = templates(sc.transform(X[a]), spk[a])
    g, i = trials(sc.transform(X[v]), spk[v], ids, T)
    return eer(g, i)                                # (EER validasi, threshold)

if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(TAB_DIR / "features_PRO.npz")
    X, spk, take, name = d["X"], d["spk"], d["take"], d["name"]
    tr, te = take <= 2, take == 3

    eer_val, th = pick_threshold(X, spk, take)

    sc = StandardScaler().fit(X[tr])
    Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
    ids, T = templates(Xtr, spk[tr])
    gen, imp = trials(Xte, spk[te], ids, T)
    far, frr = far_frr(gen, imp, th)
    eer_te, th_te = eer(gen, imp)

    svm = SVC(kernel="rbf", C=10, gamma="scale").fit(Xtr, spk[tr])
    pred = svm.predict(Xte)
    acc_seg = accuracy_score(spk[te], pred)
    files = np.array([n.rsplit("_seg", 1)[0] for n in name])[te]
    ft, fp = [], []
    for f in np.unique(files):
        m = files == f
        ft.append(spk[te][m][0]); fp.append(Counter(pred[m]).most_common(1)[0][0])
    acc_file = accuracy_score(ft, fp)

    print(f"Enrollment: {tr.sum()} segmen | Uji: {te.sum()} segmen | "
          f"genuine {len(gen)} | impostor {len(imp)}")
    print(f"Threshold dari validasi: {th:.3f} (EER validasi {eer_val*100:.2f}%)")
    print(f"Test @ threshold terkunci -> FAR {far*100:.2f}% | FRR {frr*100:.2f}%")
    print(f"Test EER (referensi saja): {eer_te*100:.2f}% pada threshold {th_te:.3f}")
    print(f"SVM akurasi: per segmen {acc_seg*100:.1f}% | per file (voting) {acc_file*100:.1f}%")

    ts = np.linspace(min(gen.min(), imp.min()), max(gen.max(), imp.max()), 400)
    plt.figure(figsize=(6, 4))
    plt.plot(ts, [np.mean(imp >= t) * 100 for t in ts], "r", label="FAR")
    plt.plot(ts, [np.mean(gen < t) * 100 for t in ts], "b", label="FRR")
    plt.axvline(th, color="g", ls="--", label=f"threshold validasi {th:.2f}")
    plt.xlabel("Threshold"); plt.ylabel("Error (%)"); plt.legend()
    plt.title("FAR-FRR, mic proper, kondisi bersih"); plt.tight_layout()
    plt.savefig(FIG_DIR / "far_frr_PRO_clean.png", dpi=200); plt.close()

    cm = confusion_matrix(spk[te], pred, labels=ids)
    fig, ax = plt.subplots(figsize=(7.5, 6.5)); im = ax.imshow(cm, cmap="Blues")
    lab = [f"{s:02d}" for s in ids]
    ax.set_xticks(range(len(ids))); ax.set_xticklabels(lab, fontsize=7)
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(lab, fontsize=7)
    ax.set_xlabel("Prediksi (SPK)"); ax.set_ylabel("Sebenarnya (SPK)")
    fig.colorbar(im); plt.tight_layout()
    plt.savefig(FIG_DIR / "confusion_PRO_clean.png", dpi=200); plt.close()

    with open(TAB_DIR / "baseline_PRO.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["threshold_val", "eer_val", "far_test", "frr_test", "eer_test_ref",
                    "acc_segmen", "acc_file", "n_genuine", "n_impostor"])
        w.writerow([th, eer_val, far, frr, eer_te, acc_seg, acc_file, len(gen), len(imp)])
    json.dump({"threshold": th}, open(TAB_DIR / "threshold_PRO.json", "w"))
