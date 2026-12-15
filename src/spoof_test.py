# Uji suara tiruan (AI voice cloning) pada sistem verifikasi MFCC + cosine, mic proper.
# Pipeline SAMA dengan train_eval.py / experiments.py:
#   load_clean -> segments -> mfcc_stats -> StandardScaler (fit enrollment take 1+2)
#   -> skor cosine ke template pembicara -> threshold TERKUNCI dari threshold_PRO.json.
# Threshold TIDAK dihitung ulang.
#
# Taruh file tiruan di data/spoof/ dengan nama SPKxx_apasaja.wav (SPKxx = pembicara yang ditiru).
# Prasyarat: build_dataset.py PRO dan train_eval.py sudah pernah dijalankan.
# Jalankan dari folder biometrik_suara:  python src/spoof_test.py
import csv, json, re, sys
from collections import Counter
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from config import SPOOF_DIR, TAB_DIR
from preprocess import load_clean, segments
from features import mfcc_stats
from train_eval import templates, trials, far_frr, _unit

DEV = "PRO"

# ---------- 1. muat model persis seperti experiments.py ----------
th = json.load(open(TAB_DIR / f"threshold_{DEV}.json"))["threshold"]
d = np.load(TAB_DIR / f"features_{DEV}.npz")
X, spk, take = d["X"], d["spk"], d["take"]
tr, te = take <= 2, take == 3
sc = StandardScaler().fit(X[tr])
Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
ids, T = templates(Xtr, spk[tr])
svm = SVC(kernel="rbf", C=10, gamma="scale").fit(Xtr, spk[tr])
gen, imp = trials(Xte, spk[te], ids, T)
far0, frr0 = far_frr(gen, imp, th)

# ---------- 2. pemeriksaan: harus cocok dengan baseline_PRO.csv ----------
with open(TAB_DIR / f"baseline_{DEV}.csv") as fh:
    base = next(csv.DictReader(fh))
ok = (abs(far0 - float(base["far_test"])) < 1e-6 and abs(frr0 - float(base["frr_test"])) < 1e-6
      and abs(th - float(base["threshold_val"])) < 1e-6)
print(f"Threshold terkunci: {th:.3f}")
print(f"Pemeriksaan baseline: FAR {far0*100:.2f}% / FRR {frr0*100:.2f}% "
      f"(baseline_PRO.csv: {float(base['far_test'])*100:.2f}% / {float(base['frr_test'])*100:.2f}%)")
if not ok:
    sys.exit("TIDAK COCOK dengan baseline_PRO.csv. Jangan pakai hasil uji ini. "
             "Jalankan ulang build_dataset.py PRO dan train_eval.py, lalu coba lagi.")
print("Cocok. Pipeline sama dengan baseline.\n")

# ---------- 3. skor tiap file tiruan ----------
pat = re.compile(r"SPK(\d+)_.*\.wav$", re.IGNORECASE)
files = sorted(f for f in SPOOF_DIR.glob("*.wav") if pat.match(f.name))
if not files:
    sys.exit(f"Tidak ada file SPKxx_*.wav di {SPOOF_DIR}")

rows, all_seg_scores = [], []
for f in files:
    target = int(pat.match(f.name).group(1))
    if target not in ids:
        print(f"LEWATI {f.name}: SPK{target:02d} tidak punya template."); continue
    y = load_clean(f)
    segs = segments(y)
    if not segs:
        print(f"LEWATI {f.name}: tidak ada segmen (terlalu pendek)."); continue
    Xs = sc.transform(np.array([mfcc_stats(s) for s in segs]))
    k = int(np.where(ids == target)[0][0])
    score = (_unit(Xs) @ _unit(T[k:k + 1]).T).ravel()          # cosine ke template target
    pred = svm.predict(Xs)
    vote = Counter(pred).most_common(1)[0][0]
    all_seg_scores.append((target, score))
    rows.append(dict(file=f.name, target=target, n_seg=len(score),
                     score_mean=float(score.mean()), score_median=float(np.median(score)),
                     score_min=float(score.min()), score_max=float(score.max()),
                     seg_accepted=int((score >= th).sum()),
                     file_accepted=bool(np.median(score) >= th),
                     svm_vote=int(vote), svm_vote_is_target=bool(vote == target),
                     svm_seg_target=int((pred == target).sum())))

# ---------- 4. pembanding: skor asli (take 3) pembicara yang ditiru ----------
spk_te = spk[te]
S = _unit(Xte) @ _unit(T).T
print("Skor cosine (pembanding take 3 asli):")
summary = []
for target in sorted({r["target"] for r in rows}):
    k = int(np.where(ids == target)[0][0])
    g_t = S[spk_te == target, k]                 # take 3 asli pembicara itu vs templatenya
    i_t = S[spk_te != target, k]                 # pembicara lain vs template itu
    sp = np.concatenate([s for t, s in all_seg_scores if t == target])
    apcer = float(np.mean(sp >= th))             # segmen tiruan yang diterima
    bpcer_all = frr0                              # genuine semua pembicara ditolak (baseline)
    bpcer_tgt = float(np.mean(g_t < th))         # genuine pembicara target ditolak
    acer = (apcer + bpcer_all) / 2
    fr = [r for r in rows if r["target"] == target]
    print(f"  SPK{target:02d}: asli take 3 median {np.median(g_t):.3f} (n={len(g_t)}) | "
          f"impostor ke template median {np.median(i_t):.3f} | tiruan median {np.median(sp):.3f} "
          f"(min {sp.min():.3f}, maks {sp.max():.3f}, n={len(sp)} segmen)")
    summary.append(dict(target=target, n_file=len(fr), n_seg=len(sp),
                        threshold=th, apcer_seg=apcer, bpcer_all=bpcer_all,
                        bpcer_target=bpcer_tgt, acer=acer,
                        file_accepted=sum(r["file_accepted"] for r in fr),
                        svm_vote_target=sum(r["svm_vote_is_target"] for r in fr),
                        median_fake=float(np.median(sp)), median_genuine=float(np.median(g_t)),
                        median_impostor=float(np.median(i_t))))

# ---------- 5. tampilan dan simpan ----------
print(f"\n{'file':22} {'seg':>3} {'median':>7} {'min':>7} {'maks':>7} {'seg diterima':>12} {'file':>8} {'SVM tebak':>10}")
for r in rows:
    print(f"{r['file']:22} {r['n_seg']:3d} {r['score_median']:7.3f} {r['score_min']:7.3f} {r['score_max']:7.3f} "
          f"{r['seg_accepted']:>6d}/{r['n_seg']:<5d} {'DITERIMA' if r['file_accepted'] else 'ditolak':>8} "
          f"SPK{r['svm_vote']:02d}{'*' if r['svm_vote_is_target'] else ' '}")
print("(* = SVM mengidentifikasi tiruan sebagai pembicara yang ditiru)\n")
for s in summary:
    print(f"SPK{s['target']:02d} | threshold {s['threshold']:.3f} | "
          f"APCER (segmen) {s['apcer_seg']*100:.1f}% | BPCER {s['bpcer_all']*100:.2f}% "
          f"(target saja {s['bpcer_target']*100:.1f}%) | ACER {s['acer']*100:.2f}% | "
          f"file diterima {s['file_accepted']}/{s['n_file']} | SVM tebak target {s['svm_vote_target']}/{s['n_file']}")
print("ACER = (APCER + BPCER) / 2. APCER dari segmen tiruan, BPCER = FRR genuine semua pembicara (take 3).")

TAB_DIR.mkdir(parents=True, exist_ok=True)
with open(TAB_DIR / f"spoof_{DEV}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(TAB_DIR / f"spoof_{DEV}_summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
print(f"\nTersimpan: results/tables/spoof_{DEV}.csv dan spoof_{DEV}_summary.csv")
