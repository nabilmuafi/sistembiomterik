# Ukur noise latar rekaman asli tiap perangkat (PRO, HP, LAP), tanpa normalisasi.
# Hasilnya: "SNR ekuivalen" per file, yang bisa dibandingkan dengan level SNR di uji noise buatan (40 ... 0 dB).
#
# Cara kerja per file (16 kHz mono, sama dengan pipeline, tetapi TANPA normalisasi puncak):
#   - bagian suara = hasil buang hening yang sama dengan load_clean (TOP_DB); daya rata-rata = Ps
#     (persis cara add_awgn menghitung daya sinyal)
#   - noise latar = daya rata-rata 10% frame (25 ms) paling pelan di rekaman = Pn
#   - SNR ekuivalen = 10 log10(Ps / Pn)
# Noise diukur pada pita 0-8 kHz (16 kHz), yaitu yang dilihat pipeline, bukan seluruh pita rekaman asli.
# Batasan: Pn adalah perkiraan. 10% frame terpelan bisa berisi sisa napas/ekor suara, jadi noise
# cenderung sedikit terlalu tinggi (SNR terlalu rendah). Noise asli juga berwarna (tidak putih seperti AWGN).
# Jalankan: python src/measure_noise.py
#           python src/measure_noise.py --exclude 17,18,19,20   (keluarkan pembicara tertentu; hasil berakhiran _excl)
import csv, re, sys
import numpy as np, librosa, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from config import CLEAN_DIR, TAB_DIR, FIG_DIR, SR, TOP_DB, DEVICES

EX = [int(v) for v in sys.argv[sys.argv.index("--exclude") + 1].split(",")] if "--exclude" in sys.argv else []
SUF = "_excl" if EX else ""
FRAME, HOP, QUIET = 400, 160, 0.10      # 25 ms, 10 ms, 10% frame terpelan
EPS = 1e-12
db = lambda p: 10 * np.log10(max(p, EPS))

def measure(path):
    y, _ = librosa.load(path, sr=SR, mono=True)         # tanpa normalisasi
    iv = librosa.effects.split(y, top_db=TOP_DB)
    ys = np.concatenate([y[s:e] for s, e in iv]) if len(iv) else y
    ps = float(np.mean(ys ** 2))
    fr = sliding_window_view(y, FRAME)[::HOP]
    fp = np.mean(fr ** 2, axis=1)
    n = max(1, int(len(fp) * QUIET))
    pn = float(np.mean(np.sort(fp)[:n]))
    return db(ps), db(pn), db(ps) - db(pn)

FIG_DIR.mkdir(parents=True, exist_ok=True)
rows, per_dev = [], {}
for dev in DEVICES:
    files = sorted((CLEAN_DIR / dev).glob(f"SPK*_T?_{dev}.wav"))
    if not files:
        print(f"{dev}: tidak ada file SPKxx_Tx_{dev}.wav, dilewati"); continue
    for f in files:
        m = re.match(rf"SPK(\d+)_T(\d)_{dev}\.wav$", f.name)
        if int(m.group(1)) in EX:
            continue
        sp_db, nz_db, snr = measure(f)
        rows.append([dev, int(m.group(1)), int(m.group(2)), sp_db, nz_db, snr])
        per_dev.setdefault(dev, []).append(snr)

with open(TAB_DIR / f"noise_floor_files{SUF}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["perangkat", "spk", "take", "suara_dBFS", "noise_dBFS", "snr_ekuivalen_dB"])
    w.writerows(rows)

print("Noise latar per perangkat (n = jumlah file)" + (f" | pembicara dikeluarkan: {EX}" if EX else ""))
print(f"{'perangkat':9s} | {'n':>3s} | {'noise dBFS (median)':>19s} | {'suara dBFS (median)':>19s} | "
      f"{'SNR ekuivalen dB: median':>24s} | {'min':>6s} | {'maks':>6s}")
summary = []
for dev, snrs in per_dev.items():
    sel = [r for r in rows if r[0] == dev]
    nz = np.median([r[4] for r in sel]); sp = np.median([r[3] for r in sel])
    summary.append([dev, len(snrs), nz, sp, np.median(snrs), min(snrs), max(snrs)])
    print(f"{dev:9s} | {len(snrs):3d} | {nz:19.1f} | {sp:19.1f} | {np.median(snrs):24.1f} | {min(snrs):6.1f} | {max(snrs):6.1f}")
with open(TAB_DIR / f"noise_floor_summary{SUF}.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["perangkat", "n_file", "noise_dBFS_median", "suara_dBFS_median",
                                    "snr_ekuivalen_median", "snr_min", "snr_maks"])
    w.writerows(summary)

fig, ax = plt.subplots(figsize=(6.5, 4.2))
devs = list(per_dev)
ax.boxplot([per_dev[d] for d in devs], showfliers=True)
ax.set_xticklabels(devs)
for lv in (40, 35, 30, 25, 20):
    ax.axhline(lv, color="gray", ls=":", lw=.8)
    ax.text(len(devs) + .45, lv, f"{lv}", fontsize=7, va="center", color="gray")
ax.set_ylabel("SNR ekuivalen (dB)")
ax.set_title("Noise latar rekaman asli per perangkat\n(garis putus-putus = level SNR uji noise buatan)", fontsize=9)
ax.grid(alpha=.3, axis="y"); plt.tight_layout()
plt.savefig(FIG_DIR / f"noise_floor_snr{SUF}.png", dpi=200); plt.close()
print(f"\nTersimpan: results/tables/noise_floor_files{SUF}.csv, noise_floor_summary{SUF}.csv, results/figures/noise_floor_snr{SUF}.png")
