import re, sys, numpy as np
from config import CLEAN_DIR, TAB_DIR, SR
from preprocess import load_clean, segments
from features import mfcc_stats

dev = sys.argv[1] if len(sys.argv) > 1 else "PRO"
pat = re.compile(rf"SPK(\d+)_T(\d)_{dev}\.wav$")
X, spk, take, name, dur = [], [], [], [], []

for f in sorted((CLEAN_DIR / dev).glob("*.wav")):
    m = pat.match(f.name)
    if not m:
        continue
    y = load_clean(f)
    dur.append(len(y) / SR)
    for k, s in enumerate(segments(y)):
        X.append(mfcc_stats(s)); spk.append(int(m.group(1)))
        take.append(int(m.group(2))); name.append(f"{f.stem}_seg{k}")

X, spk, take = np.array(X), np.array(spk), np.array(take)
TAB_DIR.mkdir(parents=True, exist_ok=True)
np.savez(TAB_DIR / f"features_{dev}.npz", X=X, spk=spk, take=take, name=np.array(name))

print(f"Perangkat {dev} | file dibaca: {len(dur)} | segmen: {len(X)} | dimensi: {X.shape[1]}")
print(f"Durasi suara setelah buang hening: min {min(dur):.1f}s | rata-rata {np.mean(dur):.1f}s | maks {max(dur):.1f}s")
for t in (1, 2, 3):
    print(f"  take {t}: {np.sum(take == t)} segmen")
print("Segmen per pembicara (min/maks):",
      min(np.sum(spk == s) for s in set(spk)), "/", max(np.sum(spk == s) for s in set(spk)))
