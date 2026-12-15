import sys, glob, os, re, numpy as np, librosa
from collections import defaultdict

folder = sys.argv[1]
agg = defaultdict(lambda: dict(speech=0.0, peak=0.0, lvl=[], clip=0.0, n=0))
for f in glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True):
    m = re.match(r"(SPK\d+)_T([12])_", os.path.basename(f))   # hanya T1 dan T2
    if not m: continue
    y, sr = librosa.load(f, sr=16000, mono=True)
    fr = librosa.util.frame(y, frame_length=400, hop_length=160)
    db = 20*np.log10(np.sqrt((fr**2).mean(axis=0)) + 1e-10)
    voiced = db > -50                                  # frame yang ada suaranya
    a = agg[m.group(1)]
    a["speech"] += voiced.sum()*0.01
    a["peak"] = max(a["peak"], float(np.abs(y).max()))
    a["lvl"].append(np.median(db[voiced]) if voiced.any() else -99)
    a["clip"] += float((np.abs(y) > 0.99).mean()); a["n"] += 1

print(f"{'SPK':6} {'suara_s':>8} {'level_dB':>9} {'peak':>6} {'clip%':>6} {'file':>5}")
for spk, a in sorted(agg.items(), key=lambda kv: -kv[1]["speech"]):
    print(f"{spk:6} {a['speech']:8.1f} {np.mean(a['lvl']):9.1f} {a['peak']:6.2f} {a['clip']/a['n']*100:6.2f} {a['n']:5d}")