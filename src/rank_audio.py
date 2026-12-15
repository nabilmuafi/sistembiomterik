import sys, glob, os, numpy as np, librosa

def analyze(path):
    y, sr = librosa.load(path, sr=16000, mono=True)
    fr = librosa.util.frame(y, frame_length=400, hop_length=160)
    rms = np.sqrt((fr**2).mean(axis=0)) + 1e-10
    db = 20*np.log10(rms)
    noise = np.percentile(db, 10)          # level frame paling sepi
    speech = np.percentile(db, 90)         # level frame paling keras
    snr = speech - noise
    clip = float((np.abs(y) > 0.99).mean())
    dur_speech = float((db > noise + 15).sum() * 0.01)  # detik frame bersuara
    return dict(file=os.path.basename(path), snr=snr, noise_db=noise,
                clip=clip, speech_s=dur_speech)

folder = sys.argv[1]
files = [f for f in glob.glob(os.path.join(folder, "**", "*.wav"), recursive=True)
         if "take3" not in f.lower()]
rows = [analyze(f) for f in files]
for r in rows:
    r["score"] = r["snr"] - 200*r["clip"] + 0.2*min(r["speech_s"], 60)
rows.sort(key=lambda r: -r["score"])
print(f"{'file':40} {'SNR':>6} {'noise':>7} {'clip%':>6} {'speech_s':>8}")
for r in rows[:15]:
    print(f"{r['file']:40} {r['snr']:6.1f} {r['noise_db']:7.1f} {r['clip']*100:6.2f} {r['speech_s']:8.1f}")