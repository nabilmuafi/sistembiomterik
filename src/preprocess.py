import numpy as np, librosa
from config import SR, TOP_DB, SEG_SEC, MIN_SEG_SEC

def load_clean(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    iv = librosa.effects.split(y, top_db=TOP_DB)
    if len(iv) == 0:
        return y
    y = np.concatenate([y[s:e] for s, e in iv])
    pk = np.max(np.abs(y))
    return y / pk * 0.9 if pk > 0 else y

def segments(y, seg=SEG_SEC, min_seg=MIN_SEG_SEC):
    n = int(seg * SR)
    out = [y[i:i + n] for i in range(0, len(y), n)]
    return [s for s in out if len(s) >= int(min_seg * SR)]
