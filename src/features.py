import numpy as np, librosa
from config import SR, N_MFCC

def mfcc_stats(y):
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=512,
                             hop_length=160, n_mels=40)
    d1 = librosa.feature.delta(m)
    d2 = librosa.feature.delta(m, order=2)
    F = np.vstack([m, d1, d2])                                # 39 x frame
    return np.concatenate([F.mean(axis=1), F.std(axis=1)])    # 78 dimensi
