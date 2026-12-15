# Cek kanal kiri/kanan file stereo: apakah kosong, atau berlawanan fase (jadi nol saat digabung ke mono)?
# Jalankan: python src/check_channels.py data\raw\LAP\Aina1.m4a data\raw\LAP\Jenny1.m4a ...
# Butuh ffmpeg di PATH. Tidak mengubah file apa pun.
import subprocess, sys
import numpy as np

def dbfs(x):
    return 10 * np.log10(max(float(np.mean(x ** 2)), 1e-12))

print(f"{'file':28s} | {'kiri dBFS':>9s} | {'kanan dBFS':>10s} | {'rata-rata (mono) dBFS':>21s} | {'selisih kiri-kanan dBFS':>23s}")
for p in sys.argv[1:]:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-f", "f32le", "-ac", "2", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    l, r = a[:, 0], a[:, 1]
    verdict = ""
    if dbfs(l) < -100 and dbfs(r) < -100:
        verdict = "KOSONG di dua kanal"
    elif dbfs((l + r) / 2) < dbfs(l) - 30 and dbfs(l) > -100:
        verdict = "BERLAWANAN FASE (kosong hanya saat digabung mono)"
    print(f"{p.split(chr(92))[-1].split('/')[-1]:28s} | {dbfs(l):9.1f} | {dbfs(r):10.1f} | {dbfs((l + r) / 2):21.1f} | {dbfs(l - r):23.1f}  {verdict}")
