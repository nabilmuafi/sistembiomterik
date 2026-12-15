# Rename data/clean/PRO dari format Cubase ke SPKxx_Tx_PRO.wav
# Jalankan dari folder biometrik_suara:
#   python src/rename_files.py            (dry run, tidak mengubah apa pun)
#   python src/rename_files.py --apply    (rename + tulis mapping)
import re, csv, sys
from pathlib import Path
import soundfile as sf
from config import CLEAN_DIR, PRIVATE_DIR, EXPECTED_SPEAKERS, EXPECTED_TAKES

APPLY = "--apply" in sys.argv
DEV = "PRO"
folder = CLEAN_DIR / DEV
pat = re.compile(r"PRO - (\d+) - Audio - (.+?)(\d)\.wav$", re.I)

people, skipped = {}, []
for f in sorted(folder.glob("*.wav")):
    m = pat.match(f.name)
    if not m:
        skipped.append(f.name); continue
    num, name, take = int(m.group(1)), m.group(2).strip().lower(), int(m.group(3))
    p = people.setdefault(name, {"first": num, "takes": {}})
    p["first"] = min(p["first"], num)
    if take in p["takes"]:
        print("DUPLIKAT take:", f.name)
    p["takes"][take] = f

order = sorted(people, key=lambda n: people[n]["first"])
problems = []
for n in order:
    if set(people[n]["takes"]) != set(range(1, EXPECTED_TAKES + 1)):
        problems.append((n, sorted(people[n]["takes"])))

print(f"Pembicara: {len(order)} (target {EXPECTED_SPEAKERS}) | file cocok: "
      f"{sum(len(people[n]['takes']) for n in order)}")
print("Tidak lengkap:", problems or "-")
print("Dilewati (nama tidak cocok / sudah di-rename):", skipped or "-")

durs, fmt_issue = [], []
for n in order:
    for t, f in people[n]["takes"].items():
        i = sf.info(str(f)); durs.append(i.duration)
        if (i.samplerate, i.channels, i.subtype) != (48000, 1, "PCM_24"):
            fmt_issue.append((f.name, i.samplerate, i.channels, i.subtype))
if durs:
    print(f"Durasi: min {min(durs):.1f}s | maks {max(durs):.1f}s | rata-rata {sum(durs)/len(durs):.1f}s")
print("Format di luar 48kHz/mono/24-bit:", fmt_issue or "-")

if problems or len(order) != EXPECTED_SPEAKERS:
    print("\nADA MASALAH, perbaiki dulu sebelum --apply."); sys.exit(1)

plan = []
for k, n in enumerate(order, 1):
    for t, f in sorted(people[n]["takes"].items()):
        plan.append((f"SPK{k:02d}", n, f, folder / f"SPK{k:02d}_T{t}_{DEV}.wav"))

print("\nContoh rencana:")
for spk, n, src, dst in plan[:4]:
    print(" ", src.name, "->", dst.name)

if APPLY:
    PRIVATE_DIR.mkdir(exist_ok=True)
    for spk, n, src, dst in plan:
        src.rename(dst)
    with open(PRIVATE_DIR / "mapping_private.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["spk_id", "nama_asli"])
        for k, n in enumerate(order, 1): w.writerow([f"SPK{k:02d}", n])
    print(f"\nSelesai: {len(plan)} file di-rename. Mapping -> private/mapping_private.csv")
else:
    print("\nDry run. Tambah --apply untuk menjalankan.")