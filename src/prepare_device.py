# Siapkan rekaman HP / laptop: cocokkan ke SPKxx_Tx, ubah ke WAV, simpan di data/clean/<DEV>.
# File di data/raw TIDAK diubah (hanya dibaca). Cek tabel pencocokan dulu, baru --apply.
#
#   python src/prepare_device.py HP           -> tulis private/match_HP.csv (dicocokkan lewat nama file + mapping_private.csv)
#   (buka CSV di Excel, cek / perbaiki kolom spk_id dan take, simpan)
#   python src/prepare_device.py HP --apply   -> convert/copy ke data/clean/HP + tulis results/tables/meta_HP.csv
#
# Letakkan file asli di data/raw/HP (atau data/raw/LAP). Asumsi: satu file = satu take satu orang.
# Format selain WAV (m4a, mp3, dst) dikonversi lewat ffmpeg, jadi ffmpeg harus ada di PATH.
import csv, difflib, re, shutil, subprocess, sys, wave
from pathlib import Path
from config import RAW_DIR, CLEAN_DIR, PRIVATE_DIR, TAB_DIR, DEVICES, EXPECTED_SPEAKERS, EXPECTED_TAKES

dev = sys.argv[1].upper() if len(sys.argv) > 1 else ""
if dev not in DEVICES or dev == "PRO":
    sys.exit("Pakai: python src/prepare_device.py HP|LAP [--apply]")
APPLY = "--apply" in sys.argv
ALLOW_MISSING = "--allow-missing" in sys.argv   # izinkan ada file yang sengaja dikeluarkan (hapus barisnya di CSV)
EXT = {".wav", ".m4a", ".mp3", ".aac", ".ogg", ".opus", ".flac", ".mp4", ".3gp", ".amr", ".wma"}
src_dir, dst_dir = RAW_DIR / dev, CLEAN_DIR / dev
match_csv = PRIVATE_DIR / f"match_{dev}.csv"

def natural(p):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

def info(path):
    """(sample_rate, channels, durasi_detik) atau None kalau tidak terbaca."""
    try:
        import soundfile as sf
        i = sf.info(str(path)); return i.samplerate, i.channels, i.duration
    except Exception:
        pass
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path)) as w:
                return w.getframerate(), w.getnchannels(), w.getnframes() / w.getframerate()
        except Exception:
            pass
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                              "-show_entries", "stream=sample_rate,channels:format=duration",
                              "-of", "default=nw=1:nk=1", str(path)],
                             capture_output=True, text=True, check=True).stdout.split()
        return int(out[0]), int(out[1]), float(out[2])
    except Exception:
        return None

files = sorted((f for f in src_dir.glob("*") if f.suffix.lower() in EXT), key=natural)
print(f"Perangkat {dev} | folder: {src_dir} | file audio: {len(files)} "
      f"(target {EXPECTED_SPEAKERS * EXPECTED_TAKES})")
if not files:
    sys.exit("Folder kosong. Taruh file asli di folder itu dulu.")

def read_mapping():
    f = PRIVATE_DIR / "mapping_private.csv"
    if not f.exists():
        return {}
    return {r["nama_asli"].strip().lower(): r["spk_id"].strip().upper()
            for r in csv.DictReader(open(f, encoding="utf-8-sig"))}

def guess(fname, mapping):
    """Nama file seperti 'Aina1.m4a' -> (SPK, take, catatan). Tidak ada tebakan urutan."""
    m = re.match(r"^(.*?)[\s_\-]*(\d)$", Path(fname).stem.strip())
    if not m or not mapping:
        return "", "", "nama/take tidak terbaca" if not m else "mapping_private.csv tidak ada"
    name, take = m.group(1).strip().lower(), int(m.group(2))
    if name in mapping:
        return mapping[name], take, ""
    close = difflib.get_close_matches(name, list(mapping), n=1, cutoff=0.75)
    if close:
        return mapping[close[0]], take, f"EJAAN BEDA: '{name}' dianggap '{close[0]}', CEK"
    return "", take, f"nama '{name}' tidak ada di mapping"

if not APPLY:
    PRIVATE_DIR.mkdir(exist_ok=True)
    mapping = read_mapping()
    flagged = 0
    with open(match_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["file_asli", "spk_id", "take", "catatan", "sr", "channel", "durasi_detik"])
        for f in files:
            spk, take, note = guess(f.name, mapping)
            i = info(f) or ("", "", "")
            if i[2] != "" and i[2] < 5:
                note = (note + "; " if note else "") + "DURASI PENDEK, cek"
            flagged += bool(note)
            w.writerow([f.name, spk, take, note, i[0], i[1], f"{i[2]:.1f}" if i[2] != "" else ""])
    print(f"Pencocokan ditulis ke {match_csv} (file asli tidak disentuh)")
    print("Pencocokan memakai NAMA di nama file + private/mapping_private.csv, bukan urutan file.")
    print(f"Baris yang perlu dicek (kolom catatan tidak kosong): {flagged}")
    print("Durasi jauh lebih panjang dari ~25 s berarti satu file berisi beberapa take: harus dipotong dulu.")
    sys.exit(0)

# --apply
if not match_csv.exists():
    sys.exit(f"{match_csv} belum ada. Jalankan tanpa --apply dulu.")
rows = list(csv.DictReader(open(match_csv, encoding="utf-8-sig")))
plan, seen, errs = [], set(), []
for r in rows:
    try:
        spk, take = r["spk_id"].strip().upper(), int(r["take"])
    except (ValueError, AttributeError, KeyError):
        errs.append(f"baris tanpa spk_id/take: {r.get('file_asli')}"); continue
    if not re.fullmatch(r"SPK\d{2}", spk) or not 1 <= take <= EXPECTED_TAKES:
        errs.append(f"nilai tidak valid: {r['file_asli']} -> {spk}, {take}"); continue
    if (spk, take) in seen:
        errs.append(f"duplikat: {spk} T{take}"); continue
    seen.add((spk, take))
    f = src_dir / r["file_asli"]
    if not f.exists():
        errs.append(f"file tidak ada: {f.name}"); continue
    plan.append((spk, take, f))
expected = {(f"SPK{s:02d}", t) for s in range(1, EXPECTED_SPEAKERS + 1) for t in range(1, EXPECTED_TAKES + 1)}
missing = sorted(expected - seen)
if missing and ALLOW_MISSING:
    print(f"PERINGATAN: {len(missing)} pasangan sengaja tidak dipakai: " + ", ".join(f"{s}_T{t}" for s, t in missing))
elif missing:
    errs.append(f"pasangan belum ada ({len(missing)}): " + ", ".join(f"{s}_T{t}" for s, t in missing[:10]))
if errs:
    print("ADA MASALAH, tidak ada file yang diubah:")
    for e in errs: print("  -", e)
    sys.exit(1)
if any(f.suffix.lower() != ".wav" for _, _, f in plan) and not shutil.which("ffmpeg"):
    sys.exit("ffmpeg tidak ditemukan di PATH, padahal ada file non-WAV.")

dst_dir.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)
meta = []
for spk, take, f in sorted(plan):
    dst = dst_dir / f"{spk}_T{take}_{dev}.wav"
    if f.suffix.lower() == ".wav":
        shutil.copy2(f, dst)
    else:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(f), "-ac", "1",
                        "-c:a", "pcm_s16le", str(dst)], check=True)
    i = info(dst)
    meta.append([dst.name, f.name, f.suffix.lower().lstrip("."), *((i[0], i[1], round(i[2], 2)) if i else ("", "", ""))])
with open(TAB_DIR / f"meta_{dev}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["file", "file_asli", "format_asli", "sr", "channel", "durasi_detik"])
    w.writerows(meta)
srs = sorted({m[3] for m in meta}); durs = [m[5] for m in meta if m[5] != ""]
print(f"Selesai: {len(meta)} file -> {dst_dir}")
print(f"Sample rate: {srs} | durasi min {min(durs):.1f}s, maks {max(durs):.1f}s, rata-rata {sum(durs)/len(durs):.1f}s")
print(f"Metadata (sr, channel, durasi) -> results/tables/meta_{dev}.csv, bisa ditempel ke Excel metadata")
print(f"Berikutnya: python src/build_dataset.py {dev}")
