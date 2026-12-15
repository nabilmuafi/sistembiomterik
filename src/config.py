from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # folder biometrik_suara
RAW_DIR   = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
NOISE_DIR = ROOT / "data" / "noise"
SPOOF_DIR = ROOT / "data" / "spoof"
PRIVATE_DIR = ROOT / "private"
FIG_DIR   = ROOT / "results" / "figures"
TAB_DIR   = ROOT / "results" / "tables"

DEVICES = ["PRO", "HP", "LAP"]
EXPECTED_SPEAKERS = 20
EXPECTED_TAKES = 3

# parameter audio dan fitur
SR = 16000          # resample dari 48 kHz
N_MFCC = 13
TOP_DB = 30         # ambang keheningan (dB di bawah puncak)
SEG_SEC = 3.0       # panjang segmen
MIN_SEG_SEC = 1.5   # segmen sisa yang lebih pendek dibuang
