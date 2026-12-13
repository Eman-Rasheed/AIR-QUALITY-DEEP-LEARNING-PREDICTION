"""One place for every setting used by the data code (and by the API later)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT / "data" / "raw" / "air_quality.csv.gz"      # copy of the Project 2 dataset
PROCESSED = ROOT / "data" / "processed"
CLEAN_PATH = PROCESSED / "air_quality_clean.csv.gz"
ARRAYS_PATH = PROCESSED / "arrays.npz"
SCALER_PATH = PROCESSED / "scaler.json"
REPORT_PATH = ROOT / "reports" / "data_quality.md"

CITIES = ["Islamabad", "Karachi", "Lahore", "Rawalpindi", "Sialkot"]   # order matters
POLLUTANTS = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
              "sulphur_dioxide", "ozone"]
TARGET = "target_pm2_5_next_1h"

TIME_FEATURES = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend"]
CITY_FEATURES = [f"city_{c}" for c in CITIES]
FEATURES = POLLUTANTS + TIME_FEATURES + CITY_FEATURES       # order matters

SEQUENCE_LENGTH = 24          # hours of history the LSTM sees
MAX_FILL_HOURS = 3            # longest gap filled from the previous reading

# Chronological split, decided by the time of the LAST hour in a window.
VAL_START = "2025-08-01 00:00:00"
TEST_START = "2026-01-25 13:00:00"   # exactly Project 2's test start, so results compare
