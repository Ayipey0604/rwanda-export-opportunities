from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"

BACI_DIR = BRONZE_DIR / "baci"
WIKIPEDIA_DIR = BRONZE_DIR / "wikipedia"
REFERENCE_DIR = DATA_DIR / "reference"

PARQUET_DIR = SILVER_DIR / "baci_parquet"

OUTPUT_DIR = BASE_DIR / "outputs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
EVIDENCE_DIR = OUTPUT_DIR / "evidence"

TARGET_COUNTRY = "Rwanda"
TARGET_ISO3 = "RWA"

HS_LEVEL = 4
RCA_THRESHOLD = 1.0

TOP_PRODUCTS = 20
TOP_MARKETS = 3

TRADE_BLOCS = ["EAC", "COMESA", "AfCFTA"]

for folder in [
BACI_DIR,
WIKIPEDIA_DIR,
SILVER_DIR,
GOLD_DIR,
REFERENCE_DIR,
TABLES_DIR,
FIGURES_DIR,
EVIDENCE_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)