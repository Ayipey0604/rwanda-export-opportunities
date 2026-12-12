from pathlib import Path
import requests
import time

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data/bronze/wikipedia"

OUTPUT.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "AIMS-Rwanda-Group6-EducationalResearch/1.0"
}

def fetch_page(url, filename):
    response = requests.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    path = OUTPUT / filename
    path.write_text(response.text, encoding="utf-8")
    print("Saved:", path.name)
    time.sleep(2)
    return path
    
