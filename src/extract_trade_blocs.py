from pathlib import Path
from bs4 import BeautifulSoup
import pandas as pd

HTML_DIR = Path("data/bronze/wikipedia")

OUTPUT_DIR = Path("data/silver/trade_blocs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for bloc in ["eac", "comesa", "afcfta"]:

    file = HTML_DIR / f"{bloc}.html"

    soup = BeautifulSoup(
    file.read_text(encoding="utf-8"),
    "html.parser"
    )

    table = soup.find_all("table")[2]

    rows = []

    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])

        row = [
            cell.get_text(" ", strip=True)
            for cell in cells
        ]

        if row:
            rows.append(row)

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_DIR / f"{bloc}_raw.csv",
        index=False,
        header=False
    )

    print(f"\n{bloc.upper()}")
    print(df.to_string(index=False))
    print(f"Extracted {len(df)} rows")

print("\nTRADE BLOC EXTRACTION COMPLETED")