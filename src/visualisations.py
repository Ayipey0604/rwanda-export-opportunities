from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# File paths
INPUT_FILE = Path(
"outputs/top_100_export_opportunities.csv"
)

OUTPUT_DIR = Path("outputs/figures")

OUTPUT_DIR.mkdir(
parents=True,
exist_ok=True
)

# Load recommendations
df = pd.read_csv(
INPUT_FILE,
dtype={"hs6": str, "product_code": str}
)

print("Records loaded:", len(df))
print("Columns:", df.columns.tolist())

# Identify product and score columns
product_col = next(
    c for c in ["hs6", "product_code"]
    if c in df.columns
)

score_col = next(
    c for c in [
        "opportunity_score",
        "export_opportunity_score",
        "final_score",
        "score"
    ]
    if c in df.columns
)

plt.style.use("ggplot")


# 1. Top 15 export opportunities
top = df.nlargest(15, score_col).copy()

top["label"] = (
top[product_col].astype(str)
+ " - "
+ top["market_name"]
)

top = top.sort_values(score_col)

plt.figure(figsize=(12, 8))

plt.barh(
top["label"],
top[score_col],
color="seagreen"
)

plt.xlabel("Opportunity Score")
plt.ylabel("Product and Market")
plt.title("Rwanda: Top 15 Export Opportunities")
plt.tight_layout()

plt.savefig(
OUTPUT_DIR / "top_15_opportunities.png",
dpi=300
)

plt.close()


# 2. Markets with the most recommendations
markets = (
df["market_name"]
.value_counts()
.head(10)
.sort_values()
)

plt.figure(figsize=(10, 6))

markets.plot(
kind="barh",
color="steelblue"
)

plt.xlabel("Number of Recommendations")
plt.ylabel("Destination Market")
plt.title("Top 10 Potential Export Markets")
plt.tight_layout()

plt.savefig(
OUTPUT_DIR / "top_export_markets.png",
dpi=300
)

plt.close()


# 3. Product density versus RCA
plt.figure(figsize=(10, 6))

scatter = plt.scatter(
df["rca"],
df["density"],
c=df[score_col],
cmap="viridis",
alpha=0.8
)

plt.colorbar(
scatter,
label="Opportunity Score"
)

plt.axvline(
x=1,
color="red",
linestyle="--",
label="RCA = 1"
)

plt.xlabel("Revealed Comparative Advantage")
plt.ylabel("Product Density")
plt.title("Product Density and Comparative Advantage")
plt.legend()
plt.tight_layout()

plt.savefig(
OUTPUT_DIR / "density_vs_rca.png",
dpi=300
)

plt.close()


# 4. Opportunity score distribution
plt.figure(figsize=(10, 6))

plt.hist(
df[score_col],
bins=15,
color="darkcyan",
edgecolor="black"
)

plt.xlabel("Opportunity Score")
plt.ylabel("Frequency")
plt.title("Distribution of Export Opportunity Scores")
plt.tight_layout()

plt.savefig(
OUTPUT_DIR / "score_distribution.png",
dpi=300
)

plt.close()


# 5. Priority distribution
priority = df["priority"].value_counts()

plt.figure(figsize=(8, 6))

priority.plot(
kind="bar",
color="seagreen",
edgecolor="black"
)

plt.xlabel("Priority Level")
plt.ylabel("Number of Opportunities")
plt.title("Export Opportunities by Priority")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
OUTPUT_DIR / "priority_distribution.png",
dpi=300
)

plt.close()


# 6. Product density versus opportunity score
plt.figure(figsize=(10, 6))

plt.scatter(
df["density"],
df[score_col],
color="royalblue",
alpha=0.7
)

plt.xlabel("Product Density")
plt.ylabel("Opportunity Score")
plt.title("Product Density and Export Opportunity Score")
plt.tight_layout()

plt.savefig(
OUTPUT_DIR / "density_vs_score.png",
dpi=300
)

plt.close()


print("\nGenerated figures:")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(file)

print("\nVISUALISATIONS COMPLETED")