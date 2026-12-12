from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Create Spark session
spark = (
SparkSession.builder
.appName("Export Opportunity Recommender")
.master("local[2]")
.config("spark.sql.shuffle.partitions", "200")
.config("spark.sql.adaptive.enabled", "true")
.getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

RWANDA = 646

# Load product density and RCA
density = spark.read.parquet(
"data/silver/product_density_hs4"
)

# Load market opportunities
markets = spark.read.parquet(
"data/silver/market_opportunities_hs4"
)

# Select latest analysis year
year = density.agg(F.max("year")).first()[0]

print("Analysis year:", year)

# Select Rwanda's potential export products
products = density.filter(
(F.col("country_code") == RWANDA) &
(F.col("year") == year) &
(F.col("potential_export") == 1) &
(F.col("density") > 0)
).select(
F.col("product_code").alias("hs4"),
"density",
"rca",
"m_cp",
"potential_export",
"year"
)

# Select regional markets
markets = markets.filter(
(F.col("year") == year) &
(F.col("importer") != RWANDA) &
(F.col("remaining_market") > 0) &
(
(F.col("eac") == 1) |
(F.col("comesa") == 1) |
(F.col("afcfta") == 1)
)
)

# Combine products with potential markets
opportunities = products.join(
markets,
["hs4", "year"],
"inner"
)

# Check that opportunities exist
if opportunities.limit(1).count() == 0:
    spark.stop()
    raise ValueError("No matching export opportunities found.")

# Log transformation of market demand
opportunities = opportunities.withColumn(
"log_demand",
F.log1p("remaining_market")
)

# Calculate maximum values for normalization
stats = opportunities.agg(
F.max("density").alias("max_density"),
F.max("log_demand").alias("max_demand")
).first()

max_density = stats["max_density"]
max_demand = stats["max_demand"]

# Product feasibility score
opportunities = opportunities.withColumn(
"density_score",
F.col("density") / F.lit(max_density)
)

# Comparative advantage readiness score
opportunities = opportunities.withColumn(
"rca_score",
F.least(
F.lit(1.0),
F.greatest(
F.lit(0.0),
F.coalesce(F.col("rca"), F.lit(0.0))
)
)
)

# Market demand score
opportunities = opportunities.withColumn(
"demand_score",
F.col("log_demand") / F.lit(max_demand)
)

# Import growth score
# Growth is capped between -100% and 100%
# Missing growth receives a neutral score

opportunities = opportunities.withColumn(
"growth_score",
(
F.least(
F.lit(100.0),
F.greatest(
F.lit(-100.0),
F.coalesce(
F.col("import_growth"),
F.lit(0.0)
)
)
) + 100
) / 200
)

# Regional trade preference score
opportunities = opportunities.withColumn(
"trade_bloc_score",
F.when(F.col("eac") == 1, 1.0)
.when(F.col("comesa") == 1, 0.8)
.when(F.col("afcfta") == 1, 0.6)
.otherwise(0.0)
)

# Final weighted opportunity score
opportunities = opportunities.withColumn(
"opportunity_score",
100 * (
0.35 * F.col("density_score") +
0.10 * F.col("rca_score") +
0.30 * F.col("demand_score") +
0.15 * F.col("growth_score") +
0.10 * F.col("trade_bloc_score")
)
)

# Classify export opportunities
opportunities = opportunities.withColumn(
"priority",
F.when(
F.col("opportunity_score") >= 75,
"High"
).when(
F.col("opportunity_score") >= 50,
"Medium"
).otherwise("Low")
)

# Select final output columns
results = opportunities.select(
"year",
"hs4",
"importer",
"market_name",
"market_iso3",
"rca",
"density",
"total_imports",
"previous_imports",
"import_growth",
"rwanda_exports",
"rwanda_market_share",
"remaining_market",
"main_supplier",
"eac",
"comesa",
"afcfta",
"density_score",
"rca_score",
"demand_score",
"growth_score",
"trade_bloc_score",
"opportunity_score",
"priority"
)

# Save full results
output = "data/gold/export_opportunities_hs4"

results.write.mode("overwrite").parquet(output)

# Load saved results
results = spark.read.parquet(output)

# Rank opportunities
ranked = results.orderBy(
F.desc("opportunity_score"),
F.asc("hs4"),
F.asc("importer")
)

# Display top 20 opportunities
print("\nTOP 20 EXPORT OPPORTUNITIES")

ranked.select(
"hs4",
"market_name",
F.round("rca", 4).alias("rca"),
F.round("density", 4).alias("density"),
F.round("total_imports", 2).alias("imports"),
F.round("import_growth", 2).alias("growth"),
F.round("opportunity_score", 2).alias("score"),
"priority"
).show(20, truncate=False)

# Export top 100 recommendations to CSV
Path("outputs").mkdir(
parents=True,
exist_ok=True
)

import csv

with open(
    "outputs/top_100_export_opportunities_hs4.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow(ranked.columns)
    writer.writerows(ranked.limit(100).collect())

print("\nTotal opportunities:", results.count())

print("\nOutput:", output)

print(
"CSV: outputs/top_100_export_opportunities_hs4.csv"
)

print("\nEXPORT OPPORTUNITY RANKING COMPLETED")

spark.stop()