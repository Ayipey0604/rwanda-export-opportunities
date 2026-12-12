from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Start Spark
spark = (
    SparkSession.builder
    .appName("Calculate RCA")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Locate BACI trade files
files = sorted(Path("data").rglob("BACI*.csv"))

if not files:
    raise FileNotFoundError("No BACI CSV files found.")

print("BACI files found:", len(files))

# Read trade data
trade = spark.read.csv(
    [str(file) for file in files],
    header=True,
    inferSchema=True
)

# Select required variables
trade = trade.select(
    F.col("t").cast("int").alias("year"),
    F.col("i").cast("int").alias("country_code"),
    F.col("k").cast("string").alias("product_code"),
    F.col("v").cast("double").alias("export_value")
)

# Remove invalid observations
trade = trade.dropna().filter(
    F.col("export_value") > 0
)

# Total exports by country and product
country_product = trade.groupBy(
    "year", "country_code", "product_code"
).agg(
    F.sum("export_value").alias("x_cp")
)

# Total exports by country
country_total = country_product.groupBy(
    "year", "country_code"
).agg(
    F.sum("x_cp").alias("x_c")
)

# Total world exports by product
product_total = country_product.groupBy(
    "year", "product_code"
).agg(
    F.sum("x_cp").alias("x_p")
)

# Total world exports
world_total = country_product.groupBy(
    "year"
).agg(
    F.sum("x_cp").alias("x_w")
)

# Combine the datasets
rca = (
    country_product
    .join(country_total, ["year", "country_code"])
    .join(product_total, ["year", "product_code"])
    .join(world_total, ["year"])
)

# Calculate Revealed Comparative Advantage
rca = rca.withColumn(
    "rca",
    (F.col("x_cp") / F.col("x_c")) /
    (F.col("x_p") / F.col("x_w"))
)

# Binary comparative advantage indicator
rca = rca.withColumn(
    "m_cp",
    F.when(F.col("rca") >= 1, 1).otherwise(0)
)

rca = rca.withColumn(
    "product_code",
    F.lpad(F.col("product_code"), 6, "0")
)


# Save results
output = "data/silver/rca"

rca.write.mode("overwrite").parquet(output)

# Display Rwanda's results
print("\nRWANDA RCA RESULTS")

rca.filter(
    F.col("country_code") == 646
).orderBy(
    F.desc("year"),
    F.desc("rca")
).show(20, truncate=False)

print("\nOutput:", output)
print("\nRCA CALCULATION COMPLETED")

spark.stop()