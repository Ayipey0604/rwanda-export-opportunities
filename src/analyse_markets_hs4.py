from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Create Spark session
spark = (
SparkSession.builder
.appName("Market Opportunity Analysis")
.master("local[2]")
.config("spark.sql.shuffle.partitions", "200")
.config("spark.sql.adaptive.enabled", "true")
.getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

RWANDA = 646

# Load BACI trade data
trade = spark.read.parquet(
"data/silver/baci_parquet"
)

# Load trade bloc membership
blocs = spark.read.csv(
"data/silver/trade_blocs/trade_bloc_membership.csv",
header=True,
inferSchema=True
)

# Select latest available year
year = trade.agg(F.max("year")).first()[0]

print("Analysis year:", year)

# Clean and select relevant trade records
trade = trade.filter(
(F.col("trade_value") > 0) &
(F.col("importer") != RWANDA) &
(F.col("year").isin(year, year - 1))
)

# Calculate total imports by market and product
imports = trade.groupBy(
"year", "importer", "hs4"
).agg(
F.sum("trade_value").alias("total_imports")
)

# Current year imports
current = imports.filter(
F.col("year") == year
)

# Previous year imports
previous = imports.filter(
F.col("year") == year - 1
).select(
"importer",
"hs4",
F.col("total_imports").alias("previous_imports")
)

# Calculate annual import growth
markets = current.join(
previous,
["importer", "hs4"],
"left"
)

markets = markets.withColumn(
"import_growth",
F.when(
F.col("previous_imports") > 0,
(
F.col("total_imports") -
F.col("previous_imports")
) / F.col("previous_imports") * 100
)
)

# Current year bilateral trade
bilateral = trade.filter(
F.col("year") == year
).groupBy(
"importer", "hs4", "exporter"
).agg(
F.sum("trade_value").alias("supplier_exports")
)

# Rwanda's existing exports
rwanda_exports = bilateral.filter(
F.col("exporter") == RWANDA
).select(
"importer",
"hs4",
F.col("supplier_exports").alias("rwanda_exports")
)

markets = markets.join(
rwanda_exports,
["importer", "hs4"],
"left"
).fillna(0, subset=["rwanda_exports"])

# Rwanda's market share (%)
markets = markets.withColumn(
"rwanda_market_share",
F.col("rwanda_exports") /
F.col("total_imports") * 100
)

# Imports supplied by other countries
markets = markets.withColumn(
"remaining_market",
F.col("total_imports") -
F.col("rwanda_exports")
)

# Identify leading supplier
supplier_window = Window.partitionBy(
"importer", "hs4"
).orderBy(
F.desc("supplier_exports"),
F.asc("exporter")
)

suppliers = bilateral.withColumn(
"rank",
F.row_number().over(supplier_window)
).filter(
F.col("rank") == 1
).select(
"importer",
"hs4",
F.col("exporter").alias("main_supplier"),
F.col("supplier_exports").alias(
"main_supplier_exports"
)
)

markets = markets.join(
suppliers,
["importer", "hs4"],
"left"
)

# Create trade bloc indicators
membership = blocs.groupBy(
"country_code"
).agg(
F.max(
F.when(
F.col("trade_bloc") == "EAC", 1
).otherwise(0)
).alias("eac"),

F.max(
F.when(
F.col("trade_bloc") == "COMESA", 1
).otherwise(0)
).alias("comesa"),

F.max(
F.when(
(F.col("trade_bloc") == "AFCFTA") &
(F.col("ratified") == "Yes"),
1
).otherwise(0)
).alias("afcfta")
)

membership = membership.withColumnRenamed(
"country_code", "importer"
)

markets = markets.join(
membership,
"importer",
"left"
).fillna(
0,
subset=["eac", "comesa", "afcfta"]
)

# Load country names
countries = spark.read.csv(
"data/reference/country_codes_V202601.csv",
header=True,
inferSchema=True
)

countries = countries.select(
F.col("country_code").alias("importer"),
F.col("country_name").alias("market_name"),
F.col("country_iso3").alias("market_iso3")
)

markets = markets.join(
countries,
"importer",
"left"
)

# Save results
output = "data/silver/market_opportunities_hs4"

markets.write.mode("overwrite").parquet(output)

# Display regional market opportunities
print("\nTOP REGIONAL MARKET OPPORTUNITIES")

results = spark.read.parquet(output)

results.filter(
(F.col("eac") == 1) |
(F.col("comesa") == 1) |
(F.col("afcfta") == 1)
).select(
"market_name",
"hs4",
"total_imports",
"import_growth",
"rwanda_exports",
"rwanda_market_share",
"eac",
"comesa",
"afcfta"
).orderBy(
F.desc("total_imports")
).show(20, truncate=False)

print("\nOutput:", output)
print("\nMARKET OPPORTUNITY ANALYSIS COMPLETED")

spark.stop()