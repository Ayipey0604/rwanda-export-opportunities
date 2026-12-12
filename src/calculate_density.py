from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Start Spark
spark = (
SparkSession.builder
.appName("Calculate Product Density")
.master("local[2]")
.config("spark.sql.shuffle.partitions", "200")
.config("spark.sql.adaptive.enabled", "true")
.getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Rwanda country code
RWANDA = 646

# Load datasets
rca = spark.read.parquet("data/silver/rca")

proximity = spark.read.parquet(
"data/silver/product_proximity"
)

# Select analysis year
year = proximity.agg(F.max("year")).first()[0]

print("Analysis year:", year)

proximity = proximity.filter(F.col("year") == year)

# Include both directions of product proximity
pairs = proximity.select(
"product_i", "product_j", "proximity"
)

reverse_pairs = pairs.select(
F.col("product_j").alias("product_i"),
F.col("product_i").alias("product_j"),
"proximity"
)

proximity = (
pairs.unionByName(reverse_pairs)
.dropDuplicates(["product_i", "product_j"])
)

# Rwanda's RCA
rwanda = (
rca.filter(
(F.col("country_code") == RWANDA) &
(F.col("year") == year)
)
.select("product_code", "rca", "m_cp")
)

# Rwanda's competitive products
competitive = (
rwanda.filter(F.col("rca") >= 1)
.select(
F.col("product_code").alias("product_j")
)
.withColumn("competitive", F.lit(1))
)

# Attach Rwanda's competitive products
weighted = proximity.join(
F.broadcast(competitive),
"product_j",
"left"
)

weighted = weighted.fillna(
0, subset=["competitive"]
)

# Calculate numerator and denominator
density = weighted.groupBy("product_i").agg(
F.sum(
F.col("proximity") * F.col("competitive")
).alias("numerator"),

F.sum("proximity").alias("denominator")
)

# Calculate product density
density = density.withColumn(
"density",
F.when(
F.col("denominator") > 0,
F.col("numerator") / F.col("denominator")
)
)

density = density.withColumnRenamed(
"product_i", "product_code"
)

# Include Rwanda's existing RCA
density = density.join(
rwanda,
"product_code",
"left"
)

density = density.fillna(
0, subset=["rca", "m_cp"]
)

# Identify potential new export products
density = density.withColumn(
"potential_export",
F.when(F.col("rca") < 1, 1).otherwise(0)
)

density = (
density
.withColumn("year", F.lit(year))
.withColumn("country_code", F.lit(RWANDA))
)

# Save results
output = "data/silver/product_density"

density.write.mode("overwrite").parquet(output)

# Display potential export opportunities
print("\nRWANDA POTENTIAL EXPORT PRODUCTS")

(
spark.read.parquet(output)
.filter(F.col("potential_export") == 1)
.orderBy(F.desc("density"))
.show(20, truncate=False)
)

print("\nOutput:", output)
print("\nPRODUCT DENSITY COMPLETED")

spark.stop()