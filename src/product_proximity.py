from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel

# Start Spark with optimized settings
spark = (
SparkSession.builder
.appName("Product Proximity")
.master("local[2]")
.config("spark.sql.shuffle.partitions", "200")
.config("spark.sql.autoBroadcastJoinThreshold", "-1")
.config("spark.sql.adaptive.enabled", "true")
.getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Load RCA results
rca = spark.read.parquet("data/silver/rca")

# Latest available year
year = rca.agg(F.max("year")).first()[0]

print("Analysis year:", year)

# Competitive country-product combinations
m = (
rca.filter(
(F.col("year") == year) &
(F.col("rca") >= 1)
)
.select("country_code", "product_code")
.distinct()
.persist(StorageLevel.DISK_ONLY)
)

print("Competitive records:", m.count())

# Product ubiquity
ubiquity = m.groupBy("product_code").agg(
F.count("*").alias("ubiquity")
)

# Generate each unordered product pair once
pairs = (
m.alias("a")
.join(m.alias("b"), "country_code")
.filter(
F.col("a.product_code") <
F.col("b.product_code")
)
.select(
F.col("a.product_code").alias("product_i"),
F.col("b.product_code").alias("product_j")
)
)

# Count common competitive exporters
cooccurrence = pairs.groupBy(
"product_i", "product_j"
).agg(
F.count("*").alias("common")
)

# Product ubiquities
u_i = ubiquity.select(
F.col("product_code").alias("product_i"),
F.col("ubiquity").alias("u_i")
)

u_j = ubiquity.select(
F.col("product_code").alias("product_j"),
F.col("ubiquity").alias("u_j")
)

# Calculate proximity
proximity = (
cooccurrence
.join(u_i, "product_i")
.join(u_j, "product_j")
.withColumn(
"proximity",
F.col("common") /
F.greatest("u_i", "u_j")
)
.withColumn("year", F.lit(year))
)

# Save intermediate results
temp = "data/silver/proximity_temp"

proximity.write.mode("overwrite").parquet(temp)

proximity = spark.read.parquet(temp)

# Restore symmetric product relationships
reverse = proximity.select(
F.col("product_j").alias("product_i"),
F.col("product_i").alias("product_j"),
"common",
F.col("u_j").alias("u_i"),
F.col("u_i").alias("u_j"),
"proximity",
"year"
)

proximity = proximity.unionByName(reverse)

# Save final results
output = "data/silver/product_proximity"

proximity.write.mode("overwrite").parquet(output)

print("\nPRODUCT PROXIMITY RESULTS")

spark.read.parquet(output).show(
20, truncate=False
)

print("\nOutput:", output)
print("\nPRODUCT PROXIMITY COMPLETED")

m.unpersist()
spark.stop()



