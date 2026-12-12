from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("HS4 Product Proximity")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "100")
    .config("spark.sql.autoBroadcastJoinThreshold", "-1")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

rca = spark.read.parquet("data/silver/rca_hs4")

year = rca.agg(F.max("year")).first()[0]

competitive = (
    rca.filter(
        (F.col("year") == year) &
        (F.col("rca") >= 1)
    )
    .select("country_code", "product_code")
    .distinct()
    .cache()
)

counts = (
    competitive.groupBy("product_code")
    .agg(F.count("*").alias("n"))
)

pairs = (
    competitive.alias("a")
    .join(
        competitive.alias("b"),
        (F.col("a.country_code") ==
         F.col("b.country_code")) &
        (F.col("a.product_code") <
         F.col("b.product_code"))
    )
    .select(
        F.col("a.product_code").alias("product_i"),
        F.col("b.product_code").alias("product_j")
    )
    .groupBy("product_i", "product_j")
    .agg(F.count("*").alias("n_ij"))
)

proximity = (
    pairs
    .join(
        counts.select(
            F.col("product_code").alias("product_i"),
            F.col("n").alias("n_i")
        ),
        "product_i"
    )
    .join(
        counts.select(
            F.col("product_code").alias("product_j"),
            F.col("n").alias("n_j")
        ),
        "product_j"
    )
    .withColumn(
        "proximity",
        F.col("n_ij") /
        F.greatest("n_i", "n_j")
    )
    .withColumn("year", F.lit(year))
)

output = "data/silver/product_proximity_hs4"

proximity.write.mode("overwrite").parquet(output)

result = spark.read.parquet(output)

print("Analysis year:", year)
print("Total product pairs:", result.count())

result.orderBy(
    F.desc("proximity")
).show(15, truncate=False)

print("Output:", output)
print("HS4 PRODUCT PROXIMITY COMPLETED")

spark.stop()
