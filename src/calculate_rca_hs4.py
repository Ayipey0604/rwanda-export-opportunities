from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("HS4 RCA Analysis")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "100")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet("data/silver/rca")

# Convert HS6 to HS4 and aggregate export values
exports = (
    df.withColumn(
        "product_code",
        F.substring(
            F.lpad(F.col("product_code"), 6, "0"),
            1, 4
        )
    )
    .groupBy("year", "country_code", "product_code")
    .agg(F.sum("x_cp").alias("x_cp"))
    .cache()
)

country_total = exports.groupBy(
    "year", "country_code"
).agg(F.sum("x_cp").alias("x_c"))

product_total = exports.groupBy(
    "year", "product_code"
).agg(F.sum("x_cp").alias("x_p"))

world_total = exports.groupBy(
    "year"
).agg(F.sum("x_cp").alias("x_w"))

rca = (
    exports
    .join(country_total, ["year", "country_code"])
    .join(product_total, ["year", "product_code"])
    .join(world_total, ["year"])
    .filter(
        (F.col("x_c") > 0) &
        (F.col("x_p") > 0) &
        (F.col("x_w") > 0)
    )
    .withColumn(
        "rca",
        (F.col("x_cp") / F.col("x_c")) /
        (F.col("x_p") / F.col("x_w"))
    )
    .withColumn(
        "m_cp",
        F.when(F.col("rca") >= 1, 1).otherwise(0)
    )
)

output = "data/silver/rca_hs4"

rca.write.mode("overwrite").parquet(output)

result = spark.read.parquet(output)

print("Total HS4 records:", result.count())

result.filter(
    F.col("country_code") == 646
).orderBy(
    F.desc("year"), F.desc("rca")
).show(20, truncate=False)

print("Output:", output)
print("HS4 RCA CALCULATION COMPLETED")

spark.stop()
