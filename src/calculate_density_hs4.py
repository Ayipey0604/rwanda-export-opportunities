from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("HS4 Product Density")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "100")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

rca = spark.read.parquet(
    "data/silver/rca_hs4"
)

proximity = spark.read.parquet(
    "data/silver/product_proximity_hs4"
)

year = proximity.agg(
    F.max("year")
).first()[0]

proximity = proximity.filter(
    F.col("year") == year
)

# Make proximity symmetric
forward = proximity.select(
    F.col("product_i").alias("product_code"),
    F.col("product_j").alias("related_product"),
    "proximity"
)

reverse = proximity.select(
    F.col("product_j").alias("product_code"),
    F.col("product_i").alias("related_product"),
    "proximity"
)

links = forward.unionByName(reverse)

# Rwanda's existing competitive products
rwanda = (
    rca.filter(
        (F.col("country_code") == 646) &
        (F.col("year") == year)
    )
    .select("product_code", "rca", "m_cp")
)

capabilities = rwanda.select(
    F.col("product_code").alias("related_product"),
    F.col("m_cp").alias("competitive")
)

# Calculate numerator and denominator
density = (
    links.join(
        capabilities,
        "related_product",
        "left"
    )
    .fillna({"competitive": 0})
    .groupBy("product_code")
    .agg(
        F.sum(
            F.col("proximity") *
            F.col("competitive")
        ).alias("numerator"),
        F.sum("proximity").alias("denominator")
    )
    .withColumn(
        "density",
        F.when(
            F.col("denominator") > 0,
            F.col("numerator") /
            F.col("denominator")
        ).otherwise(0.0)
    )
)

# Include all available HS4 products
products = (
    rca.filter(F.col("year") == year)
    .select("product_code")
    .distinct()
)

result = (
    products
    .join(density, "product_code", "left")
    .join(rwanda, "product_code", "left")
    .fillna({
        "rca": 0.0,
        "m_cp": 0,
        "density": 0.0,
        "numerator": 0.0,
        "denominator": 0.0
    })
    .withColumn(
        "potential_export",
        F.when(
            F.col("rca") < 1, 1
        ).otherwise(0)
    )
    .withColumn("year", F.lit(year))
    .withColumn("country_code", F.lit(646))
)

output = "data/silver/product_density_hs4"

result.write.mode("overwrite").parquet(output)

saved = spark.read.parquet(output)

print("Analysis year:", year)
print("Total HS4 products:", saved.count())

print("Potential export products:",
    saved.filter(
        F.col("potential_export") == 1
    ).count()
)

print("\nTOP POTENTIAL EXPORT PRODUCTS")

saved.filter(
    F.col("potential_export") == 1
).orderBy(
    F.desc("density")
).show(20, truncate=False)

print("Output:", output)
print("HS4 PRODUCT DENSITY COMPLETED")

spark.stop()
