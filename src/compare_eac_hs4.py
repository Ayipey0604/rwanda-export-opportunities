from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pathlib import Path
import csv

spark = (
    SparkSession.builder
    .appName("EAC HS4 Comparison")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "100")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

rca = spark.read.parquet(
    "data/silver/rca_hs4"
)

countries = [
    (646, "Rwanda"),
    (404, "Kenya"),
    (800, "Uganda"),
    (834, "Tanzania"),
    (108, "Burundi"),
    (180, "DR Congo"),
    (728, "South Sudan"),
    (706, "Somalia")
]

country_df = spark.sql("""
    SELECT * FROM VALUES
        (646, 'Rwanda'),
        (404, 'Kenya'),
        (800, 'Uganda'),
        (834, 'Tanzania'),
        (108, 'Burundi'),
        (180, 'DR Congo'),
        (728, 'South Sudan'),
        (706, 'Somalia')
    AS countries(country_code, country_name)
""")

eac = rca.join(
    country_df,
    "country_code",
    "inner"
)

comparison = (
    eac.groupBy(
        "year",
        "country_code",
        "country_name"
    )
    .agg(
        F.sum("x_cp").alias("total_exports"),
        F.countDistinct(
            F.when(
                F.col("x_cp") > 0,
                F.col("product_code")
            )
        ).alias("exported_products"),
        F.countDistinct(
            F.when(
                F.col("rca") >= 1,
                F.col("product_code")
            )
        ).alias("competitive_products"),
        F.avg("rca").alias("average_rca"),
        F.max("rca").alias("maximum_rca")
    )
    .withColumn(
        "competitive_share",
        F.when(
            F.col("exported_products") > 0,
            100 * F.col("competitive_products") /
            F.col("exported_products")
        )
    )
)

latest_year = comparison.agg(
    F.max("year")
).first()[0]

print("\nEAC COUNTRY COMPARISON")
print("Latest year:", latest_year)

comparison.filter(
    F.col("year") == latest_year
).orderBy(
    F.desc("competitive_products")
).show(20, truncate=False)

output = "data/silver/eac_comparison_hs4"

comparison.write.mode(
    "overwrite"
).parquet(output)

Path("outputs/tables").mkdir(
    parents=True,
    exist_ok=True
)

with open(
    "outputs/tables/eac_comparison_hs4.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:
    writer = csv.writer(file)
    writer.writerow(comparison.columns)
    writer.writerows(
        comparison.orderBy(
            "year",
            "country_name"
        ).collect()
    )

print("Total records:", comparison.count())
print("Countries covered:",
    comparison.select("country_code")
    .distinct().count()
)

print("Output:", output)
print("EAC HS4 COMPARISON COMPLETED")

spark.stop()
