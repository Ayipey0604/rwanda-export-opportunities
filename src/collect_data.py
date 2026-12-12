from time import perf_counter
from pyspark.sql import functions as F
from config import BACI_DIR, PARQUET_DIR
from spark_session import create_spark_session

spark = create_spark_session("BACI Data Collection")

start = perf_counter()

schema = "t INT, i INT, j INT, k STRING, v DOUBLE, q DOUBLE"

files = sorted(BACI_DIR.glob("BACI_HS17_Y*.csv"))

print("CSV files found:", len(files))

df = spark.read.option("header", True).option("enforceSchema", False).schema(schema).csv([str(f) for f in files])

df = df.toDF("year", "exporter", "importer", "hs6", "trade_value", "quantity")

df = df.withColumn("hs6", F.lpad("hs6", 6, "0"))

df = df.withColumn("hs4", F.substring("hs6", 1, 4))

df.printSchema()

df.show(10, truncate=False)

print("Converting CSV to Parquet...")

df.write.mode("overwrite").partitionBy("year").option("compression", "snappy").parquet(str(PARQUET_DIR))

print("Processing time:", round(perf_counter() - start, 2), "seconds")

parquet_df = spark.read.parquet(str(PARQUET_DIR))

parquet_df.groupBy("year").count().orderBy("year").show()

print("PARQUET CONVERSION COMPLETED")

spark.stop()