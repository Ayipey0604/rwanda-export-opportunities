from pathlib import Path
from time import perf_counter
import pandas as pd
from pyspark.sql import functions as F
from config import BACI_DIR, PARQUET_DIR
from spark_session import create_spark_session

spark = create_spark_session("CSV vs Parquet Benchmark")

files = sorted(BACI_DIR.glob("BACI_HS17_Y*.csv"))

schema = "t INT, i INT, j INT, k STRING, v DOUBLE, q DOUBLE"

# Calculate storage sizes in MB

csv_size = sum(f.stat().st_size for f in files) / 1e6

parquet_size = sum(f.stat().st_size for f in PARQUET_DIR.rglob("*.parquet")) / 1e6

# Warm up Spark

spark.range(1000).count()

# Benchmark CSV

start = perf_counter()

csv_df = spark.read.option("header", True).schema(schema).csv([str(f) for f in files])

csv_result = csv_df.filter((F.col("t") == 2024) & (F.col("i") == 646)).agg(F.sum("v")).collect()

csv_time = perf_counter() - start

# Benchmark Parquet

start = perf_counter()

parquet_df = spark.read.parquet(str(PARQUET_DIR))

parquet_result = parquet_df.filter((F.col("year") == 2024) & (F.col("exporter") == 646)).agg(F.sum("trade_value")).collect()

parquet_time = perf_counter() - start

# Calculate improvements

reduction = (1 - parquet_size / csv_size) * 100

speedup = csv_time / parquet_time

# Create benchmark results

results = pd.DataFrame({"Format": ["CSV", "Parquet"], "Size_MB": [csv_size, parquet_size], "Query_Time_Seconds": [csv_time, parquet_time]})

print(results.to_string(index=False))

print("CSV query result:", csv_result)

print("Parquet query result:", parquet_result)

print("Storage reduction (%):", round(reduction, 2))

print("Query speedup:", round(speedup, 2))

# Save results

output = Path("outputs/tables")

output.mkdir(parents=True, exist_ok=True)

results.to_csv(output / "benchmark_results.csv", index=False)

print("BENCHMARK COMPLETED")

spark.stop()