from pyspark.sql import SparkSession


def create_spark_session(app_name="Rwanda Export Opportunities"):

  spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[2]")
        .config("spark.driver.memory", "2g")
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
 )

  spark.sparkContext.setLogLevel("WARN")

  return spark
