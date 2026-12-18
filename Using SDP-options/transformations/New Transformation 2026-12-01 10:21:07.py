 
from pyspark import pipelines as dp
from pyspark.sql.window import Window
 
# Source directory monitored by Auto Loader
source_path = "/Volumes/databricks-personal/ashu-demo/ashu-volume/incoming/"
 
schema_path = "/Volumes/databricks-personal/ashu-demo/ashu-volume/autoloader_schema/"
 
@dp.table(
    name="student_performance_bronze_sdp",
    comment="Raw student performance data ingested using Auto Loader"
)
def student_performance_bronze():
 
    return (
        spark.readStream
        .format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("cloudFiles.schemaLocation", schema_path)
        .option("header", "true")
        .option("inferSchema", "false")
        .option("cloudFiles.schemaEvolutionMode", "addNewColumns")
        .load(source_path)
    )
 
 
from pyspark.sql import functions as F
 
@dp.table(
    name="student_performance_silver_sdp",
    comment="Cleansed student performance data with quality expectations"
)
@dp.expect_or_drop(
    "valid_student_id",
    "student_id IS NOT NULL"
)
@dp.expect_or_drop(
    "valid_gender",
    "gender IN ('Male', 'Female')"
)
@dp.expect_or_drop(
    "valid_study_hours",
    "study_time_hours BETWEEN 0 AND 24"
)
@dp.expect_or_drop(
    "valid_attendance",
    "attendance_percent BETWEEN 0 AND 100"
)
@dp.expect_or_drop(
    "valid_sleep_hours",
    "sleep_hours BETWEEN 0 AND 24"
)
@dp.expect_or_drop(
    "valid_exam_score",
    "final_exam_score BETWEEN 0 AND 100"
)
def student_performance_silver():
 
    bronze_df = spark.readStream.table(
        "student_performance_bronze"
    )
 
    return bronze_df.select(
        F.expr("try_cast(student_id AS INT)").alias("student_id"),
        F.initcap(F.trim("gender")).alias("gender"),
        F.expr("try_cast(study_time_hours AS DOUBLE)").alias("study_time_hours"),
        F.expr("try_cast(attendance_percent AS DOUBLE)").alias("attendance_percent"),
        F.expr("try_cast(sleep_hours AS DOUBLE)").alias("sleep_hours"),
        F.trim("parental_education").alias("parental_education"),
        F.initcap(F.trim("internet_access")).alias("internet_access"),
        F.initcap(F.trim("extracurricular_activities")).alias("extracurricular_activities"),
        F.initcap(F.trim("part_time_job")).alias("part_time_job"),
        F.trim("previous_grade").alias("previous_grade"),
        F.expr("try_cast(final_exam_score AS DOUBLE)").alias("final_exam_score"),
        F.trim("final_grade").alias("final_grade"),
        F.current_timestamp().alias("silver_processed_at")
    )
 
 
 
# GOLD 1: Student performance by gender
 
@dp.materialized_view(
    name="student_performance_gold_sdp",
    comment="Student performance KPIs grouped by gender"
)
def student_performance_gold():
 
    silver_df = spark.read.table("student_performance_silver_sdp")
 
    return (
        silver_df
        .groupBy("gender")
        .agg(
            F.countDistinct("student_id").alias("total_students"),
            F.round(F.avg("study_time_hours"), 2).alias("average_study_hours"),
            F.round(F.avg("attendance_percent"), 2).alias("average_attendance"),
            F.round(F.avg("final_exam_score"), 2).alias("average_exam_score"),
            F.max("final_exam_score").alias("highest_score"),
            F.min("final_exam_score").alias("lowest_score")
        )
    )
 
 
# GOLD 2: Grade distribution
 
@dp.materialized_view(
    name="student_grade_distribution",
    comment="Student count and percentage by final grade"
)
def student_grade_distribution():
 
    silver_df = spark.read.table("student_performance_silver_sdp")
 
    return (
        silver_df
        .groupBy("final_grade")
        .agg(
            F.countDistinct("student_id").alias("total_students")
        )
        .withColumn(
            "grade_percentage",
            F.round(
                F.col("total_students") * 100 /
                F.sum("total_students").over(
                    Window.partitionBy()
                ),
                2
            )
        )
    )
 
 
# GOLD 3: Performance by parental education
 
@dp.materialized_view(
    name="student_performance_by_education",
    comment="Average student performance by parental education"
)
def student_performance_by_education():
 
    silver_df = spark.read.table("student_performance_silver_sdp")
 
    return (
        silver_df
        .groupBy("parental_education")
        .agg(
            F.countDistinct("student_id").alias("total_students"),
            F.round(F.avg("study_time_hours"), 2).alias("average_study_hours"),
            F.round(F.avg("final_exam_score"), 2).alias("average_exam_score")
        )
    )
 