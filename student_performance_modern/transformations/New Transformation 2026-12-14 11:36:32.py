 
from pyspark import pipelines as dp
 
# Source and Auto Loader schema paths
source_path = "/Volumes/databricks_ukwest/ashu_etl_modern/ashu_student_data_volume/incoming_data"
 
schema_path = "/Volumes/databricks_ukwest/ashu_etl_modern/ashu_student_data_volume/autoloader_schema/"
 
 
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
 
 
# Reusable transformation function 1
def standardize_text_columns(df):
    return (
        df
        .withColumn("gender", F.initcap(F.trim("gender")))
        .withColumn("parental_education", F.trim("parental_education"))
        .withColumn("internet_access", F.initcap(F.trim("internet_access")))
        .withColumn(
            "extracurricular_activities",
            F.initcap(F.trim("extracurricular_activities"))
        )
        .withColumn("part_time_job", F.initcap(F.trim("part_time_job")))
        .withColumn("previous_grade", F.trim("previous_grade"))
        .withColumn("final_grade", F.trim("final_grade"))
    )
 
 
# Reusable transformation function 2
def cast_numeric_columns(df):
    return (
        df
        .withColumn("student_id", F.expr("try_cast(student_id AS INT)"))
        .withColumn("study_time_hours", F.expr("try_cast(study_time_hours AS DOUBLE)"))
        .withColumn("attendance_percent", F.expr("try_cast(attendance_percent AS DOUBLE)"))
        .withColumn("sleep_hours", F.expr("try_cast(sleep_hours AS DOUBLE)"))
        .withColumn("final_exam_score", F.expr("try_cast(final_exam_score AS DOUBLE)"))
    )
 
 
# Silver pipeline dataset
@dp.table(
    name="student_performance_silver_sdp",
    comment="Cleansed student records with data quality expectations"
)
@dp.expect_or_drop("valid_student_id", "student_id IS NOT NULL")
@dp.expect_or_drop("valid_gender", "gender IN ('Male', 'Female')")
@dp.expect_or_drop("valid_study_hours", "study_time_hours BETWEEN 0 AND 24")
@dp.expect_or_drop("valid_attendance", "attendance_percent BETWEEN 0 AND 100")
@dp.expect_or_drop("valid_sleep_hours", "sleep_hours BETWEEN 0 AND 24")
@dp.expect_or_drop("valid_exam_score", "final_exam_score BETWEEN 0 AND 100")
def student_performance_silver():
 
    bronze_df = spark.readStream.table(
        "student_performance_bronze_sdp"
    )
 
    cleaned_df = standardize_text_columns(bronze_df)
    cleaned_df = cast_numeric_columns(cleaned_df)
 
    return cleaned_df.withColumn(
        "silver_processed_at",
        F.current_timestamp()
    )
 
 
# Reusable transformation function
def calculate_student_performance(df, group_column):
    return (
        df.groupBy(group_column)
        .agg(
            F.countDistinct("student_id").alias("total_students"),
            F.round(F.avg("study_time_hours"), 2)
                .alias("average_study_hours"),
            F.round(F.avg("attendance_percent"), 2)
                .alias("average_attendance"),
            F.round(F.avg("final_exam_score"), 2)
                .alias("average_exam_score"),
            F.max("final_exam_score").alias("highest_score"),
            F.min("final_exam_score").alias("lowest_score")
        )
    )
 
 
# GOLD 1: Performance by gender
@dp.materialized_view(
    name="student_performance_gold_sdp",
    comment="Student performance KPIs grouped by gender"
)
def student_performance_gold():
 
    silver_df = spark.read.table(
        "student_performance_silver_sdp"
    )
 
    return calculate_student_performance(
        silver_df,
        "gender"
    )
 
 
# GOLD 2: Grade distribution
@dp.materialized_view(
    name="student_grade_distribution",
    comment="Student count and percentage by final grade"
)
def student_grade_distribution():
 
    silver_df = spark.read.table(
        "student_performance_silver_sdp"
    )
 
    grade_counts = (
        silver_df
        .groupBy("final_grade")
        .agg(
            F.countDistinct("student_id").alias("total_students")
        )
    )
 
    total_students = (
        silver_df
        .agg(F.countDistinct("student_id").alias("total"))
    )
 
    return (
        grade_counts
        .crossJoin(total_students)
        .withColumn(
            "grade_percentage",
            F.round(
                F.col("total_students") * 100 / F.col("total"),
                2
            )
        )
        .drop("total")
    )
 
 
# GOLD 3: Performance by parental education
@dp.materialized_view(
    name="student_performance_by_education",
    comment="Student performance grouped by parental education"
)
def student_performance_by_education():
 
    silver_df = spark.read.table(
        "student_performance_silver_sdp"
    )
 
    return (
        silver_df
        .groupBy("parental_education")
        .agg(
            F.countDistinct("student_id").alias("total_students"),
            F.round(F.avg("study_time_hours"), 2)
                .alias("average_study_hours"),
            F.round(F.avg("final_exam_score"), 2)
                .alias("average_exam_score")
        )
    )
 
 