"""
Student performance medallion pipeline (Bronze -> Silver -> Gold).

Based on the Day_8_ETL notebooks:
  * Bronze_data_ingestion      -> bronze_student_performance
  * Silver_data_transformation -> silver_student_performance, silver_student_performance_rejected
  * Gold_business_data         -> gold_* business aggregates
"""

from pyspark import pipelines as dp
from pyspark.sql import functions as F

SOURCE_PATH = "/Volumes/tata_new_databricks/student10_etl_modern/student10_student_data_volume/incoming_data"

schema_path = "/Volumes/tata_new_databricks/student10_etl_modern/student10_student_data_volume/autoloader_schema/"


# =============================================================================
# BRONZE: raw CSV ingestion with Auto Loader (Bronze_data_ingestion notebook)
# =============================================================================
@dp.table(
    name="bronze_student_performance",
    comment="Raw student performance CSV files ingested incrementally with Auto Loader from praj_etl_volume.",
    table_properties={"quality": "bronze"},
)
def bronze_student_performance():
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("header", "true")
        .option("cloudFiles.inferColumnTypes", "true")
        .option("nullValue", "none")
        .option("pathGlobFilter", "student_performance*.csv")
        .load(SOURCE_PATH)
        .withColumn("bronze_ingested_at", F.current_timestamp())
        .withColumn("source_file", F.col("_metadata.file_path"))
    )


# =============================================================================
# SILVER: cleansing, typing, validation + rejected audit (Silver_data_transformation)
# =============================================================================
VALID_RULES = {
    "valid_student_id": "student_id IS NOT NULL",
    "valid_final_exam_score": "final_exam_score BETWEEN 0 AND 100",
    "valid_attendance_percent": "attendance_percent BETWEEN 0 AND 100",
}


def _cleanse(df):
    return df.select(
        F.expr("TRY_CAST(student_id AS INT)").alias("student_id"),
        F.initcap(F.trim("gender")).alias("gender"),
        F.expr("TRY_CAST(study_time_hours AS DOUBLE)").alias("study_time_hours"),
        F.expr("TRY_CAST(attendance_percent AS DOUBLE)").alias("attendance_percent"),
        F.expr("TRY_CAST(sleep_hours AS DOUBLE)").alias("sleep_hours"),
        F.expr("NULLIF(TRIM(parental_education), '')").alias("parental_education"),
        F.initcap(F.lower(F.trim("internet_access"))).alias("internet_access"),
        F.initcap(F.lower(F.trim("extracurricular_activities"))).alias("extracurricular_activities"),
        F.initcap(F.lower(F.trim("part_time_job"))).alias("part_time_job"),
        F.expr("TRY_CAST(previous_grade AS DOUBLE)").alias("previous_grade"),
        F.expr("TRY_CAST(final_exam_score AS DOUBLE)").alias("final_exam_score"),
        F.upper(F.trim("final_grade")).alias("final_grade"),
        "bronze_ingested_at",
        "source_file",
    )


@dp.table(
    name="silver_student_performance",
    comment="Cleansed and standardized student performance records; invalid rows are dropped by expectations.",
    table_properties={"quality": "silver"},
)
@dp.expect_all_or_drop(VALID_RULES)
def silver_student_performance():
    return (
        _cleanse(spark.readStream.table("bronze_student_performance"))
        .withColumn("silver_processed_at", F.current_timestamp())
    )


@dp.table(
    name="silver_student_performance_rejected",
    comment="Audit table of records that failed silver validation, with the rejection reason.",
    table_properties={"quality": "silver"},
)
def silver_student_performance_rejected():
    return (
        _cleanse(spark.readStream.table("bronze_student_performance"))
        .withColumn(
            "rejection_reason",
            F.expr(
                """CASE
                    WHEN student_id IS NULL THEN 'Invalid student_id'
                    WHEN final_exam_score IS NULL THEN 'Invalid or missing exam score'
                    WHEN final_exam_score NOT BETWEEN 0 AND 100 THEN 'Exam score outside 0-100'
                    WHEN attendance_percent IS NULL THEN 'Invalid or missing attendance'
                    WHEN attendance_percent NOT BETWEEN 0 AND 100 THEN 'Attendance outside 0-100'
                END"""
            ),
        )
        .where("rejection_reason IS NOT NULL")
        .withColumn("rejected_at", F.current_timestamp())
    )


# =============================================================================
# GOLD: business-ready aggregates (Gold_business_data)
# =============================================================================
def _performance_metrics():
    return [
        F.count("*").alias("student_count"),
        F.round(F.avg("final_exam_score"), 2).alias("avg_final_exam_score"),
        F.round(F.avg(F.col("final_exam_score") - F.col("previous_grade")), 2).alias("avg_score_improvement"),
        F.round(F.avg("attendance_percent"), 2).alias("avg_attendance_percent"),
        F.round(F.avg("study_time_hours"), 2).alias("avg_study_time_hours"),
        F.round(100 * F.avg(F.when(F.col("final_grade") != "F", 1).otherwise(0)), 2).alias("pass_rate_pct"),
    ]


@dp.materialized_view(
    name="gold_grade_distribution",
    comment="Student count and average performance metrics per final grade.",
    table_properties={"quality": "gold"},
)
def gold_grade_distribution():
    return (
        spark.read.table("silver_student_performance")
        .groupBy("final_grade")
        .agg(*_performance_metrics())
    )


@dp.materialized_view(
    name="gold_performance_by_demographics",
    comment="Performance metrics by gender, parental education and internet access.",
    table_properties={"quality": "gold"},
)
def gold_performance_by_demographics():
    return (
        spark.read.table("silver_student_performance")
        .groupBy("gender", "parental_education", "internet_access")
        .agg(*_performance_metrics())
    )


@dp.materialized_view(
    name="gold_study_habits_impact",
    comment="Performance metrics by study-time band, attendance band, extracurriculars and part-time job.",
    table_properties={"quality": "gold"},
)
def gold_study_habits_impact():
    return (
        spark.read.table("silver_student_performance")
        .withColumn(
            "study_time_band",
            F.when(F.col("study_time_hours") < 2, "< 2h")
            .when(F.col("study_time_hours") < 4, "2-4h")
            .when(F.col("study_time_hours") < 6, "4-6h")
            .otherwise("6h+"),
        )
        .withColumn(
            "attendance_band",
            F.when(F.col("attendance_percent") < 70, "< 70%")
            .when(F.col("attendance_percent") < 85, "70-85%")
            .otherwise("85%+"),
        )
        .groupBy("study_time_band", "attendance_band", "extracurricular_activities", "part_time_job")
        .agg(*_performance_metrics())
    )
