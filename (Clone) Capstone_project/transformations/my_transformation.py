"""
Student performance medallion pipeline (Bronze -> Silver -> Gold).

Based on the Day_8_ETL notebooks:
  * Bronze_data_ingestion      -> bronze_student_performance
  * Silver_data_transformation -> silver_student_performance, silver_student_performance_rejected
  * Gold_business_data         -> gold_* business aggregates
"""

from pyspark import pipelines as dp
from pyspark.sql import functions as F

SOURCE_PATH = "/Volumes/tata_new_databricks/student10_capstone_project_schema/capstone_volume/"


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


STUDENT_COLUMNS = [
    # (column, type, description)
    ("student_id", "INT", "Student identifier"),
    ("student_name", "STRING", "Student name"),
    ("student_email", "STRING", "Student email"),
    ("department", "STRING", "Academic department"),
    ("enrollment_year", "INT", "Enrollment year"),
    ("program", "STRING", "Degree/program"),
]


def _student_col(source_columns, name, dtype, description):
    # Cast when the source has the column, otherwise emit a typed NULL; attach the description as column comment
    src = F.expr(f"TRY_CAST({name} AS {dtype})") if name in source_columns else F.lit(None).cast(dtype)
    if dtype == "STRING":
        src = F.expr(f"NULLIF(TRIM({name}), '')") if name in source_columns else src
    return src.alias(name, metadata={"comment": description})


def _cleanse(df):
    source_columns = set(df.columns)
    return df.select(
        *[_student_col(source_columns, n, t, d) for n, t, d in STUDENT_COLUMNS],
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


def identify_at_risk_students(df, attendance_threshold=70.0, score_threshold=70.0):
    """Return students whose attendance AND final exam score are both below the thresholds."""
    return (
        df.where(
            (F.col("attendance_percent") < attendance_threshold)
            & (F.col("final_exam_score") < score_threshold)
        )
        .dropDuplicates(["student_id", "attendance_percent", "final_exam_score"])
        .select(
            "student_id",
            "student_name",
            "student_email",
            "department",
            "program",
            "gender",
            "attendance_percent",
            "final_exam_score",
            "final_grade",
            "study_time_hours",
            "part_time_job",
            F.when(F.col("final_grade") == "F", "High").otherwise("Medium").alias("risk_level"),
        )
    )


@dp.materialized_view(
    name="gold_at_risk_students",
    comment="Students with attendance below 70% and final exam score below 70; risk_level High = failing grade.",
    table_properties={"quality": "gold"},
)
def gold_at_risk_students():
    return identify_at_risk_students(spark.read.table("silver_student_performance"))


# -----------------------------------------------------------------------------
# Analysis functions
# -----------------------------------------------------------------------------
def _unique_students(df):
    return df.dropDuplicates(["student_id"])


# 1) Compare average examination scores by department
def compare_scores_by_department(df):
    return (
        _unique_students(df)
        .groupBy("department")
        .agg(
            F.count("*").alias("student_count"),
            F.round(F.avg("final_exam_score"), 2).alias("avg_final_exam_score"),
            F.min("final_exam_score").alias("min_final_exam_score"),
            F.max("final_exam_score").alias("max_final_exam_score"),
        )
    )


# 2) Determine whether study hours correlate with examination performance
def study_hours_exam_correlation(df):
    r = F.corr("study_time_hours", "final_exam_score")
    return (
        _unique_students(df)
        .agg(
            F.count("*").alias("student_count"),
            F.round(r, 4).alias("pearson_correlation"),
            F.round(r * r, 4).alias("r_squared"),
        )
        .withColumn(
            "correlation_strength",
            F.when(F.abs("pearson_correlation") >= 0.7, "Strong")
            .when(F.abs("pearson_correlation") >= 0.4, "Moderate")
            .when(F.abs("pearson_correlation") >= 0.2, "Weak")
            .otherwise("None/Negligible"),
        )
        .withColumn(
            "direction",
            F.when(F.col("pearson_correlation") > 0, "Positive")
            .when(F.col("pearson_correlation") < 0, "Negative")
            .otherwise("None"),
        )
    )


# 3) Compare student performance across parental education categories
def compare_performance_by_parental_education(df):
    return (
        _unique_students(df)
        .groupBy("parental_education")
        .agg(*_performance_metrics())
    )


# 4) Identify students whose performance declined compared with previous grades
def identify_declining_students(df, min_decline=0.0):
    return (
        _unique_students(df)
        .withColumn("score_change", F.round(F.col("final_exam_score") - F.col("previous_grade"), 2))
        .where(F.col("score_change") < -min_decline)
        .select(
            "student_id",
            "student_name",
            "department",
            "program",
            "previous_grade",
            "final_exam_score",
            "score_change",
            "final_grade",
            "attendance_percent",
            "study_time_hours",
        )
    )


@dp.materialized_view(
    name="gold_scores_by_department",
    comment="Average, min and max final exam score per academic department.",
    table_properties={"quality": "gold"},
)
def gold_scores_by_department():
    return compare_scores_by_department(spark.read.table("silver_student_performance"))


@dp.materialized_view(
    name="gold_study_hours_correlation",
    comment="Pearson correlation between study hours and final exam score.",
    table_properties={"quality": "gold"},
)
def gold_study_hours_correlation():
    return study_hours_exam_correlation(spark.read.table("silver_student_performance"))


@dp.materialized_view(
    name="gold_performance_by_parental_education",
    comment="Performance metrics per parental education category.",
    table_properties={"quality": "gold"},
)
def gold_performance_by_parental_education():
    return compare_performance_by_parental_education(spark.read.table("silver_student_performance"))


@dp.materialized_view(
    name="gold_declining_students",
    comment="Students whose final exam score is lower than their previous grade.",
    table_properties={"quality": "gold"},
)
def gold_declining_students():
    return identify_declining_students(spark.read.table("silver_student_performance"))
