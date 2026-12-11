import os
import sys

# Fix Windows PySpark worker Python path & localhost binding
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# 1. Initialize Spark Session
spark = SparkSession.builder \
    .appName("MusicStreaming_ETL_Pipeline") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .config("spark.driver.host", "127.0.0.1") \
    .config("spark.driver.bindAddress", "127.0.0.1") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("=== [1/5] Spark Session Initialized ===")

# Define Paths
RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

# 2. Load Raw Datasets
print("=== [2/5] Loading Raw Structured, Unstructured & JSON Datasets ===")
tracks_df = spark.read.csv(
    os.path.join(RAW_DIR, "spotify_tracks.csv"),
    header=True,
    inferSchema=True,
    escape='"'
)

lyrics_df = spark.read.csv(
    os.path.join(RAW_DIR, "song_lyrics.csv"),
    header=True,
    inferSchema=True,
    multiLine=True,
    escape='"'
)

playlists_raw = spark.read.json(
    os.path.join(RAW_DIR, "playlists_slice.json"),
    multiLine=True
)

# 3. Clean Structured Tracks & Create Join Keys
print("=== [3/5] Cleaning Tracks & Flattening Nested Playlist JSON ===")
def normalize_text_col(col_expr):
    cleaned = F.lower(F.trim(col_expr))
    cleaned = F.regexp_replace(cleaned, r"\(feat\..*?\)|\[feat\..*?\]", "")
    cleaned = F.regexp_replace(cleaned, r"[^a-z0-9\s]", "")
    return F.trim(F.regexp_replace(cleaned, r"\s+", " "))

tracks_clean = tracks_df \
    .dropna(subset=["track_id", "track_name", "artists", "popularity"]) \
    .dropDuplicates(["track_id"]) \
    .filter((F.col("duration_ms") > 10000) & (F.col("duration_ms") < 3600000)) \
    .withColumn("duration_min", F.round(F.col("duration_ms") / 60000.0, 2)) \
    .withColumn("primary_artist", F.split(F.col("artists"), ";").getItem(0)) \
    .withColumn("clean_artist", normalize_text_col(F.col("primary_artist"))) \
    .withColumn("clean_track", normalize_text_col(F.col("track_name"))) \
    .withColumn("join_key", F.concat_ws("_", F.col("clean_artist"), F.col("clean_track")))

# Flatten Nested Playlist JSON
playlists_exploded = playlists_raw \
    .select(F.explode("playlists").alias("pl")) \
    .select(
        F.col("pl.name").alias("playlist_name"),
        F.col("pl.num_followers").alias("playlist_followers"),
        F.explode("pl.tracks").alias("tr")
    ) \
    .select(
        F.regexp_replace(F.col("tr.track_uri"), "spotify:track:", "").alias("track_id"),
        F.lower(F.col("playlist_name")).alias("playlist_name"),
        F.col("playlist_followers")
    )

playlist_agg = playlists_exploded \
    .withColumn(
        "mood_tag",
        F.when(F.col("playlist_name").rlike("workout|gym|run|fitness|energy|beast"), "Workout/Energy")
         .when(F.col("playlist_name").rlike("chill|relax|sleep|calm|acoustic|lofi"), "Chill/Relax")
         .when(F.col("playlist_name").rlike("sad|heartbreak|cry|lonely|melancholy"), "Sad/Melancholy")
         .when(F.col("playlist_name").rlike("party|dance|club|hype|summer|hits"), "Party/Dance")
         .when(F.col("playlist_name").rlike("study|focus|work|reading|piano"), "Focus/Study")
         .otherwise("General/Mixed")
    ) \
    .groupBy("track_id") \
    .agg(
        F.count("*").alias("playlist_appearance_count"),
        F.coalesce(F.sum("playlist_followers"), F.lit(0)).alias("total_playlist_followers"),
        F.first("mood_tag").alias("playlist_mood_category")
    )

# 4. NLP Sentiment Enrichment on Lyrics (VADER)
print("=== [4/5] Running VADER NLP Sentiment Analysis on Lyrics ===")
analyzer = SentimentIntensityAnalyzer()

def get_vader_compound(text):
    if not text or not isinstance(text, str):
        return 0.0
    return float(analyzer.polarity_scores(text[:1500])["compound"])

vader_udf = F.udf(get_vader_compound, FloatType())

lyrics_enriched = lyrics_df \
    .dropna(subset=["artist", "song", "text"]) \
    .withColumn("clean_artist", normalize_text_col(F.col("artist"))) \
    .withColumn("clean_track", normalize_text_col(F.col("song"))) \
    .withColumn("join_key", F.concat_ws("_", F.col("clean_artist"), F.col("clean_track"))) \
    .dropDuplicates(["join_key"]) \
    .withColumn("compound_sentiment", vader_udf(F.col("text"))) \
    .withColumn("lyric_word_count", F.size(F.split(F.trim(F.col("text")), r"\s+"))) \
    .withColumn(
        "sentiment_label",
        F.when(F.col("compound_sentiment") >= 0.05, "Positive")
         .when(F.col("compound_sentiment") <= -0.05, "Negative")
         .otherwise("Neutral")
    ) \
    .select("join_key", "compound_sentiment", "lyric_word_count", "sentiment_label")

# 5. Multi-Source Integration & Export (Parquet + CSV for BI)
print("=== [5/5] Merging Datasets & Saving Curated Parquet + BI CSV ===")
master_df = tracks_clean \
    .join(playlist_agg, on="track_id", how="left") \
    .join(lyrics_enriched, on="join_key", how="left") \
    .fillna({
        "playlist_appearance_count": 0,
        "total_playlist_followers": 0,
        "playlist_mood_category": "Unlisted",
        "compound_sentiment": 0.0,
        "lyric_word_count": 0,
        "sentiment_label": "No Lyrics"
    }) \
    .withColumn("is_hit", F.when(F.col("popularity") >= 65, 1).otherwise(0)) \
    .drop("_c0", "clean_artist", "clean_track", "join_key")

# Convert to Pandas/PyArrow for clean Windows Parquet + CSV persistence
master_pdf = master_df.toPandas()

parquet_path = os.path.join(PROCESSED_DIR, "master_music_analytics.parquet")
csv_path = os.path.join(PROCESSED_DIR, "master_music_analytics_bi.csv")

master_pdf.to_parquet(parquet_path, index=False)
master_pdf.to_csv(csv_path, index=False)

print(f"=== SUCCESS! Processed {len(master_pdf):,} unified tracks ===")
print(f"Parquet saved to: {parquet_path}")
print(f"BI CSV saved to:  {csv_path}")

spark.stop()
