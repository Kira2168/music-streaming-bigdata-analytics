
In the filename box at the top, type README.md.
Paste the exact text below into the editor

# Big Data ETL & NLP Pipeline (etl/etl_pipeline.py)

This module uses Apache Spark (PySpark) to ingest, clean, enrich, and merge three heterogeneous music datasets into 89,724 unified tracks.

## Pipeline Stages
1. Raw Ingestion: Loads spotify_tracks.csv, song_lyrics.csv, and nested playlists_slice.json from data/raw/.
2. Cleaning & Text Normalization: Removes duplicate track_id rows and missing targets, filters durations outside 10,000 ms to 3,600,000 ms, converts duration to duration_min, and normalizes artist/title strings by removing punctuation and (feat. ...) tags.
3. JSON Flattening & NLP Enrichment: Uses Spark SQL explode() to flatten nested playlist arrays, tag listener moods (Workout/Energy, Chill/Relax, Sad/Melancholy, Party/Dance, Focus/Study), and score song lyrics using a PySpark VADER Sentiment Analysis UDF (compound_sentiment from -1.0 to +1.0).
4. Cross-Source Join & Export: Joins tracks with playlist metrics on track_id and lyrics on normalized join_key, saving curated outputs to data/processed/master_music_analytics.parquet and data/processed/master_music_analytics_bi.csv.

## How to Run
python etl/etl_pipeline.py
