import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = os.path.join("data", "processed", "master_music_analytics.parquet")

NUMERIC_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "loudness",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "duration_min",
    "compound_sentiment",
    "lyric_word_count",
    "playlist_appearance_count",
    "dance_energy_product",
    "explicit_int",
]

CATEGORICAL_FEATURES = [
    "track_genre",
    "playlist_mood_category",
    "sentiment_label",
]


def load_and_prepare_data(data_path: str = DATA_PATH):
    df = pd.read_parquet(data_path)

    if "duration_min" not in df.columns:
        df["duration_min"] = df["duration_ms"] / 60000.0

    df["explicit_int"] = df["explicit"].astype(int)
    df["dance_energy_product"] = df["danceability"] * df["energy"]
    df["is_hit"] = (df["popularity"] >= 65).astype(int)

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown").astype(str)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y_cls = df["is_hit"]
    y_reg = df["popularity"].astype(float)

    return train_test_split(
        X,
        y_cls,
        y_reg,
        test_size=0.20,
        random_state=42,
        stratify=y_cls,
    )


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


if __name__ == "__main__":
    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = load_and_prepare_data()
    prep = build_preprocessor()
    X_train_transformed = prep.fit_transform(X_train)

    print("=== Feature Engineering & Split Check ===")
    print(f"Train rows: {len(X_train):,} | Test rows: {len(X_test):,}")
    print(f"Train hit rate: {y_cls_train.mean() * 100:.2f}% | Test hit rate: {y_cls_test.mean() * 100:.2f}%")
    print(f"Transformed feature matrix shape: {X_train_transformed.shape}")
