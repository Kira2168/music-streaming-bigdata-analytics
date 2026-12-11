import os
import pandas as pd
import plotly.express as px
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Music Streaming & Listener Behavior BI Dashboard",
    page_icon="🎵",
    layout="wide"
)

# Load Curated Data
@st.cache_data
def load_data():
    csv_path = os.path.join("data", "processed", "master_music_analytics_bi.csv")
    df = pd.read_csv(csv_path)
    df["duration_min"] = (df["duration_ms"] / 60000.0).round(2)
    return df

df = load_data()

# Sidebar Filters
st.sidebar.header("🎛️ Dashboard Filters")
all_genres = sorted(df["track_genre"].dropna().unique().tolist())
selected_genres = st.sidebar.multiselect(
    "Select Genre(s):",
    options=all_genres,
    default=[]
)

explicit_filter = st.sidebar.radio(
    "Explicit Content:",
    options=["All", "Clean Only (False)", "Explicit Only (True)"]
)

mood_options = ["All"] + sorted(df["playlist_mood_category"].dropna().unique().tolist())
selected_mood = st.sidebar.selectbox("Playlist Mood Category:", options=mood_options)

# Apply Filters
filtered_df = df.copy()
if selected_genres:
    filtered_df = filtered_df[filtered_df["track_genre"].isin(selected_genres)]
if explicit_filter == "Clean Only (False)":
    filtered_df = filtered_df[filtered_df["explicit"] == False]
elif explicit_filter == "Explicit Only (True)":
    filtered_df = filtered_df[filtered_df["explicit"] == True]
if selected_mood != "All":
    filtered_df = filtered_df[filtered_df["playlist_mood_category"] == selected_mood]

# Header
st.title("🎵 Music Streaming & Listener Behavior Analytics")
st.markdown("**Group B | Big Data Analytics & Business Intelligence Dashboard (89,724 Unified Tracks)**")
st.divider()

# Top KPI Cards (Matching Proposal Section 6.2)
total_tracks = len(filtered_df)
avg_pop = filtered_df["popularity"].mean() if total_tracks > 0 else 0
hit_ratio = ((filtered_df["popularity"] >= 70).sum() / total_tracks * 100) if total_tracks > 0 else 0
playlist_rate = filtered_df["playlist_appearance_count"].mean() if total_tracks > 0 else 0
lyrics_subset = filtered_df[filtered_df["sentiment_label"] != "No Lyrics"]
avg_sentiment = lyrics_subset["compound_sentiment"].mean() if len(lyrics_subset) > 0 else 0
acoustic_count = (filtered_df["acousticness"] > 0.5).sum()
electronic_count = (filtered_df["acousticness"] <= 0.5).sum()
acoustic_ratio = (acoustic_count / electronic_count) if electronic_count > 0 else 0

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Total Tracks", f"{total_tracks:,}")
col2.metric("Avg Popularity", f"{avg_pop:.1f} / 100")
col3.metric("Hit Track Ratio (≥70)", f"{hit_ratio:.1f}%")
col4.metric("Playlist Inclusion Rate", f"{playlist_rate:.2f}")
col5.metric("Lyrical Sentiment Index", f"{avg_sentiment:.3f}")
col6.metric("Acoustic/Electronic Ratio", f"{acoustic_ratio:.2f}")

st.divider()

# Tabs matching the 3 Dashboard Pages in Proposal
tab1, tab2, tab3 = st.tabs([
    "📊 1. Catalog & Genre Overview",
    "🎧 2. Audio & Sonic Explorer",
    "💬 3. Lyrical Sentiment & Playlists"
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        top_genres = (
            filtered_df.groupby("track_genre", as_index=False)["popularity"]
            .mean()
            .sort_values("popularity", ascending=False)
            .head(15)
        )
        fig_genre = px.bar(
            top_genres,
            x="popularity",
            y="track_genre",
            orientation="h",
            title="Top 15 Genres by Average Track Popularity",
            color="popularity",
            color_continuous_scale="Viridis"
        )
        fig_genre.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_genre, use_container_width=True)

    with c2:
        exp_comp = (
            filtered_df.groupby("explicit", as_index=False)["popularity"]
            .mean()
            .replace({True: "Explicit (True)", False: "Clean (False)"})
        )
        fig_exp = px.bar(
            exp_comp,
            x="explicit",
            y="popularity",
            color="explicit",
            title="Explicit vs. Clean Content: Average Popularity",
            text_auto=".1f"
        )
        st.plotly_chart(fig_exp, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    sample_df = filtered_df.sample(min(3000, len(filtered_df)), random_state=42) if len(filtered_df) > 0 else filtered_df

    with c1:
        fig_scatter = px.scatter(
            sample_df,
            x="danceability",
            y="popularity",
            color="energy",
            title="Danceability vs. Popularity (Colored by Energy)",
            opacity=0.6
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c2:
        fig_quad = px.scatter(
            sample_df,
            x="valence",
            y="energy",
            color="playlist_mood_category",
            title="Sonic Mood Quadrant: Valence (Positiveness) vs. Energy",
            opacity=0.6
        )
        st.plotly_chart(fig_quad, use_container_width=True)

    fig_tempo = px.histogram(
        filtered_df,
        x="tempo",
        nbins=40,
        title="Distribution of Track Tempo (BPM) Across Catalog",
        color_discrete_sequence=["#1DB954"]
    )
    st.plotly_chart(fig_tempo, use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        sent_pop = (
            filtered_df.groupby("sentiment_label", as_index=False)
            .agg(avg_popularity=("popularity", "mean"), track_count=("track_id", "count"))
        )
        fig_sent = px.bar(
            sent_pop,
            x="sentiment_label",
            y="avg_popularity",
            color="sentiment_label",
            title="Lyrical Sentiment Tier vs. Average Popularity",
            text_auto=".1f"
        )
        st.plotly_chart(fig_sent, use_container_width=True)

    with c2:
        mood_counts = (
            filtered_df[filtered_df["playlist_mood_category"] != "Unlisted"]
            .groupby("playlist_mood_category", as_index=False)["playlist_appearance_count"]
            .sum()
            .sort_values("playlist_appearance_count", ascending=False)
        )
        fig_mood = px.pie(
            mood_counts,
            names="playlist_mood_category",
            values="playlist_appearance_count",
            title="User Playlist Appearances by Listener Mood Category",
            hole=0.4
        )
        st.plotly_chart(fig_mood, use_container_width=True)
