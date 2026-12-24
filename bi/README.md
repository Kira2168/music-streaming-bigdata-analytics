# Business Intelligence Dashboard (bi/dashboard.py)

Interactive analytics dashboard built with Streamlit and Plotly using the curated dataset (data/processed/master_music_analytics_bi.csv, covering 89,724 unified tracks).

## Key Performance Indicators (KPIs)
- Total Unified Tracks: 89,724
- Average Track Popularity: 33.2 / 100
- Hit Track Ratio (`popularity >= 70`): 3.5%
- Playlist Inclusion Rate: 0.08 appearances per track (across the 1,000-playlist slice)
- Lyrical Sentiment Index: 0.421 (VADER compound score across matched lyrics)
- Acoustic-to-Electronic Ratio: 0.46

## Interactive Sidebar Filters
- Genre (track_genre multi-select)
- Explicit Content (All, Clean Only, Explicit Only)
- Playlist Mood Category (playlist_mood_category selector)

## Dashboard Views
1. Catalog & Genre Overview (`screenshots/03_bi_dashboard_tab1_catalog_overview.png`): Top 15 genres by average popularity and Explicit (36.9) vs. Clean (32.9) comparison.
2. Audio & Sonic Explorer (`screenshots/04_bi_dashboard_tab2_audio_explorer.png`): Danceability vs. Popularity scatter plot, Valence vs. Energy mood quadrant, and Tempo (BPM) distribution.
3. Lyrical Sentiment & Playlists (`screenshots/05_bi_dashboard_tab3_sentiment_playlists.png`): Lyrical sentiment tier vs. average popularity (Negative: 42.1, Positive: 35.0, No Lyrics: 33.1, Neutral: 29.8) and user playlist appearances by mood category.

## How to Run
streamlit run bi/dashboard.py
