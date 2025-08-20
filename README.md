# Telebirr Reviews Analysis Dashboard

An end-to-end Streamlit dashboard to analyze Google Play reviews for Telebirr (`cn.tydic.ethiopay`).
It includes scraping, preprocessing, sentiment analysis (English + multilingual), topic modeling (BERTopic),
and modern visualizations (interactive topic maps, topic hierarchy, word clouds, Plotly charts).

## Features
- Clean & normalize reviews (URLs, emojis, hashtags/mentions, contractions, stopwords, lemmatization)
- Sentiment analysis
  - English: VADER
  - Multilingual fallback (HF): `cardiffnlp/twitter-xlm-roberta-base-sentiment` → `nlptown/bert-base-multilingual-uncased-sentiment`
- Topic modeling: BERTopic with SentenceTransformers + UMAP + HDBSCAN
- Dashboard (Streamlit)
  - Filters: date, sentiment (if available), keyword search, topics
  - Sentiment pie & trend over time
  - Interactive topic map & hierarchy
  - Topic distribution bar & per-topic sentiment
  - Per-topic word cloud
  - Review browser + CSV download

## Quickstart

### 1) Environment
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt
python -m nltk.downloader vader_lexicon stopwords wordnet
```

If PyTorch install is problematic, try CPU wheels:
```bash
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cpu
```

### 2) Scrape reviews (Google Play)
- English only (recommended for now):
```bash
python -m telebirr_reviews.scrape --app-id cn.tydic.ethiopay --langs am,en --country ET --max-per-lang am:0,en:2000
```
- Output: `data/reviews.csv`

### 3) Preprocess
```bash
python -m telebirr_reviews.preprocess
```
- Output: `data/reviews_cleaned.csv`

### 4) Sentiment
```bash
python -m telebirr_reviews.sentiment
```
- Output: `data/reviews_with_sentiment.csv`

### 5) Topics (BERTopic)
```bash
python -m telebirr_reviews.topics
```
- Outputs:
  - `data/reviews_with_topics.csv`
  - `data/topic_info.csv`
  - `data/bertopic_model.pkl`

### 6) Launch Dashboard
```bash
streamlit run app.py
```

## Dashboard Tips
- Use the sidebar filters:
  - Date range
  - Sentiment (if sentiment file was generated)
  - Keyword search across reviews
  - Topic filter (after topic modeling)
- Tabs:
  - Overview: KPIs + sentiment charts
  - Topics: topic distribution, per-topic sentiment, interactive map/hierarchy, and word clouds
  - Reviews: sortable table + CSV export

## Implementation Notes
- Preprocessing (`telebirr_reviews/preprocess.py`)
  - Lowercasing, emoji demojize, URL/email removal, contraction expansion
  - Stopwords (NLTK + custom), lemmatization (WordNet)
  - Light Amharic normalization is present but scraping currently set to English focus
- Sentiment (`telebirr_reviews/sentiment.py`)
  - English: VADER; others: HF fallback. Results mapped to positive/neutral/negative
- Topics (`telebirr_reviews/topics.py`)
  - SentenceTransformer: `all-MiniLM-L6-v2`
  - UMAP: 5 components; HDBSCAN: min_cluster_size=5
  - No probabilities for robustness
  - Saves model for later visualization
- Visualizations (`telebirr_reviews/visualize.py`)
  - Plotly charts + BERTopic interactive figures + word clouds

## Troubleshooting
- HF model downloads are large; ensure stable internet and disk space
- If topic modeling returns too many outliers:
  - Increase `min_cluster_size` or adjust stopwords
- Torch warnings may appear in logs; they are non-blocking in CPU mode

## Project Structure
```
telebirr_reviews_analysis/
├─ app.py                      # Streamlit dashboard
├─ data/                       # CSVs & artifacts
│  ├─ reviews.csv
│  ├─ reviews_cleaned.csv
│  ├─ reviews_with_sentiment.csv
│  ├─ reviews_with_topics.csv
│  ├─ topic_info.csv
│  └─ bertopic_model.pkl
├─ telebirr_reviews/
│  ├─ preprocess.py
│  ├─ scrape.py
│  ├─ sentiment.py
│  ├─ topics.py
│  └─ visualize.py
└─ requirements.txt
```

## License
MIT (replace with your desired license)
