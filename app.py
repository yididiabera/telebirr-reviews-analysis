import os
import pandas as pd
import streamlit as st
import plotly.express as px

from telebirr_reviews.preprocess import preprocess_dataframe
from telebirr_reviews.visualize import (
	plot_sentiment_pie,
	plot_sentiment_over_time,
	plot_topic_distribution,
	load_bertopic_model,
	render_topic_wordcloud,
	render_theme_wordcloud,
)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
RAW_PATH = os.path.join("data", "reviews.csv")
CLEAN_PATH = os.path.join("data", "reviews_cleaned.csv")
SENT_PATH = os.path.join("data", "reviews_with_sentiment.csv")
TOPIC_PATH = os.path.join("data", "reviews_with_topics.csv")
TOPIC_INFO_PATH = os.path.join("data", "topic_info.csv")
TOPIC_MODEL_PATH = os.path.join("data", "bertopic_model.pkl")

st.set_page_config(page_title="Telebirr Reviews Dashboard", layout="wide")
st.title("Telebirr Reviews Analysis Dashboard")

@st.cache_data(show_spinner=True)
def load_best_data() -> pd.DataFrame:
	# Prefer richest dataset
	for path in [TOPIC_PATH, SENT_PATH, CLEAN_PATH, RAW_PATH]:
		p = os.path.join(BASE_DIR, path) if not os.path.isabs(path) else path
		if os.path.exists(p):
			df = pd.read_csv(p, parse_dates=["date"], keep_default_na=False)
			return df
	return pd.DataFrame(columns=["review_text", "rating", "date", "user"]) 

@st.cache_data(show_spinner=True)
def ensure_clean_text(df: pd.DataFrame) -> pd.DataFrame:
	if "cleaned_review" in df.columns:
		return df
	if "review_text" in df.columns and not df.empty:
		return preprocess_dataframe(df, text_col="review_text")
	return df

with st.sidebar:
	st.header("Filters")
	df_any = load_best_data()
	if df_any.empty:
		st.info("No data found. Run the scraper to create data/reviews.csv")
	else:
		min_date = pd.to_datetime(df_any.get("date", pd.Series([]))).min()
		max_date = pd.to_datetime(df_any.get("date", pd.Series([]))).max()
		if pd.notna(min_date) and pd.notna(max_date):
			date_range = st.date_input("Date range", value=(min_date.date(), max_date.date()), min_value=min_date.date(), max_value=max_date.date())
		else:
			date_range = None
		# Sentiment filter if present
		sentiment_col = "sentiment" if "sentiment" in df_any.columns else None
		if sentiment_col:
			sentiments = st.multiselect("Sentiment", options=sorted(df_any[sentiment_col].dropna().unique().tolist()), default=sorted(df_any[sentiment_col].dropna().unique().tolist()))
		else:
			sentiments = None
		selected_keyword = st.text_input("Keyword search (review text)", value="")
		# Topic filter if present
		topic_options = sorted(df_any["topic"].dropna().unique().tolist()) if "topic" in df_any.columns else []
		selected_topics = st.multiselect("Topics", options=topic_options, default=[])

if df_any.empty:
	st.warning("Please run: python -m telebirr_reviews.scrape --app-id cn.tydic.ethiopay")
	st.stop()

# Ensure cleaned text
scored_df = ensure_clean_text(df_any).copy()

# Apply filters
mask = pd.Series(True, index=scored_df.index)
if 'date_range' in locals() and isinstance(date_range, (list, tuple)) and len(date_range) == 2 and date_range:
	start_ts = pd.to_datetime(date_range[0])
	end_ts = pd.to_datetime(date_range[1]) + pd.Timedelta(days=1)
	if "date" in scored_df.columns:
		mask &= (pd.to_datetime(scored_df["date"], errors="coerce") >= start_ts) & (pd.to_datetime(scored_df["date"], errors="coerce") < end_ts)

if 'sentiments' in locals() and sentiments and "sentiment" in scored_df.columns:
	mask &= scored_df["sentiment"].isin(sentiments)

if 'selected_keyword' in locals() and selected_keyword:
	kw = selected_keyword.strip()
	if kw:
		col = "cleaned_review" if "cleaned_review" in scored_df.columns else "review_text"
		mask &= scored_df[col].astype(str).str.contains(kw, case=False, na=False)

if 'selected_topics' in locals() and selected_topics and "topic" in scored_df.columns:
	mask &= scored_df["topic"].isin(selected_topics)

filtered_df = scored_df[mask].copy()

# Tabs
tab_overview, tab_topics, tab_reviews = st.tabs(["Overview", "Topics", "Reviews"])

with tab_overview:
	# Header stats
	col1, col2, col3 = st.columns(3)
	with col1:
		st.metric("Reviews", f"{len(filtered_df):,}")
	with col2:
		st.metric("Avg Rating", f"{filtered_df['rating'].mean():.2f}" if 'rating' in filtered_df.columns and not filtered_df.empty else "-")
	with col3:
		if "sentiment" in filtered_df.columns and not filtered_df.empty:
			st.metric("% Positive", f"{(filtered_df['sentiment'].eq('positive').mean()*100):.1f}%")
		else:
			st.metric("% Positive", "-")
	# Charts
	if "sentiment" in filtered_df.columns:
		st.subheader("Sentiment Distribution")
		# Adapt to older pie util expecting 'sentiment_label'
		df_for_pie = filtered_df.rename(columns={"sentiment": "sentiment_label"})
		col_a, col_b = st.columns(2)
		with col_a:
			st.plotly_chart(plot_sentiment_pie(df_for_pie), use_container_width=True)
		with col_b:
			counts = df_for_pie["sentiment_label"].value_counts().reset_index()
			counts.columns = ["sentiment", "count"]
			bar_fig = px.bar(counts, x="sentiment", y="count", color="sentiment",
						 color_discrete_map={"positive": "#2ca02c", "neutral": "#7f7f7f", "negative": "#d62728"})
			bar_fig.update_layout(margin=dict(t=10, l=0, r=0, b=0))
			st.plotly_chart(bar_fig, use_container_width=True)

		st.subheader("Sentiment Trend Over Time")
		st.plotly_chart(plot_sentiment_over_time(df_for_pie), use_container_width=True)

	# Themes overview (if topics available)
	if "topic" in filtered_df.columns and filtered_df["topic"].notna().any():
		st.subheader("Themes Overview")
		topic_counts = filtered_df["topic"].fillna("Outliers/Misc").value_counts().reset_index()
		topic_counts.columns = ["topic", "count"]
		# Limit to top 12 for readability
		topic_counts_top = topic_counts.head(12)
		col_t1, col_t2 = st.columns(2)
		with col_t1:
			fig_topics_bar = px.bar(topic_counts_top, x="count", y="topic", orientation="h")
			fig_topics_bar.update_layout(margin=dict(t=10, l=0, r=0, b=0), height=500)
			st.plotly_chart(fig_topics_bar, use_container_width=True)
		with col_t2:
			fig_topics_pie = px.pie(topic_counts_top, names="topic", values="count")
			fig_topics_pie.update_layout(margin=dict(t=10, l=0, r=0, b=0))
			st.plotly_chart(fig_topics_pie, use_container_width=True)

with tab_topics:
	st.subheader("Themes & Topics")
	model_path_abs = os.path.join(BASE_DIR, TOPIC_MODEL_PATH)
	info_path_abs = os.path.join(BASE_DIR, TOPIC_INFO_PATH)
	model = load_bertopic_model(model_path_abs)
	topic_info = pd.read_csv(info_path_abs) if os.path.exists(info_path_abs) else pd.DataFrame()

	if model is None or topic_info.empty or "topic" not in filtered_df.columns:
		st.info("Run topic modeling to enable interactive topic exploration.")
		# Fallback: show a general word cloud over cleaned text
		tokens = " ".join(filtered_df.get("cleaned_review", pd.Series([])).astype(str).tolist()).split()
		freq = pd.Series(tokens).value_counts().head(100).to_dict() if tokens else {}
		wc_img = render_theme_wordcloud(freq)
		st.image(wc_img, caption="Overall Word Cloud", use_column_width=True)
	else:
		# Topic distribution bar
		st.plotly_chart(plot_topic_distribution(filtered_df), use_container_width=True)
		# Per-topic sentiment distribution
		if "sentiment" in filtered_df.columns:
			st.subheader("Sentiment by Topic")
			pivot = filtered_df.pivot_table(index="topic", columns="sentiment", values="review_text", aggfunc="count", fill_value=0)
			pivot = pivot.reset_index().rename_axis(None, axis=1)
			fig = px.bar(pivot, x="topic", y=[c for c in pivot.columns if c != "topic"], barmode="group")
			fig.update_layout(xaxis_title="Topic", yaxis_title="Count", height=500)
			st.plotly_chart(fig, use_container_width=True)
		# Interactive topic map
		with st.expander("Interactive Topic Map"):
			fig_map = model.visualize_topics()
			st.plotly_chart(fig_map, use_container_width=True)
		with st.expander("Topic Hierarchy"):
			fig_h = None
			try:
				fig_h = model.visualize_hierarchy()
			except Exception:
				fig_h = None
			if fig_h is not None:
				st.plotly_chart(fig_h, use_container_width=True)
			else:
				st.caption("Hierarchy view not available in this environment.")
		# Per-topic word cloud
		valid_topics = topic_info[topic_info['Topic'] != -1]['Topic'].tolist() if 'Topic' in topic_info.columns else []
		sel_topic = st.selectbox("Select Topic for Word Cloud", options=valid_topics)
		if sel_topic is not None:
			wc = render_topic_wordcloud(model, int(sel_topic))
			st.image(wc, caption=f"Word Cloud for Topic {sel_topic}", use_column_width=True)

with tab_reviews:
	st.subheader("Browse Reviews")
	cols = [c for c in ["date", "rating", "sentiment", "review_text", "user", "topic"] if c in filtered_df.columns]
	st.dataframe(
		filtered_df[cols].sort_values(cols[0], ascending=False) if cols else filtered_df,
		hide_index=True,
		height=500,
	)
	st.download_button(
		label="Download filtered CSV",
		data=filtered_df.to_csv(index=False).encode("utf-8"),
		file_name="telebirr_reviews_filtered.csv",
		mime="text/csv",
	)

st.caption("Data source: Google Play reviews for cn.tydic.ethiopay. Sentiment via VADER/HF; Topics via BERTopic.")
