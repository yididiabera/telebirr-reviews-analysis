from typing import Dict, Optional, Tuple
import pandas as pd
import plotly.express as px
from wordcloud import WordCloud
from io import BytesIO
from PIL import Image

try:
	from bertopic import BERTopic
except Exception:
	BERTopic = None  # type: ignore


def plot_sentiment_pie(df: pd.DataFrame):
	if df.empty:
		return px.pie(names=["No data"], values=[1], title="Sentiment")
	counts = df["sentiment_label"].value_counts(dropna=False).rename_axis("sentiment").reset_index(name="count")
	fig = px.pie(counts, names="sentiment", values="count", color="sentiment",
				color_discrete_map={
					"positive": "#2ca02c",
					"neutral": "#7f7f7f",
					"negative": "#d62728",
				})
	fig.update_layout(margin=dict(t=10, l=0, r=0, b=0))
	return fig


def plot_sentiment_over_time(df: pd.DataFrame):
	if df.empty or "date" not in df.columns:
		return px.line(title="Sentiment over time")
	df_day = df.copy()
	df_day["date"] = pd.to_datetime(df_day["date"])\
		.dt.floor("D")
	df_day["pos"] = (df_day["sentiment_label"] == "positive").astype(int)
	df_day["neg"] = (df_day["sentiment_label"] == "negative").astype(int)
	df_day["neu"] = (df_day["sentiment_label"] == "neutral").astype(int)
	agg = df_day.groupby("date").agg({"pos": "sum", "neu": "sum", "neg": "sum"}).reset_index()
	fig = px.line(agg, x="date", y=["pos", "neu", "neg"], labels={"value": "Count", "date": "Date"})
	fig.update_layout(margin=dict(t=10, l=0, r=0, b=0), legend_title_text="Sentiment")
	return fig


def render_theme_wordcloud(keywords: Dict[str, float]):
	if not keywords:
		wc = WordCloud(width=1200, height=600, background_color="white").generate("")
	else:
		wc = WordCloud(width=1200, height=600, background_color="white")\
			.generate_from_frequencies(keywords)
	img = wc.to_image()
	buf = BytesIO()
	img.save(buf, format='PNG')
	buf.seek(0)
	return buf.getvalue()

# -------- Topics helpers --------

def load_bertopic_model(model_path: str) -> Optional[BERTopic]:
	if BERTopic is None:
		return None
	try:
		return BERTopic.load(model_path)
	except Exception:
		return None


def plot_topic_distribution(df_with_topics: pd.DataFrame):
	if df_with_topics.empty or "topic" not in df_with_topics.columns:
		return px.bar(title="Topic Distribution")
	counts = df_with_topics["topic"].fillna("Outliers/Misc").value_counts().reset_index()
	counts.columns = ["topic", "count"]
	fig = px.bar(counts, x="count", y="topic", orientation="h")
	fig.update_layout(margin=dict(t=10, l=0, r=0, b=0), height=600)
	return fig


def get_topic_words(topic_model: BERTopic, topic_id: int, top_n: int = 30) -> Dict[str, float]:
	if topic_model is None:
		return {}
	pairs = topic_model.get_topic(topic_id) or []
	# Convert to dict of word->weight
	freqs: Dict[str, float] = {}
	for word, weight in pairs[:top_n]:
		freqs[word] = float(weight)
	return freqs


def render_topic_wordcloud(topic_model: BERTopic, topic_id: int, top_n: int = 50):
	freqs = get_topic_words(topic_model, topic_id, top_n=top_n)
	return render_theme_wordcloud(freqs)


def get_topic_map_figure(topic_model: BERTopic):
	if topic_model is None:
		return None
	try:
		return topic_model.visualize_topics()
	except Exception:
		return None


def get_topic_hierarchy_figure(topic_model: BERTopic):
	if topic_model is None:
		return None
	try:
		return topic_model.visualize_hierarchy()
	except Exception:
		return None
