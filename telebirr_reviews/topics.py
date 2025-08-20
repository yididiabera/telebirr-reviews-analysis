import os
import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from nltk.corpus import stopwords

# Make sure required resources are downloaded
nltk.download('stopwords', quiet=True)

def main():
	# -----------------------
	# 1. Set up proper paths
	# -----------------------
	base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
	input_path = os.path.join(base_dir, "data", "reviews_cleaned.csv")
	output_path = os.path.join(base_dir, "data", "reviews_with_topics.csv")
	topic_info_path = os.path.join(base_dir, "data", "topic_info.csv")
	model_path = os.path.join(base_dir, "data", "bertopic_model.pkl")
	
	# Check if cleaned data exists
	if not os.path.exists(input_path):
		print(f"❌ Error: Preprocessed data not found at {input_path}")
		print("Please run the sentiment analysis script first.")
		return 1
	
	print("📊 Loading cleaned reviews...")
	df = pd.read_csv(input_path)
	print(f"✅ Loaded {len(df)} reviews from {input_path}")
	
	# Check if we have data to analyze
	if df.empty:
		print("❌ No data to analyze. The cleaned file is empty.")
		return 1
	
	# Filter out empty reviews
	texts = df["cleaned_review"].fillna("").astype(str).str.strip()
	texts = [t for t in texts if t]
	if not texts:
		print("❌ No valid text data to analyze.")
		return 1
	
	print(f"🔍 Analyzing {len(texts)} non-empty reviews...")
	
	# -----------------------
	# 2. Prepare stop words
	# -----------------------
	stop_words = stopwords.words("english") + [
		"telebirr", "app", "service", "ethiopia", "ethiopian",
		"please", "thank", "thanks", "hello", "hi", "good",
		"great", "nice", "bad", "worst", "problem", "issue"
	]
	
	# -----------------------
	# 3. Initialize BERTopic with transformer embeddings
	# -----------------------
	print("🔧 Initializing BERTopic with transformer embeddings...")
	
	try:
		# Step 1: Embedding model - lightweight English-friendly model
		embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
		
		# Step 2: Reduce dimensionality
		umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)
		
		# Step 3: Cluster reduced embeddings (smaller clusters to avoid all-outliers)
		hdbscan_model = HDBSCAN(min_cluster_size=5, min_samples=1, metric='euclidean', cluster_selection_method='eom')
		
		# Step 4: Tokenize topics
		vectorizer_model = CountVectorizer(
			stop_words=stop_words,
			ngram_range=(1, 2),
			min_df=2,
			max_df=0.8
		)
		
		# Initialize BERTopic (no probabilities to avoid failures)
		topic_model = BERTopic(
			embedding_model=embedding_model,
			umap_model=umap_model,
			hdbscan_model=hdbscan_model,
			vectorizer_model=vectorizer_model,
			language="english",
			calculate_probabilities=False,
			verbose=True
		)
		
	except Exception as e:
		print(f"❌ Failed to initialize BERTopic: {e}")
		return 1
	
	# -----------------------
	# 4. Fit the model and get topics
	# -----------------------
	print("🧠 Training BERTopic model (this may take a while)...")
	
	try:
		topics, _ = topic_model.fit_transform(texts)
		
		# Get topic info
		topic_info = topic_model.get_topic_info()
		if topic_info is None or topic_info.empty:
			print("❌ No topics found. Try adjusting parameters or ensure sufficient data.")
			return 1
		
		print(f"\n✅ Discovered {len(topic_info) - 1} topics")  # -1 for outlier topic
		
		# -----------------------
		# 5. Assign topics to dataframe
		# -----------------------
		assignments = []
		for t in topics:
			if t == -1:
				assignments.append("Outliers/Misc")
			else:
				words = topic_model.get_topic(t)
				if words:
					label = f"Topic_{t}: {'_'.join([w for w, _ in words[:3]])}"
				else:
					label = f"Topic_{t}"
				assignments.append(label)
		
		# Fill back into df aligning non-empty texts only
		df_topics = df.copy()
		mask = df_topics["cleaned_review"].fillna("").astype(str).str.strip().astype(bool)
		df_topics.loc[mask, "topic"] = assignments
		
		# -----------------------
		# 6. Save results and model
		# -----------------------
		os.makedirs(os.path.dirname(output_path), exist_ok=True)
		df_topics.to_csv(output_path, index=False, encoding='utf-8')
		topic_info.to_csv(topic_info_path, index=False, encoding='utf-8')
		
		# Save model for visualization
		os.makedirs(os.path.dirname(model_path), exist_ok=True)
		topic_model.save(model_path)
		
		print(f"\n💾 Results saved to: {output_path}")
		print(f"🗂️  Topic info saved to: {topic_info_path}")
		print(f"🧩 Model saved to: {model_path}")
		
		# -----------------------
		# 7. Print summary
		# -----------------------
		print("\n" + "="*60)
		print("✅ TOPIC MODELING COMPLETE")
		print("="*60)
		print(f"Total reviews processed: {len(df_topics)}")
		print(f"Non-empty reviews analyzed: {len(texts)}")
		print(f"Topics discovered: {len(topic_info) - 1}")
		
		print(f"\n📈 Top topics:")
		for _, row in topic_info.head(10).iterrows():
			if row['Topic'] == -1:
				continue
			print(f"   Topic {row['Topic']}: {row['Name']} ({row['Count']})")
			
	except Exception as e:
		print(f"❌ Error during topic modeling: {e}")
		return 1
	
	return 0

if __name__ == "__main__":
	exit_code = main()
	exit(exit_code)