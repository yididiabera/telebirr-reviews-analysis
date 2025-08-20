import os
import pandas as pd
from langdetect import detect
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


def main():
    # Set up proper paths
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = os.path.join(base_dir, "data", "reviews_cleaned.csv")
    output_path = os.path.join(base_dir, "data", "reviews_with_sentiment.csv")
    
    # Check if cleaned data exists
    if not os.path.exists(input_path):
        print(f"❌ Error: Preprocessed data not found at {input_path}")
        print("Please run 'python telebirr_reviews/preprocess.py' first to clean the data.")
        return 1
    
    print("📊 Loading preprocessed reviews...")
    df = pd.read_csv(input_path)
    print(f"✅ Loaded {len(df)} reviews from {input_path}")
    
    # Check if we have data to analyze
    if df.empty:
        print("❌ No data to analyze. The cleaned file is empty.")
        return 1
    
    # Initialize analyzers
    print("🔧 Initializing sentiment analyzers...")
    vader = None
    multilingual_model = None
    
    try:
        vader = SentimentIntensityAnalyzer()
        print("✅ VADER initialized successfully")
    except Exception as e:
        print(f"⚠️  Failed to initialize VADER: {e}")
    
    # Try multilingual models in order of preference
    model_preference = [
        "cardiffnlp/twitter-xlm-roberta-base-sentiment",
        "nlptown/bert-base-multilingual-uncased-sentiment"
    ]
    
    for model_name in model_preference:
        try:
            print(f"🔄 Attempting to load: {model_name}")
            multilingual_model = pipeline("sentiment-analysis", model=model_name)
            print(f"✅ Successfully loaded: {model_name}")
            break
        except Exception as e:
            print(f"⚠️  {model_name} unavailable: {e}")
            multilingual_model = None
    
    if vader is None and multilingual_model is None:
        print("❌ Failed to initialize any sentiment analyzer.")
        return 1

    def map_sentiment_label(result, model_name):
        """Map Hugging Face model outputs to consistent sentiment labels"""
        label = result.get("label", "").lower()
        score = float(result.get("score", 0.0))
        
        if "cardiffnlp" in model_name:
            if "positive" in label:
                return "positive", score
            elif "negative" in label:
                return "negative", score
            else:
                return "neutral", score
        
        elif "nlptown" in model_name:
            # Handle star ratings (1-5 stars)
            if label.startswith(('1', '2')):
                return "negative", score
            elif label.startswith('3'):
                return "neutral", score
            elif label.startswith(('4', '5')):
                return "positive", score
        
        # Default fallback
        return "neutral", score

    def analyze_sentiment(text):
        if not isinstance(text, str) or not text.strip():
            return "unknown", "neutral", 0.0
            
        try:
            lang = detect(text)
        except Exception:
            lang = "unknown"

        # Use VADER for English if available
        if lang == "en" and vader is not None:
            score = vader.polarity_scores(text)["compound"]
            if score >= 0.05:
                sentiment = "positive"
            elif score <= -0.05:
                sentiment = "negative"
            else:
                sentiment = "neutral"
            return lang, sentiment, score

        # Use multilingual model for other languages including Amharic
        if multilingual_model is not None:
            try:
                result = multilingual_model(text[:512])[0]  # Limit input length
                sentiment, score = map_sentiment_label(result, str(multilingual_model.model.name_or_path))
                return lang, sentiment, score
            except Exception as e:
                print(f"⚠️  Error with multilingual model: {e}")
                # Continue to fallback

        # Fallback to VADER if available
        if vader is not None:
            score = vader.polarity_scores(text)["compound"]
            if score >= 0.05:
                sentiment = "positive"
            elif score <= -0.05:
                sentiment = "negative"
            else:
                sentiment = "neutral"
            return lang, sentiment, score
        
        # Ultimate fallback
        return lang, "unknown", 0.0

    # Apply sentiment analysis
    print("🧠 Analyzing sentiment (this may take a while)...")
    results = []
    for i, text in enumerate(df["cleaned_review"]):
        if i % 100 == 0 and i > 0:
            print(f"   Processed {i}/{len(df)} reviews...")
        results.append(analyze_sentiment(text))
    
    # Add results to dataframe
    df[["lang", "sentiment", "score"]] = pd.DataFrame(results, index=df.index)
    
    # Save results
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")
    
    # Print summary
    print("\n" + "="*50)
    print("✅ SENTIMENT ANALYSIS COMPLETE")
    print("="*50)
    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Total reviews analyzed: {len(df)}")
    
    # Sentiment distribution
    print(f"\n😊 Sentiment distribution:")
    sentiment_counts = df["sentiment"].value_counts()
    for sentiment, count in sentiment_counts.items():
        print(f"   {sentiment}: {count}")
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)