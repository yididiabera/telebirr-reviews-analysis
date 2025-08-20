import os
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from langdetect import detect, DetectorFactory
import emoji

# Ensure reproducibility in langdetect
DetectorFactory.seed = 42

# Download required NLTK data
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download('punkt', quiet=True)

# Initialize helpers
lemmatizer = WordNetLemmatizer()
stop_words_en = set(stopwords.words("english"))

# Custom stopwords to remove
custom_stopwords = {"app", "application"}

# Amharic stopwords
stop_words_am = set([
    "እና", "ነው", "እዚህ", "ላይ", "እስከ", "የሚ", "ያለ", "አንድ", "ወደ", "ከ", "በ", "ለ",
    "ውስጥ", "እጅግ", "ብቻ", "እንደ", "ይህ", "ያ", "እነዚህ", "እነዚያ", "ማድረግ", "ነበር",
    "እባክዎ", "እባክህ", "እባክሽ", "እንዲ", "እንዳይ", "የኔ", "ያንተ", "ያንቺ", "የኛ", "በጣም", "እጅግ", "ነው", "እና", "ውስጥ", "ላይ"
])

def _contains_amharic(text: str) -> bool:
    """Check if text contains Amharic characters."""
    return any('\u1200' <= ch <= '\u137F' for ch in text)

def handle_contractions(text: str) -> str:
    """Handle English contractions"""
    if not isinstance(text, str) or not text.strip():
        return ""
    
    contraction_patterns = [
        (r"n['′]t\b", " not"),        # isn't → is not
        (r"['′]s\b", " is"),          # it's → it is
        (r"['′]re\b", " are"),        # you're → you are
        (r"['′]ve\b", " have"),       # I've → I have
        (r"['′]ll\b", " will"),       # I'll → I will
        (r"['′]d\b", " would"),       # I'd → I would
        (r"['′]m\b", " am"),          # I'm → I am
        (r"don['′]t\b", "do not"),    # don't → do not
        (r"doesn['′]t\b", "does not"), # doesn't → does not
        (r"didn['′]t\b", "did not"),  # didn't → did not
        (r"can['′]t\b", "cannot"),    # FIXED: can't → cannot (not "ca not")
        (r"won['′]t\b", "will not"),  # won't → will not
        (r"couldn['′]t\b", "could not"), # couldn't → could not
        (r"shouldn['′]t\b", "should not"), # shouldn't → should not
 
    ]
    
    for pattern, replacement in contraction_patterns:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    return text

def normalize_numbers(text: str) -> str:
    """Normalize numbers and special patterns"""
    text = handle_contractions(text)
    
    # Handle numbers with plus signs
    text = re.sub(r"(\d+)\+", r"\1plus", text)
    
    # Handle ratings like "5 out of 5"
    text = re.sub(r"(\d+)\s*out of\s*(\d+)", r"\1outof\2", text)
    
    return text

def lowercase(text: str) -> str:
    """Convert to lowercase"""
    text = normalize_numbers(text)
    return text.lower()

def handle_emojis(text: str) -> str:
    """Convert emojis to text descriptions"""
    text = lowercase(text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    return text

def handle_urls_emails_mentions(text: str) -> str:
    """Handle URLs, emails, mentions, and hashtags"""
    text = handle_emojis(text)
    
    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    
    # Handle emails - use consistent replacement
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " email ", text)
    
    # Handle mentions and hashtags
    text = re.sub(r"#([A-Za-z0-9_]+)", r" \1 ", text)
    text = re.sub(r"@([A-Za-z0-9_]+)", r" \1 ", text)
    
    return text

def remove_punctuation(text: str) -> str:
    """Remove punctuation while preserving Amharic"""
    text = handle_urls_emails_mentions(text)
    text = re.sub(r"[^\w\s\u1200-\u137F]", " ", text)
    return text

def normalize_whitespace(text: str) -> str:
    """Normalize whitespace"""
    text = remove_punctuation(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def normalize_amharic_light(token: str) -> str:
    """Light normalization for Amharic tokens"""
    if not _contains_amharic(token):
        return token
    
    original = token
    
    # Common Amharic suffixes to remove (in order of specificity)
    suffix_patterns = [
        (r"ነት$", ""),    # Abstract noun suffix: ጥሩነት → ጥሩ
        (r"ዎች$", ""),    # Plural suffix: ተማሪዎች → ተማሪ  
        (r"ች$", ""),      # Plural suffix (alternative): መጻሕፍቶች → መጻሕፍ
        (r"ን$", ""),      # Object marker suffix
        (r"ው$", ""),      # Definite article suffix
        (r"ዎ$", ""),      # Possessive suffix
        (r"ም$", ""),      # And/also suffix
    ]
    
    # Common prefixes to remove
    prefix_patterns = [
        (r"^የ", ""),      # Genitive prefix: የቤት → ቤት
        (r"^በ", ""),      # Instrumental prefix
        (r"^ከ", ""),      # From prefix
        (r"^ለ", ""),      # For prefix
    ]
    
    # Apply transformations
    normalized = token
    
    # Remove suffixes first
    for pattern, replacement in suffix_patterns:
        normalized = re.sub(pattern, replacement, normalized)
    
    # Then remove prefixes
    for pattern, replacement in prefix_patterns:
        normalized = re.sub(pattern, replacement, normalized)
    
    # Only return normalized if it's still meaningful (2+ characters)
    if len(normalized) >= 2 and normalized != original:
        return normalized
    
    return original

def tokenize(text: str) -> list:
    """Tokenize text"""
    text = normalize_whitespace(text)
    return text.split()

def remove_stopwords(tokens: list) -> list:
    """Remove stopwords from both languages"""
    clean_tokens = []
    for token in tokens:
        # Skip English stopwords and custom stopwords
        if (not _contains_amharic(token) and 
            (token in stop_words_en or token in custom_stopwords or len(token) <= 2)):
            continue
        
        # Skip Amharic stopwords
        if _contains_amharic(token) and token in stop_words_am:
            continue
            
        clean_tokens.append(token)
    return clean_tokens

def lemmatize(tokens: list) -> list:
    """Lemmatize English tokens and normalize Amharic"""
    clean_tokens = []
    for token in tokens:
        if not _contains_amharic(token):
            # Lemmatize English words
            if token == "are":
                clean_tokens.append("be")
            elif token == "is":
                clean_tokens.append("be")
            elif token == "was":
                clean_tokens.append("be")
            elif token == "were":
                clean_tokens.append("be")
            elif token == "has":
                clean_tokens.append("have")
            elif token == "had":
                clean_tokens.append("have")
            else:
                clean_tokens.append(lemmatizer.lemmatize(token))
        else:
            # Light normalization for Amharic
            clean_tokens.append(normalize_amharic_light(token))
    return clean_tokens

def clean_text(text: str) -> str:
    """Final integrated cleaning function"""
    text = normalize_whitespace(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    tokens = lemmatize(tokens)
    return " ".join(tokens)

def preprocess_dataframe(df: pd.DataFrame, text_col: str = "review_text") -> pd.DataFrame:
    """Apply cleaning to dataframe of reviews."""
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found in dataframe")

    df = df.copy()
    df["cleaned_review"] = df[text_col].apply(clean_text)
    return df



def test_functions():
    """Test the cleaning functions with all sample texts combined into one."""
    
    test_texts = [
        "Telebirr is AMAZING! 👍 I love this app - it's so easy to use ጥሩነት ያለው! But sometimes it has bugs 😤",
        "Check out https://telebirr.com #bestapp @user123 - My rating: 100+ stars ⭐⭐⭐ for great service!",
        "ተማሪዎች love the simplicity and አማርኛ support is excellent. መጻሕፍቶች work well! 💯",
        "App is not working properly 😡 and መጻሕፍቶች don't load. Very frustrating! 💔",
        "እና ነው እዚህ ላይ እስከ - testing Amharic stopwords"
    ]

    # Join all texts into a single string (input)
    combined_input = " ".join(test_texts)
    
    print("=== COMBINED INPUT ===")
    print(f"'{combined_input}'\n")

    # Apply all cleaning steps to the single, combined input
    after_contractions = handle_contractions(combined_input)
    after_numbers = normalize_numbers(after_contractions)
    after_emojis = handle_emojis(after_numbers)
    after_urls_mentions = handle_urls_emails_mentions(after_emojis)
    final_cleaned = clean_text(after_urls_mentions)

    print("-" * 50 + "\n")
    print(final_cleaned)



def main():
    """Main function with testing option"""
    # test_functions()
    
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    input_path = os.path.join(base_dir, "data", "reviews.csv")
    output_path = os.path.join(base_dir, "data", "reviews_cleaned.csv")

    if not os.path.exists(input_path):
        print(f"Input file not found: {input_path}")
        return 0

    print("\nProcessing data file...")
    df = pd.read_csv(input_path)
    df_clean = preprocess_dataframe(df)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_clean.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Saved cleaned data → {output_path}")
        
    return 0

if __name__ == "__main__":
    exit(main())