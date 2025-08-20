import os
import argparse
import pandas as pd
from typing import List, Dict, Any
from google_play_scraper import Sort, reviews


def fetch_reviews(app_id: str, lang: str = "am", country: str = "ET", max_reviews: int = 2000) -> List[Dict[str, Any]]:
	all_reviews: List[Dict[str, Any]] = []
	continuation_token = None
	while len(all_reviews) < max_reviews:
		batch, continuation_token = reviews(
			app_id,
			lang=lang,
			country=country,
			sort=Sort.NEWEST,
			count=min(200, max_reviews - len(all_reviews)),
			continuation_token=continuation_token,
		)
		all_reviews.extend(batch)
		if continuation_token is None:
			break
	return all_reviews[:max_reviews]


def normalize_reviews(raw: List[Dict[str, Any]], source_lang: str) -> pd.DataFrame:
	rows = []
	for r in raw:
		rows.append(
			{
				"review_id": r.get("reviewId"),
				"review_text": r.get("content", ""),
				"rating": r.get("score", None),
				"date": r.get("at"),
				"user": r.get("userName", ""),
				"source_lang": source_lang,
			}
		)
	return pd.DataFrame(rows)


def main():
	parser = argparse.ArgumentParser(description="Scrape Google Play reviews and save to CSV")
	parser.add_argument("--app-id", required=True, help="Google Play app id, e.g., cn.tydic.ethiopay")
	parser.add_argument("--max", type=int, default=2000, help="Maximum number of reviews to fetch per language")
	parser.add_argument("--lang", default="am", help="Language code, default 'am' (ignored if --langs provided)")
	parser.add_argument("--langs", default=None, help="Comma-separated list of language codes, e.g., 'am,en'")
	parser.add_argument("--max-per-lang", default=None, help="Per-language maxima, e.g., 'am:50,en:2000'")
	parser.add_argument("--country", default="ET", help="Country code, default 'ET'")
	parser.add_argument("--out", default=os.path.join("data", "reviews.csv"), help="Output CSV path")
	args = parser.parse_args()

	langs: List[str]
	if args.langs:
		langs = [x.strip() for x in args.langs.split(",") if x.strip()]
	else:
		langs = [args.lang]

	# Parse per-language maxima if provided
	per_lang_max: Dict[str, int] = {}
	if args.max_per_lang:
		pairs = [p for p in args.max_per_lang.split(",") if ":" in p]
		for p in pairs:
			lg, val = p.split(":", 1)
			lg = lg.strip()
			try:
				per_lang_max[lg] = int(val.strip())
			except ValueError:
				pass
	# Default: if both am and en requested and no explicit per-lang provided, use en=2000, am=50
	if not per_lang_max and set(["am", "en"]).issubset(set(langs)):
		per_lang_max = {"en": 2000, "am": 50}

	all_frames: List[pd.DataFrame] = []
	for lg in langs:
		lang_max = per_lang_max.get(lg, args.max)
		print(f"Fetching up to {lang_max} reviews for lang='{lg}', country='{args.country}'...")
		raw = fetch_reviews(args.app_id, lang=lg, country=args.country, max_reviews=lang_max)
		df_lang = normalize_reviews(raw, source_lang=lg)
		all_frames.append(df_lang)

	df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
	# Deduplicate by review_id when available
	if not df.empty and "review_id" in df.columns:
		df = df.drop_duplicates(subset=["review_id"]).reset_index(drop=True)

	os.makedirs(os.path.dirname(args.out), exist_ok=True)
	df.to_csv(args.out, index=False)
	print(f"Saved {len(df)} reviews to {args.out}")


if __name__ == "__main__":
	main()
