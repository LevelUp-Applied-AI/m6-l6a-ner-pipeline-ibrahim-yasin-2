import os
import pandas as pd
import spacy
from transformers import pipeline
from collections import Counter

DATA_PATH = "data/climate_articles.csv"
OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_TEXTS = 20

LABEL_MAP = {
    "PER": "PERSON",
    "PERSON": "PERSON",
    "LOC": "GPE",
    "GPE": "GPE",
    "ORG": "ORG",
    "MISC": "MISC",
}


def load_data(path):
    df = pd.read_csv(path)

    if "language" in df.columns:
        lang_col = "language"
    elif "lang" in df.columns:
        lang_col = "lang"
    else:
        raise ValueError("No language column found. Expected 'language' or 'lang'.")

    if "text" not in df.columns:
        raise ValueError("No text column found.")

    return df, lang_col


def word_count(text):
    return len(str(text).split())


def normalize_label(label):
    label = str(label).replace("B-", "").replace("I-", "")
    return LABEL_MAP.get(label, label)


def run_spacy(texts, language):
    nlp = spacy.load("xx_ent_wiki_sm")
    rows = []

    for i, text in enumerate(texts):
        doc = nlp(str(text))
        entities = [
            {
                "language": language,
                "model": "spaCy xx_ent_wiki_sm",
                "text_id": i,
                "entity_text": ent.text,
                "entity_label": normalize_label(ent.label_),
                "word_count": word_count(text),
            }
            for ent in doc.ents
        ]
        rows.extend(entities)

        if len(entities) == 0:
            rows.append({
                "language": language,
                "model": "spaCy xx_ent_wiki_sm",
                "text_id": i,
                "entity_text": None,
                "entity_label": None,
                "word_count": word_count(text),
            })

    return rows


def run_hf(texts, language):
    ner = pipeline(
        "ner",
        model="Davlan/xlm-roberta-base-wikiann-ner",
        aggregation_strategy="simple"
    )

    rows = []

    for i, text in enumerate(texts):
        predictions = ner(str(text)[:2000])

        if len(predictions) == 0:
            rows.append({
                "language": language,
                "model": "HF xlm-roberta-wikiann",
                "text_id": i,
                "entity_text": None,
                "entity_label": None,
                "word_count": word_count(text),
            })
            continue

        for ent in predictions:
            rows.append({
                "language": language,
                "model": "HF xlm-roberta-wikiann",
                "text_id": i,
                "entity_text": ent.get("word"),
                "entity_label": normalize_label(ent.get("entity_group")),
                "word_count": word_count(text),
            })

    return rows


def summarize(results_df):
    valid = results_df.dropna(subset=["entity_text", "entity_label"])

    summary_rows = []

    for (language, model), group in results_df.groupby(["language", "model"]):
        valid_group = group.dropna(subset=["entity_text", "entity_label"])

        total_entities = len(valid_group)
        total_words = group.drop_duplicates("text_id")["word_count"].sum()
        density = (total_entities / total_words) * 100 if total_words > 0 else 0

        label_counts = Counter(valid_group["entity_label"])
        examples = valid_group[["entity_text", "entity_label"]].head(3)

        no_entity_texts = (
            group.groupby("text_id")["entity_text"]
            .apply(lambda x: x.notna().sum() == 0)
            .sum()
        )

        total_texts = group["text_id"].nunique()
        no_entity_rate = no_entity_texts / total_texts if total_texts > 0 else 0

        summary_rows.append({
            "language": language,
            "model": model,
            "total_entities": total_entities,
            "entity_density_per_100_words": round(density, 2),
            "entity_counts_by_type": dict(label_counts),
            "example_entities": examples.to_dict("records"),
            "no_entities_rate": round(no_entity_rate, 2),
        })

    return pd.DataFrame(summary_rows)


def main():
    df, lang_col = load_data(DATA_PATH)

    english_texts = df[df[lang_col] == "en"]["text"].dropna().head(N_TEXTS).tolist()
    arabic_texts = df[df[lang_col] == "ar"]["text"].dropna().head(N_TEXTS).tolist()

    print(f"English texts: {len(english_texts)}")
    print(f"Arabic texts: {len(arabic_texts)}")

    all_rows = []

    all_rows.extend(run_spacy(english_texts, "English"))
    all_rows.extend(run_spacy(arabic_texts, "Arabic"))
    all_rows.extend(run_hf(english_texts, "English"))
    all_rows.extend(run_hf(arabic_texts, "Arabic"))

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv(f"{OUTPUT_DIR}/multilingual_ner_entities.csv", index=False)

    summary_df = summarize(results_df)
    summary_df.to_csv(f"{OUTPUT_DIR}/multilingual_ner_comparison.csv", index=False)

    print("\n=== Multilingual NER Comparison ===")
    print(summary_df.to_string(index=False))

    print("\nSaved files:")
    print("results/multilingual_ner_entities.csv")
    print("results/multilingual_ner_comparison.csv")


if __name__ == "__main__":
    main()