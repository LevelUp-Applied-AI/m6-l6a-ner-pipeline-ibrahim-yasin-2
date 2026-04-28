"""
Module 6 Week A — Lab: NER Pipeline
"""

import unicodedata
import pandas as pd
import spacy
from transformers import pipeline as hf_pipeline


def load_data(filepath="data/climate_articles.csv"):
    df = pd.read_csv(filepath)
    return df


def explore_data(df):
    shape = df.shape
    lang_counts = df["language"].value_counts().to_dict()
    category_counts = df["category"].value_counts().to_dict()

    text_lengths = df["text"].astype(str).apply(lambda x: len(x.split()))

    text_length_stats = {
        "mean": text_lengths.mean(),
        "min": text_lengths.min(),
        "max": text_lengths.max()
    }

    return {
        "shape": shape,
        "lang_counts": lang_counts,
        "category_counts": category_counts,
        "text_length_stats": text_length_stats
    }


def preprocess_text(text, nlp):
    text = unicodedata.normalize("NFC", text)
    doc = nlp(text)

    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space
    ]

    return tokens


def extract_spacy_entities(df, nlp):
    english_df = df[df["language"] == "en"]
    rows = []

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        doc = nlp(text)

        for ent in doc.ents:
            rows.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(
        rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"]
    )


def extract_hf_entities(df, ner_pipeline):
    english_df = df[df["language"] == "en"]
    rows = []

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        predictions = ner_pipeline(text)
        current_entity = None

        for pred in predictions:
            label = pred["entity"]
            word = pred["word"]
            start = pred["start"]
            end = pred["end"]

            clean_label = label.replace("B-", "").replace("I-", "")

            if word.startswith("##") and current_entity is not None:
                current_entity["entity_text"] += word.replace("##", "")
                current_entity["end_char"] = end

            elif label.startswith("I-") and current_entity is not None:
                current_entity["entity_text"] += " " + word
                current_entity["end_char"] = end

            else:
                if current_entity is not None:
                    rows.append(current_entity)

                current_entity = {
                    "text_id": text_id,
                    "entity_text": word,
                    "entity_label": clean_label,
                    "start_char": start,
                    "end_char": end
                }

        if current_entity is not None:
            rows.append(current_entity)

    return pd.DataFrame(
        rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"]
    )


def compare_ner_outputs(spacy_df, hf_df):
    total_spacy = len(spacy_df)
    total_hf = len(hf_df)

    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()

    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    both = spacy_set & hf_set
    spacy_only = spacy_set - hf_set
    hf_only = hf_set - spacy_set

    print("=== NER Comparison Summary ===")
    print(f"Total spaCy entities: {total_spacy}")
    print(f"Total HF entities: {total_hf}")
    print(f"Entities found by both: {len(both)}")
    print(f"spaCy only: {len(spacy_only)}")
    print(f"HF only: {len(hf_only)}")

    return {
        "spacy_counts": spacy_counts,
        "hf_counts": hf_counts,
        "total_spacy": total_spacy,
        "total_hf": total_hf,
        "both": both,
        "spacy_only": spacy_only,
        "hf_only": hf_only
    }


def evaluate_ner(predicted_df, gold_df):
    predicted_df = predicted_df.copy()
    gold_df = gold_df.copy()

    predicted_df["key"] = (
        predicted_df["text_id"].astype(str) + "|"
        + predicted_df["entity_text"].astype(str) + "|"
        + predicted_df["entity_label"].astype(str)
    )

    gold_df["key"] = (
        gold_df["text_id"].astype(str) + "|"
        + gold_df["entity_text"].astype(str) + "|"
        + gold_df["entity_label"].astype(str)
    )

    pred_set = set(predicted_df["key"])
    gold_set = set(gold_df["key"])

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")

    df = load_data()

    summary = explore_data(df)
    print(f"Shape: {summary['shape']}")
    print(f"Languages: {summary['lang_counts']}")
    print(f"Categories: {summary['category_counts']}")
    print(f"Text length (words): {summary['text_length_stats']}")

    sample_row = df[df["language"] == "en"].iloc[0]
    sample_tokens = preprocess_text(sample_row["text"], nlp)
    print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

    spacy_entities = extract_spacy_entities(df, nlp)
    print(f"\nspaCy entities: {len(spacy_entities)} total")

    hf_entities = extract_hf_entities(df, hf_ner)
    print(f"HF entities: {len(hf_entities)} total")

    comparison = compare_ner_outputs(spacy_entities, hf_entities)
    print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
    print(f"spaCy-only: {len(comparison['spacy_only'])}")
    print(f"HF-only: {len(comparison['hf_only'])}")

    gold = pd.read_csv("data/gold_entities.csv")

    spacy_metrics = evaluate_ner(spacy_entities, gold)
    hf_metrics = evaluate_ner(hf_entities, gold)

    evaluation_table = pd.DataFrame([
        {
            "model": "spaCy",
            "precision": spacy_metrics["precision"],
            "recall": spacy_metrics["recall"],
            "f1": spacy_metrics["f1"]
        },
        {
            "model": "Hugging Face",
            "precision": hf_metrics["precision"],
            "recall": hf_metrics["recall"],
            "f1": hf_metrics["f1"]
        }
    ])

    print("\n=== Evaluation Comparison ===")
    print(evaluation_table.to_string(index=False))