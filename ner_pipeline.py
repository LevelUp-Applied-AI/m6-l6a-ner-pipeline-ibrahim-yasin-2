"""
Module 6 Week A — Lab: NER Pipeline

Build and compare Named Entity Recognition pipelines using spaCy
and Hugging Face on climate-related text data.

Run: python ner_pipeline.py
"""

import unicodedata

import pandas as pd
import numpy as np
import spacy
from transformers import pipeline as hf_pipeline


def load_data(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    # TODO: Load the CSV and return the DataFrame
    df = pd.read_csv(filepath)
    return df


def explore_data(df):
    """Summarize basic corpus statistics.

    Args:
        df: DataFrame returned by load_data.

    Returns:
        Dictionary with keys:
          'shape': tuple (n_rows, n_cols)
          'lang_counts': dict mapping language code -> row count
          'category_counts': dict mapping category -> row count
          'text_length_stats': dict with 'mean', 'min', 'max' word counts
    """
    # shape
    shape = df.shape
    # counts
    lang_counts = df['language'].value_counts().to_dict()
    category_counts = df['category'].value_counts().to_dict()

    # word counts
    text_lengths = df['text'].astype(str).apply(lambda x: len(x.split()))

    text_length_stats = {
        'mean': text_lengths.mean(),
        'min': text_lengths.min(),
        'max': text_lengths.max()
    }

    return {
        'shape': shape,
        'lang_counts': lang_counts,
        'category_counts': category_counts,
        'text_length_stats': text_length_stats
    }

def preprocess_text(text, nlp):
    """Preprocess a single text string for NLP analysis.

    Normalize Unicode, lowercase, remove punctuation, tokenize,
    and lemmatize using the injected spaCy pipeline.

    Args:
        text: Raw text string.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        List of cleaned, lemmatized token strings.
    """
    # TODO: NFC-normalize the text, run it through nlp(), drop
    #       punctuation/whitespace tokens, return lowercased lemmas
    
    text = unicodedata.normalize("NFC", text)

    doc = nlp(text)

    tokens = [
        token.lemma_.lower()
        for token in doc
        if not token.is_punct and not token.is_space
    ]

    return tokens



def extract_spacy_entities(df, nlp):
    """Extract named entities from English texts using spaCy NER.

    Args:
        df: DataFrame with columns id, text, language, ...
        nlp: A loaded spaCy Language object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to English rows, process each text with nlp,
    #       collect entities into rows, return as a DataFrame
    """Extract named entities from English texts using spaCy NER."""
    
    # Filter English texts only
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
    """Extract named entities from English texts using Hugging Face NER.

    Uses the injected HF pipeline (expected: dslim/bert-base-NER).

    Args:
        df: DataFrame with columns id, text, language, ...
        ner_pipeline: A loaded Hugging Face `pipeline('ner', ...)` object.

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    # TODO: Filter df to English rows, run each text through
    #       ner_pipeline, merge ## subword tokens, strip B-/I- prefix
    #       from labels (IOB format), return as a DataFrame
    """Extract named entities from English texts using Hugging Face NER."""
    english_df = df[df["language"] == "en"]
    rows = []

    for _, row in english_df.iterrows():
        text_id = row["id"]
        text = row["text"]

        predictions = ner_pipeline(text)

        current_entity = None

        for pred in predictions:
            label = pred["entity"]          # example: B-ORG
            word = pred["word"]             # example: IP or ##CC
            start = pred["start"]
            end = pred["end"]

            clean_label = label.replace("B-", "").replace("I-", "")

            # Merge subword token like ##CC
            if word.startswith("##") and current_entity is not None:
                current_entity["entity_text"] += word.replace("##", "")
                current_entity["end_char"] = end

            # Continue same entity if I- label
            elif label.startswith("I-") and current_entity is not None:
                current_entity["entity_text"] += " " + word
                current_entity["end_char"] = end

            # Start new entity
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
    """Compare entity extraction results from spaCy and Hugging Face."""

    # Count totals
    total_spacy = len(spacy_df)
    total_hf = len(hf_df)

    # Count entities by label
    spacy_counts = spacy_df["entity_label"].value_counts().to_dict()
    hf_counts = hf_df["entity_label"].value_counts().to_dict()

    # Create sets using (text_id, entity_text)
    spacy_set = set(zip(spacy_df["text_id"], spacy_df["entity_text"]))
    hf_set = set(zip(hf_df["text_id"], hf_df["entity_text"]))

    # Overlap sets
    both = spacy_set & hf_set
    spacy_only = spacy_set - hf_set
    hf_only = hf_set - spacy_set

    # Print summary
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
    """Evaluate NER predictions against gold-standard annotations.

    Computes entity-level precision, recall, and F1. An entity is a
    true positive if both the entity text and label match a gold entry
    for the same text_id.

    Args:
        predicted_df: DataFrame with columns text_id, entity_text,
                      entity_label.
        gold_df: DataFrame with columns text_id, entity_text,
                 entity_label.

    Returns:
        Dictionary with keys: 'precision', 'recall', 'f1' (floats 0-1).
    """
    # TODO: Match predicted entities to gold entities by text_id +
    #       entity_text + entity_label, compute precision/recall/F1
    predicted_df["key"] = (predicted_df["text_id"].astype(str) + "|" +
                           predicted_df["entity_text"] + "|" +
                           predicted_df["entity_label"])
    gold_df["key"] = (gold_df["text_id"].astype(str) + "|" +
                      gold_df["entity_text"] + "|" +
                      gold_df["entity_label"])
    return {
        "precision": len(set(predicted_df["key"]) & set(gold_df["key"])) / len(predicted_df) if len(predicted_df) > 0 else 0.0,
        "recall": len(set(predicted_df["key"]) & set(gold_df["key"])) / len(gold_df) if len(gold_df) > 0 else 0.0,
        "f1": (2 * len(set(predicted_df["key"]) & set(gold_df["key"])) / (len(predicted_df) + len(gold_df))) if (len(predicted_df) + len(gold_df)) > 0 else 0.0
    }


if __name__ == "__main__":
    # Load spaCy and HF models once, reuse across functions
    nlp = spacy.load("en_core_web_sm")
    hf_ner = hf_pipeline("ner", model="dslim/bert-base-NER")

    # Load and explore
    df = load_data()
    if df is not None:
        summary = explore_data(df)
        if summary is not None:
            print(f"Shape: {summary['shape']}")
            print(f"Languages: {summary['lang_counts']}")
            print(f"Categories: {summary['category_counts']}")
            print(f"Text length (words): {summary['text_length_stats']}")

        # Preprocess a sample to verify your function
        sample_row = df[df["language"] == "en"].iloc[0]
        sample_tokens = preprocess_text(sample_row["text"], nlp)
        if sample_tokens is not None:
            print(f"\nSample preprocessed tokens: {sample_tokens[:10]}")

        # spaCy NER across the English corpus
        spacy_entities = extract_spacy_entities(df, nlp)
        if spacy_entities is not None:
            print(f"\nspaCy entities: {len(spacy_entities)} total")

        # HF NER across the English corpus
        hf_entities = extract_hf_entities(df, hf_ner)
        if hf_entities is not None:
            print(f"HF entities: {len(hf_entities)} total")

        # Compare the two systems
        if spacy_entities is not None and hf_entities is not None:
            comparison = compare_ner_outputs(spacy_entities, hf_entities)
            if comparison is not None:
                print(f"\nBoth systems agreed on {len(comparison['both'])} entities")
                print(f"spaCy-only: {len(comparison['spacy_only'])}")
                print(f"HF-only: {len(comparison['hf_only'])}")

        # Evaluate against gold standard
        gold = pd.read_csv("data/gold_entities.csv")
        if spacy_entities is not None:
            metrics = evaluate_ner(spacy_entities, gold)
            if metrics is not None:
                print(f"\nspaCy evaluation: {metrics}")
