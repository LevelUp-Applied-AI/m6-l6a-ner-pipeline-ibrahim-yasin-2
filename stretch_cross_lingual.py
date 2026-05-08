# cross_lingual_mbert_analysis.py

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity


DATA_PATH = "data/climate_articles.csv"
MODEL_NAME = "bert-base-multilingual-cased"
N_PER_LANGUAGE = 10
MAX_LENGTH = 256
RANDOM_STATE = 42


def load_climate_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    required_cols = {"text", "language"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=["text", "language"]).copy()
    df["text"] = df["text"].astype(str)
    df["language"] = df["language"].astype(str)

    return df


def select_bilingual_sample(df: pd.DataFrame, n_per_language: int = 10) -> pd.DataFrame:
    en_df = df[df["language"] == "en"].copy()
    ar_df = df[df["language"] == "ar"].copy()

    if len(en_df) < n_per_language or len(ar_df) < n_per_language:
        raise ValueError("Not enough English or Arabic texts in the dataset.")

    # If category column exists, sample across similar topics as much as possible
    if "category" in df.columns:
        common_categories = sorted(set(en_df["category"]) & set(ar_df["category"]))

        en_parts = []
        ar_parts = []

        for cat in common_categories:
            en_cat = en_df[en_df["category"] == cat]
            ar_cat = ar_df[ar_df["category"] == cat]

            if len(en_parts) < n_per_language and len(en_cat) > 0:
                en_parts.append(en_cat.sample(1, random_state=RANDOM_STATE))

            if len(ar_parts) < n_per_language and len(ar_cat) > 0:
                ar_parts.append(ar_cat.sample(1, random_state=RANDOM_STATE))

        en_sample = pd.concat(en_parts).drop_duplicates().head(n_per_language)
        ar_sample = pd.concat(ar_parts).drop_duplicates().head(n_per_language)

        if len(en_sample) < n_per_language:
            extra = en_df.drop(en_sample.index).sample(
                n_per_language - len(en_sample),
                random_state=RANDOM_STATE
            )
            en_sample = pd.concat([en_sample, extra])

        if len(ar_sample) < n_per_language:
            extra = ar_df.drop(ar_sample.index).sample(
                n_per_language - len(ar_sample),
                random_state=RANDOM_STATE
            )
            ar_sample = pd.concat([ar_sample, extra])

    else:
        en_sample = en_df.sample(n_per_language, random_state=RANDOM_STATE)
        ar_sample = ar_df.sample(n_per_language, random_state=RANDOM_STATE)

    sample = pd.concat([en_sample, ar_sample]).reset_index(drop=True)
    sample["sample_id"] = [
        f"EN_{i+1}" if lang == "en" else f"AR_{i+1}"
        for i, lang in enumerate(sample["language"])
    ]

    return sample


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked_hidden = last_hidden_state * mask
    summed = masked_hidden.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def extract_embeddings(texts, tokenizer, model, max_length: int = 256) -> np.ndarray:
    embeddings = []

    model.eval()

    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )

            outputs = model(**encoded)
            pooled = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            embeddings.append(pooled.squeeze(0).cpu().numpy())

    return np.vstack(embeddings)


def make_labels(sample: pd.DataFrame) -> list[str]:
    labels = []

    for _, row in sample.iterrows():
        short_text = row["text"][:20].replace("\n", " ")
        lang = row["language"].upper()

        if "category" in sample.columns:
            labels.append(f"{lang} | {row['category']} | {short_text}")
        else:
            labels.append(f"{lang} | {short_text}")

    return labels


def plot_similarity_heatmap(sim_matrix: np.ndarray,
                             labels: list[str],
                             output_path: str):

    
    short_labels = [
        label[:25] + "..."
        if len(label) > 25 else label
        for label in labels
    ]

    plt.figure(figsize=(18, 16))

    im = plt.imshow(
        sim_matrix,
        cmap="viridis",
        aspect="auto"
    )

    cbar = plt.colorbar(im)
    cbar.set_label("Cosine Similarity", fontsize=12)

    plt.xticks(
        range(len(short_labels)),
        short_labels,
        rotation=90,
        fontsize=8
    )

    plt.yticks(
        range(len(short_labels)),
        short_labels,
        fontsize=8
    )

    plt.title(
        "Cross-lingual Similarity Heatmap\nEnglish-Arabic Climate Texts",
        fontsize=16,
        pad=20
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=400,
        bbox_inches="tight"
    )

    plt.close()


def summarize_similarity(sample: pd.DataFrame, sim_matrix: np.ndarray) -> pd.DataFrame:
    rows = []

    for i in range(len(sample)):
        for j in range(len(sample)):
            if i >= j:
                continue

            lang_i = sample.loc[i, "language"]
            lang_j = sample.loc[j, "language"]

            if lang_i == lang_j == "en":
                pair_type = "within_english"
            elif lang_i == lang_j == "ar":
                pair_type = "within_arabic"
            else:
                pair_type = "cross_lingual"

            same_category = None
            if "category" in sample.columns:
                same_category = sample.loc[i, "category"] == sample.loc[j, "category"]

            rows.append({
                "text_a_id": sample.loc[i, "sample_id"],
                "text_b_id": sample.loc[j, "sample_id"],
                "lang_a": lang_i,
                "lang_b": lang_j,
                "pair_type": pair_type,
                "same_category": same_category,
                "similarity": sim_matrix[i, j],
                "text_a_preview": sample.loc[i, "text"][:80],
                "text_b_preview": sample.loc[j, "text"][:80],
            })

    return pd.DataFrame(rows).sort_values("similarity", ascending=False)


def main():
    print("Loading data...")
    df = load_climate_data(DATA_PATH)

    print("Selecting bilingual sample...")
    sample = select_bilingual_sample(df, N_PER_LANGUAGE)

    print("Loading multilingual BERT...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)

    print("Extracting embeddings...")
    embeddings = extract_embeddings(
        sample["text"].tolist(),
        tokenizer,
        model,
        max_length=MAX_LENGTH
    )

    print("Computing similarity matrix...")
    sim_matrix = cosine_similarity(embeddings)

    labels = make_labels(sample)

    print("Saving heatmap...")
    plot_similarity_heatmap(
        sim_matrix,
        labels,
        "cross_lingual_mbert_heatmap.png"
    )

    print("Saving selected sample and similarity scores...")
    sample.to_csv("cross_lingual_selected_texts.csv", index=False)

    pairs_df = summarize_similarity(sample, sim_matrix)
    pairs_df.to_csv("cross_lingual_similarity_pairs.csv", index=False)

    print("\nAverage similarity by pair type:")
    print(pairs_df.groupby("pair_type")["similarity"].mean().round(4))

    if "category" in sample.columns:
        print("\nAverage similarity by pair type and same_category:")
        print(
            pairs_df.groupby(["pair_type", "same_category"])["similarity"]
            .mean()
            .round(4)
        )

    print("\nTop 10 cross-lingual pairs:")
    print(
        pairs_df[pairs_df["pair_type"] == "cross_lingual"]
        .head(10)[
            [
                "text_a_id",
                "text_b_id",
                "similarity",
                "same_category",
                "text_a_preview",
                "text_b_preview",
            ]
        ]
    )

    print("\nDone.")
    print("Generated files:")
    print("- cross_lingual_mbert_heatmap.png")
    print("- cross_lingual_selected_texts.csv")
    print("- cross_lingual_similarity_pairs.csv")


if __name__ == "__main__":
    main()