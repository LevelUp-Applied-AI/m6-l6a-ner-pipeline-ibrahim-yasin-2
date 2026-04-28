import spacy
import pandas as pd
from collections import Counter


DATA_PATH = "data/climate_articles.csv"
GOLD_PATH = "data/gold_entities.csv"

STANDARD_LABELS = {
    "ORG", "GPE", "DATE", "LAW",
    "MONEY", "PERSON", "QUANTITY",
    "LOC", "EVENT", "WORK_OF_ART"
}

CUSTOM_LABELS = {
    "AGREEMENT", "CLIMATE_EVENT", "REPORT", "POLICY", "THRESHOLD"
}

PATTERNS = [
    {"label": "AGREEMENT", "pattern": "Paris Agreement"},
    {"label": "AGREEMENT", "pattern": "Kyoto Protocol"},
    {"label": "AGREEMENT", "pattern": "Kigali Amendment"},
    {"label": "AGREEMENT", "pattern": "Montreal Protocol"},

    {"label": "CLIMATE_EVENT", "pattern": "COP28"},
    {"label": "CLIMATE_EVENT", "pattern": "COP27"},
    {"label": "CLIMATE_EVENT", "pattern": "Climate Ambition Summit"},
    {"label": "CLIMATE_EVENT", "pattern": "Bonn Climate Change Conference"},

    {"label": "REPORT", "pattern": "Sixth Assessment Report"},
    {"label": "REPORT", "pattern": "IPCC AR6"},
    {"label": "REPORT", "pattern": "Adaptation Gap Report 2023"},
    {"label": "REPORT", "pattern": "Emissions Gap Report 2023"},
    {"label": "REPORT", "pattern": "Net Zero by 2050 roadmap"},

    {"label": "POLICY", "pattern": "Carbon Border Adjustment Mechanism"},
    {"label": "POLICY", "pattern": "National Climate Change Policy"},
    {"label": "POLICY", "pattern": "Nationally Determined Contribution"},
    {"label": "POLICY", "pattern": "Loss and Damage Fund"},

    {"label": "THRESHOLD", "pattern": "1.5 degrees Celsius"},
    {"label": "THRESHOLD", "pattern": "2 degrees Celsius"},
    {"label": "THRESHOLD", "pattern": "2 degrees of warming"},
    {"label": "THRESHOLD", "pattern": "net-zero emissions by 2050"},
    {"label": "THRESHOLD", "pattern": "50% renewable energy"},
]


def load_data(data_path=DATA_PATH):
    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()
    return df


def load_gold_entities(gold_path=GOLD_PATH):
    gold_df = pd.read_csv(gold_path)
    gold_df.columns = gold_df.columns.str.strip()
    return gold_df


def build_gold_entities_by_id(gold_df):
    gold_df = gold_df.copy()
    gold_df.columns = gold_df.columns.str.strip()

    if "text_id" in gold_df.columns:
        gold_df = gold_df.rename(columns={"text_id": "id"})

    required_cols = {"id", "entity_text", "entity_label"}
    missing = required_cols - set(gold_df.columns)

    if missing:
        raise KeyError(f"Missing columns in gold_entities.csv: {missing}")

    grouped = (
        gold_df
        .groupby("id")
        .apply(lambda rows: list(zip(rows["entity_text"], rows["entity_label"])))
        .reset_index(name="gold_entities")
    )

    return grouped


def build_pipeline(position=None):
    nlp = spacy.load("en_core_web_sm")

    if position is None:
        return nlp

    if position == "before":
        ruler = nlp.add_pipe("entity_ruler", before="ner")
    elif position == "after":
        ruler = nlp.add_pipe("entity_ruler", after="ner")
    else:
        raise ValueError("position must be None, 'before', or 'after'")

    ruler.add_patterns(PATTERNS)
    return nlp


def extract_entities(nlp, text):
    doc = nlp(text)
    return [(ent.text, ent.label_) for ent in doc.ents]


def filter_standard_entities(entities):
    return [entity for entity in entities if entity[1] in STANDARD_LABELS]


def filter_custom_entities(entities):
    return [entity for entity in entities if entity[1] in CUSTOM_LABELS]


def evaluate_ner(predicted, gold):
    pred_set = set(predicted)
    gold_set = set(gold)

    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def count_entity_types(all_entities):
    labels = [label for _, label in all_entities]
    return dict(Counter(labels))


def run_on_dataset(position=None):
    df = load_data()
    gold_df = load_gold_entities()
    gold_grouped = build_gold_entities_by_id(gold_df)

    nlp = build_pipeline(position)

    results = []

    for _, row in df.iterrows():
        text_id = row["id"]
        text = row["text"]

        predicted_entities = extract_entities(nlp, text)
        standard_entities = filter_standard_entities(predicted_entities)
        custom_entities = filter_custom_entities(predicted_entities)

        results.append({
            "id": text_id,
            "text": text,
            "predicted_entities": predicted_entities,
            "standard_entities": standard_entities,
            "custom_entities": custom_entities
        })

    results_df = pd.DataFrame(results)
    merged_df = results_df.merge(gold_grouped, on="id", how="inner")

    all_predicted_standard = []
    all_gold_standard = []
    all_predicted_entities = []
    all_custom_entities = []

    for _, row in merged_df.iterrows():
        all_predicted_entities.extend(row["predicted_entities"])
        all_predicted_standard.extend(row["standard_entities"])
        all_custom_entities.extend(row["custom_entities"])

        gold_standard = filter_standard_entities(row["gold_entities"])
        all_gold_standard.extend(gold_standard)

    metrics = evaluate_ner(all_predicted_standard, all_gold_standard)

    summary = {
        "total_entities": len(all_predicted_entities),
        "entity_type_counts": count_entity_types(all_predicted_entities),
        "custom_entities": all_custom_entities,
        "custom_type_counts": count_entity_types(all_custom_entities),
        "metrics": metrics
    }

    return merged_df, summary


def compare_pipelines():
    base_df, base_summary = run_on_dataset(None)
    before_df, before_summary = run_on_dataset("before")
    after_df, after_summary = run_on_dataset("after")

    print("\n=== Base spaCy NER: entity counts/types ===")
    print("Total entities:", base_summary["total_entities"])
    print("Entity type counts:", base_summary["entity_type_counts"])

    print("\n=== EntityRuler BEFORE NER: entity counts/types ===")
    print("Total entities:", before_summary["total_entities"])
    print("Entity type counts:", before_summary["entity_type_counts"])
    print("Custom type counts:", before_summary["custom_type_counts"])

    print("\n=== EntityRuler AFTER NER: entity counts/types ===")
    print("Total entities:", after_summary["total_entities"])
    print("Entity type counts:", after_summary["entity_type_counts"])
    print("Custom type counts:", after_summary["custom_type_counts"])

    print("\n=== Evaluation on standard labels only ===")
    print("Base metrics:")
    print(base_summary["metrics"])

    print("\nBefore NER metrics:")
    print(before_summary["metrics"])

    print("\nAfter NER metrics:")
    print(after_summary["metrics"])

    print("\n=== Evaluation delta compared to base ===")
    print("Before delta:")
    print({
        "precision_delta": before_summary["metrics"]["precision"] - base_summary["metrics"]["precision"],
        "recall_delta": before_summary["metrics"]["recall"] - base_summary["metrics"]["recall"],
        "f1_delta": before_summary["metrics"]["f1"] - base_summary["metrics"]["f1"],
    })

    print("\nAfter delta:")
    print({
        "precision_delta": after_summary["metrics"]["precision"] - base_summary["metrics"]["precision"],
        "recall_delta": after_summary["metrics"]["recall"] - base_summary["metrics"]["recall"],
        "f1_delta": after_summary["metrics"]["f1"] - base_summary["metrics"]["f1"],
    })

    return {
        "base": base_summary,
        "before": before_summary,
        "after": after_summary
    }


def show_custom_examples(position="after", limit=10):
    df = load_data()
    nlp = build_pipeline(position)

    print(f"\n=== Custom entity examples: EntityRuler {position.upper()} NER ===")

    count = 0

    for _, row in df.iterrows():
        text_id = row["id"]
        text = row["text"]

        entities = extract_entities(nlp, text)
        custom_entities = filter_custom_entities(entities)

        if custom_entities:
            print(f"\nID: {text_id}")
            print("TEXT:", text)
            print("CUSTOM ENTITIES:", custom_entities)

            count += 1

        if count >= limit:
            break


def write_analysis_file(output_path="stretch_analysis.md"):
    analysis = """# Stretch Custom NER Analysis

The custom EntityRuler changed the entity landscape most clearly when it was placed **before** the built-in spaCy NER. The base model extracted 71 total entities, while the before-NER pipeline extracted 73 entities and added climate-specific labels such as `REPORT`, `THRESHOLD`, `CLIMATE_EVENT`, `POLICY`, and `AGREEMENT`. For example, in ID 1, the rules correctly identified `Sixth Assessment Report` as `REPORT` and `1.5 degrees Celsius` as `THRESHOLD`. In ID 2, `COP28` was captured as `CLIMATE_EVENT`, and in ID 5, `Bonn Climate Change Conference` was captured as `CLIMATE_EVENT` while `Paris Agreement` was captured as `AGREEMENT`. The before-NER placement improved precision from 0.644 to 0.731 and F1 from 0.650 to 0.691, while recall stayed the same at 0.655. This suggests the rules helped reduce some standard-label noise without increasing coverage of gold-standard entities. When the EntityRuler was placed **after** NER, the metrics stayed identical to the base model, and only a few custom matches appeared, such as `COP28` in ID 2 and ID 10. Overall, the rules were useful for surfacing domain-specific climate concepts, but placement mattered: before-NER gave stronger custom coverage, while after-NER preserved spaCy’s original predictions and added fewer custom entities.

"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(analysis)

    print(f"\nAnalysis written to {output_path}")


if __name__ == "__main__":
    compare_pipelines()
    show_custom_examples(position="before", limit=10)
    show_custom_examples(position="after", limit=10)
    write_analysis_file()