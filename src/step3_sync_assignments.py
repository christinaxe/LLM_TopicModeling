"""Re-sync the corpus topic assignments with the saved BERTopic model.

`data/processed/step3_corpus_with_bert_topics.csv` had been left over from an
earlier model run (31 topics), while the saved model in `outputs/models/`, the
topics-over-time table, the visualisations and the evaluation all come from
the current 29-topic run. The dashboard joins the corpus `bertopic_id` to the
model's topic labels, so the mismatch showed the wrong chunks under each topic.

The saved model stores its per-document assignments in `topics.json["topics"]`,
in the same row order as the corpus CSV (both come from `step3_model.py`). This
script copies those assignments into the `bertopic_id` column and checks them
against the model's topic sizes and `step3_topics_over_time.csv` before writing.
No other column is touched and no model is retrained.

Usage:  python -m src.step3_sync_assignments
"""
import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_PATH = BASE_DIR / "data" / "processed" / "step3_corpus_with_bert_topics.csv"
TOPICS_JSON = BASE_DIR / "outputs" / "models" / "topics.json"
TOT_PATH = BASE_DIR / "outputs" / "step3_topics_over_time.csv"


def main() -> None:
    model = json.loads(TOPICS_JSON.read_text())
    assignments = [int(t) for t in model["topics"]]

    # Read every column as text so the file is written back unchanged apart
    # from bertopic_id (no reformatting of IDs, numbers or missing values).
    df = pd.read_csv(CORPUS_PATH, dtype=str, keep_default_na=False)
    if len(df) != len(assignments):
        raise SystemExit(
            f"Row count mismatch: corpus has {len(df)} rows, model has {len(assignments)} assignments."
        )

    new_ids = pd.Series(assignments, index=df.index)

    # Check 1: per-topic document counts match the model's stored topic sizes.
    expected_sizes = {int(k): int(v) for k, v in model["topic_sizes"].items()}
    actual_sizes = new_ids.value_counts().to_dict()
    if actual_sizes != expected_sizes:
        raise SystemExit("Topic sizes do not match outputs/models/topics.json.")

    # Check 2: per-(topic, year) counts match step3_topics_over_time.csv.
    tot = pd.read_csv(TOT_PATH)
    expected = tot.set_index(["Topic", "Timestamp"])["Frequency"].sort_index()
    actual = (
        pd.DataFrame({"Topic": new_ids, "Timestamp": df["year"].astype(int)})
        .groupby(["Topic", "Timestamp"]).size().sort_index()
    )
    if not actual.equals(expected.rename(None).astype(actual.dtype)):
        raise SystemExit("Topic-by-year counts do not match outputs/step3_topics_over_time.csv.")

    old_ids = df["bertopic_id"].astype(int)
    df["bertopic_id"] = new_ids.astype(str)
    df.to_csv(CORPUS_PATH, index=False)

    n_topics = new_ids[new_ids != -1].nunique()
    noise = (new_ids == -1).mean() * 100
    changed = (old_ids != new_ids).sum()
    print(f"Synced {len(df):,} chunks: {n_topics} topics, {noise:.1f}% unassigned "
          f"({changed:,} assignments changed).")


if __name__ == "__main__":
    main()
