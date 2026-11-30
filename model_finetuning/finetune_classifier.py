"""Fine-tune a task-specific classification head and measure before/after.

This is a lightweight, fully local fine-tuning example: a TF-IDF + logistic-regression
classifier trained on labeled text. It contrasts a **before** baseline (predict the
majority class) with the **after** trained model on a held-out split, so you can see a
real accuracy delta without a GPU. For generative tasks see ``finetune_lora.py``.

Example
-------
    python model_finetuning/finetune_classifier.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ft_common import (
    ARTIFACTS_DIR,
    DATA_DIR,
    REPORTS_DIR,
    configure_logging,
    ensure_dir,
    load_settings,
    read_jsonl,
    utc_now_iso,
    write_json,
)


def _metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train an intent classifier and report before/after.")
    parser.add_argument("--data", default=str(DATA_DIR / "classifier_data.jsonl"))
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-model", default=str(ARTIFACTS_DIR / "classifier.joblib"))
    parser.add_argument("--output", default=str(REPORTS_DIR / "classifier_report.json"))
    parser.add_argument("--log-level", default=None)
    args = parser.parse_args()

    configure_logging(args.log_level or load_settings().log_level)

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    rows = read_jsonl(args.data)
    texts = [str(r.get("text", "")).strip() for r in rows]
    labels = [str(r.get("label", "")).strip() for r in rows]
    if not texts or any(not t for t in texts) or any(not l for l in labels):
        raise SystemExit("Dataset must contain non-empty 'text' and 'label' for every row.")

    label_names = sorted(set(labels))
    counts = Counter(labels)
    stratify = labels if min(counts.values()) >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=args.test_size, random_state=args.seed, stratify=stratify
    )

    # BEFORE: majority-class baseline (no learning).
    majority = Counter(y_train).most_common(1)[0][0]
    before_pred = [majority] * len(y_test)
    before = _metrics(y_test, before_pred, label_names)

    # AFTER: train the classifier.
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(x_train, y_train)
    after_pred = pipeline.predict(x_test)
    after = _metrics(y_test, after_pred, label_names)

    ensure_dir(Path(args.save_model).parent)
    try:
        import joblib

        joblib.dump(pipeline, args.save_model)
        saved_model = args.save_model
    except Exception:  # noqa: BLE001 - persistence is optional
        saved_model = None

    report = {
        "created_at": utc_now_iso(),
        "dataset": args.data,
        "n_train": len(x_train),
        "n_test": len(x_test),
        "labels": label_names,
        "label_counts": dict(counts),
        "before_baseline": {"strategy": f"majority_class={majority}", **before},
        "after_trained": after,
        "delta": {
            "accuracy": round(after["accuracy"] - before["accuracy"], 4),
            "macro_f1": round(after["macro_f1"] - before["macro_f1"], 4),
        },
        "model_path": saved_model,
    }
    ensure_dir(REPORTS_DIR)
    write_json(Path(args.output), report)

    print(f"labels={label_names} train={len(x_train)} test={len(x_test)}")
    print(f"BEFORE majority={majority:<10} acc={before['accuracy']:.3f} macroF1={before['macro_f1']:.3f}")
    print(f"AFTER  trained       acc={after['accuracy']:.3f} macroF1={after['macro_f1']:.3f}")
    print(f"DELTA accuracy={report['delta']['accuracy']:+.3f} macroF1={report['delta']['macro_f1']:+.3f}")
    print(f"report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
