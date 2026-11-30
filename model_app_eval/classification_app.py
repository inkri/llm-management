"""LLM-backed text classification app.

Classifies text into one of a configurable label set (default: support-ticket
topics ``billing, technical, account, other``) by prompting the local model for
strict JSON and normalising the label. Exits non-zero on unparseable output.

Examples:
    python model_app_eval/classification_app.py --text "I was charged twice."
    python model_app_eval/classification_app.py --labels "bug,feature,question" --text "..."
"""

from __future__ import annotations

import argparse
import json
import sys

from app_common import (
    TOPIC_LABELS,
    build_session,
    classify_topic,
    configure_logging,
    load_settings,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Classify text with the local LLM.")
    parser.add_argument("--text", required=True, help="Text to classify.")
    parser.add_argument(
        "--labels",
        default=",".join(TOPIC_LABELS),
        help="Comma-separated allowed labels.",
    )
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    return parser.parse_args()


def main() -> int:
    """Classify the input text and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)
    settings = load_settings()

    labels = tuple(label.strip() for label in args.labels.split(",") if label.strip())
    if not labels:
        logger.error("No labels provided")
        return 2

    try:
        result = classify_topic(build_session(), settings, args.text, labels)
    except Exception as error:  # noqa: BLE001 - surface gateway errors as exit codes
        logger.error("Classification failed: %s", error)
        return 2

    print(json.dumps({"task": "classification", "allowed": list(labels), **result}, indent=2))
    if not result["ok"]:
        logger.error("Model output could not be parsed into a valid label")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
