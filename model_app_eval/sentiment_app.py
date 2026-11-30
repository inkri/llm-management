"""LLM-backed sentiment analysis app.

Classifies a piece of text as positive, negative or neutral by prompting the
local model to return strict JSON, then normalising the label. Exits non-zero
when the model output cannot be parsed into a valid label.

Examples:
    python model_app_eval/sentiment_app.py --text "I love this product!"
"""

from __future__ import annotations

import argparse
import json
import sys

from app_common import (
    SENTIMENT_LABELS,
    build_session,
    classify_sentiment,
    configure_logging,
    load_settings,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    settings = load_settings()
    parser = argparse.ArgumentParser(description="Classify sentiment with the local LLM.")
    parser.add_argument("--text", required=True, help="Text to classify.")
    parser.add_argument("--log-level", default=settings.log_level, help="Logging level.")
    return parser.parse_args()


def main() -> int:
    """Classify the input text and return a process exit code."""
    args = parse_args()
    logger = configure_logging(args.log_level)
    settings = load_settings()

    try:
        result = classify_sentiment(build_session(), settings, args.text)
    except Exception as error:  # noqa: BLE001 - surface gateway errors as exit codes
        logger.error("Sentiment classification failed: %s", error)
        return 2

    print(json.dumps({"task": "sentiment", "allowed": list(SENTIMENT_LABELS), **result}, indent=2))
    if not result["ok"]:
        logger.error("Model output could not be parsed into a valid sentiment label")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
