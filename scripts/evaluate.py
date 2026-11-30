
import json
import requests
from pathlib import Path

# Configuration
URL = "http://localhost:8000/generate"
TIMEOUT = 120

# Resolve dataset path from project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "eval.jsonl"

results = []

# Check dataset exists
if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Evaluation dataset not found: {DATASET_PATH}\n"
        "Please create data/eval.jsonl"
    )

# Load evaluation dataset
with open(DATASET_PATH, "r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        if not line.strip():
            continue

        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            print(f"Invalid JSON at line {line_number}: {error}")
            continue

        prompt = item["prompt"]
        expected = item.get("expected", "")
        check = item["check"]

        try:
            response = requests.post(
                URL,
                json={"prompt": prompt},
                timeout=TIMEOUT
            )

            response.raise_for_status()

            answer = response.json()["response"]

            # Basic keyword matching
            passed = check.lower() in answer.lower()

            results.append({
                "prompt": prompt,
                "expected": expected,
                "actual": answer,
                "passed": passed
            })

        except requests.RequestException as error:
            print(f"\nInference failed for: {prompt}")
            print("Error:", error)


# Display evaluation results
print("\n========== EVALUATION RESULTS ==========")

for index, result in enumerate(results, start=1):

    print(f"\nTest {index}")
    print("Prompt:", result["prompt"])
    print("Expected:", result["expected"])
    print("Actual:", result["actual"])
    print("Passed:", result["passed"])


# Calculate metrics
total = len(results)
passed_count = sum(r["passed"] for r in results)
failed_count = total - passed_count

accuracy = passed_count / total if total else 0

print("\n========== SUMMARY ==========")
print("Total Tests:", total)
print("Passed:", passed_count)
print("Failed:", failed_count)
print("Evaluation Accuracy:", f"{accuracy:.2%}")
