
import requests
import time

BASE_URL = "http://localhost:11434"
MODEL = "qwen2.5:1.5b"


# --------------------------------
# 1. Check Ollama server
# --------------------------------

try:
    response = requests.get(
        f"{BASE_URL}/api/tags",
        timeout=10
    )

    response.raise_for_status()

    print("Ollama server: HEALTHY")

except requests.RequestException as e:
    print(f"Ollama server ERROR: {e}")
    raise SystemExit(1)


# --------------------------------
# 2. Check model availability
# --------------------------------

models = response.json().get("models", [])

model_names = [
    model["name"] for model in models
]

if not any(MODEL in name for name in model_names):
    print(f"Model NOT FOUND: {MODEL}")
    print("Run: ollama pull qwen2.5:1.5b")
    raise SystemExit(1)

print(f"Model AVAILABLE: {MODEL}")


# --------------------------------
# 3. Test model inference
# --------------------------------

print("\nTesting inference...")

start = time.perf_counter()

try:
    result = requests.post(
        f"{BASE_URL}/api/chat",
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": "What is Artificial Intelligence?"
                }
            ],
            "stream": False
        },
        timeout=120
    )

    result.raise_for_status()

    data = result.json()

except requests.RequestException as e:
    print(f"Inference ERROR: {e}")
    raise SystemExit(1)


# --------------------------------
# 4. Validate response
# --------------------------------

latency = time.perf_counter() - start

answer = data.get(
    "message", {}
).get("content", "")

if not answer.strip():
    print("Inference FAILED: Empty response")
    raise SystemExit(1)


# --------------------------------
# 5. Display results
# --------------------------------

print("\nINFERENCE SUCCESS")

print("Model:", MODEL)
print("Response:", answer)

print(f"Latency: {latency:.2f} seconds")

print(
    "Input tokens:",
    data.get("prompt_eval_count", 0)
)

print(
    "Output tokens:",
    data.get("eval_count", 0)
)

print("\nALL CHECKS PASSED")
