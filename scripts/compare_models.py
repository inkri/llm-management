
import requests
import time

URL = "http://localhost:11434/api/chat"

MODELS = [
    "qwen2.5:1.5b"
    # Add another model here later
]

PROMPTS = [
    "What is 2 + 2?",
    "What is the capital of India?",
    "Explain machine learning."
]


for model in MODELS:

    print("\nMODEL:", model)

    for prompt in PROMPTS:

        start = time.perf_counter()

        response = requests.post(
            URL,
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "stream": False
            },
            timeout=120
        )

        response.raise_for_status()

        elapsed = time.perf_counter() - start

        answer = response.json()[
            "message"
        ]["content"]

        print("\nPrompt:", prompt)
        print("Answer:", answer)
        print("Latency:", round(elapsed, 2), "sec")
