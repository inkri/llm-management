
import requests
import time
import statistics

URL = "http://localhost:8000/generate"

RUNS = 10

latencies = []
speeds = []


for i in range(RUNS):

    start = time.perf_counter()

    response = requests.post(
        URL,
        json={
            "prompt": "Explain artificial intelligence in 100 words."
        },
        timeout=120
    )

    response.raise_for_status()

    elapsed = time.perf_counter() - start

    data = response.json()

    tokens = data["output_tokens"]
    generation_ns = data["generation_time_ns"]

    speed = (
        tokens / (generation_ns / 1e9)
        if generation_ns > 0 else 0
    )

    latencies.append(elapsed)
    speeds.append(speed)

    print(
        f"Run {i + 1}: "
        f"Latency={elapsed:.2f}s | "
        f"Tokens/sec={speed:.2f}"
    )


# Summary
print("\nBENCHMARK SUMMARY")

print(
    "Average latency:",
    round(statistics.mean(latencies), 3)
)

print(
    "Minimum latency:",
    round(min(latencies), 3)
)

print(
    "Maximum latency:",
    round(max(latencies), 3)
)

print(
    "P50 latency:",
    round(statistics.median(latencies), 3)
)

print(
    "P95 latency:",
    round(
        sorted(latencies)[
            int(0.95 * (RUNS - 1))
        ],
        3
    )
)

print(
    "Average tokens/sec:",
    round(statistics.mean(speeds), 2)
)
