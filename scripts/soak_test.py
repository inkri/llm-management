
import requests
import time

URL = "http://localhost:8000/generate"

DURATION = 300  # 5 minutes

success = 0
failed = 0

start = time.time()

print("Starting soak test...")

while time.time() - start < DURATION:

    try:

        response = requests.post(
            URL,
            json={
                "prompt": "Explain neural networks."
            },
            timeout=120
        )

        response.raise_for_status()

        success += 1

    except requests.RequestException as e:

        failed += 1

        print("Request failed:", e)


print("\nSOAK TEST RESULTS")

print("Successful requests:", success)
print("Failed requests:", failed)

print("Total requests:", success + failed)
