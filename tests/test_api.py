
import requests

BASE_URL = "http://localhost:8000"


def test_health():

    response = requests.get(
        f"{BASE_URL}/health",
        timeout=10
    )

    assert response.status_code == 200

    assert response.json()["status"] == "healthy"


def test_inference():

    response = requests.post(
        f"{BASE_URL}/generate",
        json={
            "prompt": "Explain deep learning."
        },
        timeout=120
    )

    assert response.status_code == 200

    result = response.json()

    assert result["response"].strip()
    assert result["latency_sec"] > 0
    assert result["output_tokens"] > 0
