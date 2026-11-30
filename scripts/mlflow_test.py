
import mlflow
import time

# Connect to local MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Create/select experiment
mlflow.set_experiment("Local-LLM-Inference")

# Start one experiment run
with mlflow.start_run(run_name="qwen-initial-test"):

    # Model configuration
    mlflow.log_params({
        "model_name": "qwen2.5:1.5b",
        "framework": "Ollama",
        "quantization": "Ollama default",
        "task": "text-generation"
    })

    # Example metrics (test data, not actual measurements)
    mlflow.log_metrics({
        "latency_seconds": 2.5,
        "tokens_per_second": 18.5,
        "evaluation_accuracy": 0.75
    })

    # Metadata
    mlflow.set_tags({
        "environment": "local",
        "hardware": "RTX 4050 Laptop",
        "project": "local-llm-engineering"
    })

    mlflow.log_text(
        "Initial MLflow tracking test",
        "notes.txt"
    )

print("MLflow tracking test completed.")
