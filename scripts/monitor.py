
import psutil
import time
import csv

rows = []

print("Starting system monitoring...")

for i in range(30):

    cpu = psutil.cpu_percent(interval=1)

    ram = psutil.virtual_memory()

    disk = psutil.disk_usage("C:\\")

    data = {
        "timestamp": time.time(),
        "cpu_percent": cpu,
        "ram_used_gb": round(
            ram.used / (1024 ** 3), 2
        ),
        "ram_percent": ram.percent,
        "disk_used_percent": disk.percent
    }

    rows.append(data)

    print(data)


# Save monitoring results
with open(
    "system_metrics.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


print("\nMonitoring completed.")
print("Saved: system_metrics.csv")
