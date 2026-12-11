
import csv
import matplotlib.pyplot as plt

# Read benchmark results
data = []

with open("benchmark_results.csv", "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        data.append(row)

dtypes = ["float32", "float64"]
operations = ["Matrix-Vector", "Matrix-Matrix"]

# Extract problem sizes
sizes = sorted(set(int(row["N"]) for row in data))


def get_values(dtype, operation, metric):

    selected = [
        row for row in data
        if row["dtype"] == dtype
    ]

    selected.sort(key=lambda row: int(row["N"]))

    if operation == "Matrix-Vector":
        column = {
            "time": "mv_time",
            "performance": "mv_GFLOPS",
            "bandwidth": "mv_GBps"
        }[metric]

    else:
        column = {
            "time": "mm_time",
            "performance": "mm_GFLOPS",
            "bandwidth": "mm_GBps"
        }[metric]

    return [
        float(row[column]) for row in selected
    ]


# Plot 1: Execution Time
plt.figure()

for dtype in dtypes:
    for operation in operations:

        values = get_values(dtype, operation, "time")

        plt.plot(
            sizes,
            values,
            marker="o",
            label=f"{operation} ({dtype})"
        )

plt.xlabel("Matrix Size (N)")
plt.ylabel("Execution Time (seconds)")
plt.title("Execution Time vs Matrix Size")
plt.yscale("log")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("execution_time.png", dpi=300)
plt.show()


# Plot 2: Computational Performance
plt.figure()

for dtype in dtypes:
    for operation in operations:

        values = get_values(dtype, operation, "performance")

        plt.plot(
            sizes,
            values,
            marker="o",
            label=f"{operation} ({dtype})"
        )

plt.xlabel("Matrix Size (N)")
plt.ylabel("Performance (GFLOP/s)")
plt.title("Computational Performance vs Matrix Size")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("performance.png", dpi=300)
plt.show()


# Plot 3: Effective Data Bandwidth
plt.figure()

for dtype in dtypes:
    for operation in operations:

        values = get_values(dtype, operation, "bandwidth")

        plt.plot(
            sizes,
            values,
            marker="o",
            label=f"{operation} ({dtype})"
        )

plt.xlabel("Matrix Size (N)")
plt.ylabel("Bandwidth (GB/s)")
plt.title("Effective Bandwidth vs Matrix Size")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("bandwidth.png", dpi=300)
plt.show()


print("All performance plots generated successfully.")
