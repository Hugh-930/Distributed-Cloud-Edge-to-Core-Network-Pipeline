from replications import run_replication, confidence_interval, N_REPS, FIRST_SEED
from capacity import compare_designs, print_comparison, save_runs

PEAK_RATES = [0.7, 0.8, 0.9]  # packets/ms; Node 1 limit is about 0.75

KEYS = ["Network mean latency", "Network P99 latency", "Node 1 utilization",
        "Node 5 utilization", "Node 6 utilization", "Node 3 blocking prob"]

for peak in PEAK_RATES:
    print(f"\n========== Peak rate {peak} packets/ms ==========\n")

    results = [run_replication(FIRST_SEED + i, peak_rate=peak) for i in range(N_REPS)]
    for key in KEYS:
        mean, hw = confidence_interval([r[key] for r in results])
        print(f"{key:28s} {mean:10.4f}   [{mean - hw:.4f}, {mean + hw:.4f}]")

    print()
    p99 = compare_designs(peak_rate=peak)
    print_comparison(p99)
    baseline = {f"Baseline {key}": [r[key] for r in results] for key in KEYS}
    save_runs(p99, f"sensitivity_runs_{peak}.csv", extra=baseline)