from replications import run_replication, confidence_interval, N_REPS, FIRST_SEED
from capacity import compare_designs, print_comparison

PEAK_RATES = [0.7, 0.8, 0.9]  # packets/ms; Node 1 limit is about 0.75

for peak in PEAK_RATES:
    print(f"\n========== Peak rate {peak} packets/ms ==========\n")

    results = [run_replication(FIRST_SEED + i, peak_rate=peak) for i in range(N_REPS)]
    for key in ["Network mean latency", "Network P99 latency", "Node 1 utilization",
                "Node 5 utilization", "Node 6 utilization", "Node 3 blocking prob"]:
        mean, hw = confidence_interval([r[key] for r in results])
        print(f"{key:28s} {mean:10.4f}   [{mean - hw:.4f}, {mean + hw:.4f}]")

    print()
    print_comparison(compare_designs(peak_rate=peak))