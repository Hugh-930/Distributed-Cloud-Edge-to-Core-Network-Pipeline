import numpy as np
from scipy import stats
from project_engine import SimulationEngine, make_nodes
from replications import confidence_interval, N_REPS, FIRST_SEED, WARMUP_MS, RUN_MS
import csv

DESIGNS = {
    "Baseline (no upgrade)": {},
    "Proposed: +1 Node 1, +1 Node 6": {1: 1, 6: 1},
    "Alt A: +2 Node 1": {1: 2},
    "Alt B: +1 Node 1, +1 Node 5": {1: 1, 5: 1},
    "Alt C: +1 Node 2, +1 Node 3": {2: 1, 3: 1},
}
PROPOSED = "Proposed: +1 Node 1, +1 Node 6"
N_COMPARISONS = 3
ALPHA_E = 0.05

def run_design(extra, seed, **node1_args):
    nodes = make_nodes(seed, peak_start=WARMUP_MS, **node1_args)
    for n, k in extra.items():
        nodes[n].num_servers += k
    eng = SimulationEngine(nodes, sim_duration=WARMUP_MS + RUN_MS, warmup=WARMUP_MS)
    eng.run(report=False)
    return eng.get_results()["Network P99 latency"]


def compare_designs(**node1_args):
    """P99 of every design on the same seeds (common random numbers)."""
    return {name: np.array([run_design(extra, FIRST_SEED + i, **node1_args) for i in range(N_REPS)])
            for name, extra in DESIGNS.items()}


def print_comparison(p99):
    print(f"{'Design':32s} {'P99 (ms)':>9s}   95% CI")
    for name, x in p99.items():
        mean, hw = confidence_interval(x)
        print(f"{name:32s} {mean:9.2f}   [{mean - hw:.2f}, {mean + hw:.2f}]")

    level = 1 - ALPHA_E / N_COMPARISONS
    print(f"\nPaired t-tests with CRN: D = alternative - proposed (positive = proposed is better)")
    print(f"Bonferroni: {N_COMPARISONS} comparisons, each CI at {100 * level:.2f}% for 95% overall\n")
    
    for name, x in p99.items():
        if name in (PROPOSED, "Baseline (no upgrade)"):
            continue
        d = x - p99[PROPOSED]
        mean, hw = confidence_interval(d, level)
        t, p = stats.ttest_rel(x, p99[PROPOSED])
        print(f"{name:32s} D = {mean:8.2f}   CI [{mean - hw:.2f}, {mean + hw:.2f}]   t = {t:6.2f}   p = {p:.4f}")

def save_runs(p99, filename, extra=None):
    """Saves each run's values, plus D = alternative - proposed, to a CSV file."""
    rows = []
    for name, x in (extra or {}).items():
        rows.append([name] + list(x) + [np.mean(x), np.std(x, ddof=1)])
    for name, x in p99.items():
        rows.append([f"P99: {name}"] + list(x) + [x.mean(), x.std(ddof=1)])
    for name, x in p99.items():
        if name in (PROPOSED, "Baseline (no upgrade)"):
            continue
        d = x - p99[PROPOSED]
        rows.append([f"D: {name}"] + list(d) + [d.mean(), d.std(ddof=1)])

    header = ["Metric"] + [f"Run {i + 1}" for i in range(N_REPS)] + ["Mean", "SD"]
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

if __name__ == "__main__":
    print(f"P99 end-to-end latency, {N_REPS} replications with common random numbers\n")
    p99 = compare_designs()
    print_comparison(p99)
    save_runs(p99, "capacity_runs.csv")