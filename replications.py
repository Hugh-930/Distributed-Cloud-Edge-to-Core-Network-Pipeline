import numpy as np
from scipy import stats
from project_engine import SimulationEngine, make_nodes

N_REPS = 8
WARMUP_MS = 1000.0
RUN_MS = 48000.0
FIRST_SEED = 100  # different from the Welch seeds


def run_replication(seed, **node1_args):
    nodes = make_nodes(seed, peak_start=WARMUP_MS, **node1_args)
    eng = SimulationEngine(nodes, sim_duration=WARMUP_MS + RUN_MS, warmup=WARMUP_MS)
    eng.run(report=False)
    return eng.get_results()


def confidence_interval(x, level=0.95):
    """Mean and half-width of a t confidence interval."""
    n = len(x)
    t_crit = stats.t.ppf((1 + level) / 2, n - 1)
    return np.mean(x), t_crit * np.std(x, ddof=1) / np.sqrt(n)


if __name__ == "__main__":
    results = [run_replication(FIRST_SEED + i) for i in range(N_REPS)]

    print(f"{N_REPS} replications, {WARMUP_MS/1000:g} s warm-up + {RUN_MS/1000:g} s peak hour\n")
    print(f"{'Metric':28s} {'Mean':>10s} {'SD':>10s}   95% CI")
    rows = []
    for key in results[0]:
        x = [r[key] for r in results]
        mean, hw = confidence_interval(x)
        sd = np.std(x, ddof=1)
        print(f"{key:28s} {mean:10.4f} {sd:10.4f}   [{mean - hw:.4f}, {mean + hw:.4f}]")
        rows.append([key] + x + [mean, sd, mean - hw, mean + hw])

    header = ["Metric"] + [f"Run {i + 1}" for i in range(N_REPS)] + ["Mean", "SD", "CI low", "CI high"]
    np.savetxt("replications.csv", np.array(rows, dtype=object), fmt="%s", delimiter=",",
               header=",".join(header), comments="")