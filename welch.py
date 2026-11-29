import numpy as np
import matplotlib.pyplot as plt
from project_engine import SimulationEngine, make_nodes

N_REPS = 20
RUN_MS = 20000.0
BIN_MS = 100.0
WINDOW = 5
WARMUP_S = 1.0


def welch_moving_average(y, w):
    """Welch moving average: window shrinks near the start."""
    out = []
    for i in range(len(y) - w):
        k = min(i, w)
        out.append(y[i - k:i + k + 1].mean())
    return np.array(out)


n_bins = int(RUN_MS / BIN_MS)
Y = np.zeros((N_REPS, n_bins))

for rep in range(N_REPS):
    nodes = make_nodes(seed=rep, peak_start=float("inf"))  # off-peak rate only
    eng = SimulationEngine(nodes, sim_duration=RUN_MS)
    eng.run(report=False)

    bins = (np.array(eng.completion_times) // BIN_MS).astype(int)
    lat = np.array(eng.e2e_latencies)
    for j in range(n_bins):
        Y[rep, j] = lat[bins == j].mean()

Y_bar = Y.mean(axis=0)
smooth = welch_moving_average(Y_bar, WINDOW)
t = (np.arange(n_bins) + 0.5) * BIN_MS / 1000
ts = t[:len(smooth)]
steady = smooth[ts > 2].mean()

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(t, Y_bar, alpha=0.4, label="Average over replications")
ax.plot(ts, smooth, label=f"Moving average (w={WINDOW})")
ax.axhline(steady, color="gray", linestyle=":", label=f"Steady state ({steady:.1f} ms)")
ax.axvline(WARMUP_S, color="red", linestyle="--", label=f"Warm-up = {WARMUP_S:g} s")
ax.set_xticks(np.arange(0, RUN_MS / 1000 + 1, 1))
ax.set_xticks(np.arange(0, RUN_MS / 1000 + 0.5, 0.5), minor=True)
ax.grid(axis="x", which="both", alpha=0.3)
ax.set_xlim(0, RUN_MS / 1000)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Mean end-to-end latency (ms)")
ax.set_title("Welch's method")
ax.legend(loc="lower right")
fig.tight_layout()
plt.savefig("welch.png", dpi=150)
plt.show()