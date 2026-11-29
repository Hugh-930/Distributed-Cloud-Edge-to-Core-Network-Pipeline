import numpy as np
from project_engine import SimulationEngine, make_nodes
from replications import run_replication, confidence_interval, N_REPS, FIRST_SEED, WARMUP_MS, RUN_MS


def run_small_node3(seed, servers=2, capacity=3):
    """Same run, but Node 3 is shrunk so that blocking actually happens."""
    nodes = make_nodes(seed, peak_start=WARMUP_MS)
    nodes[3].num_servers = servers
    nodes[3].capacity = capacity
    eng = SimulationEngine(nodes, sim_duration=WARMUP_MS + RUN_MS, warmup=WARMUP_MS)
    eng.run(report=False)
    return eng.get_results()


def check(results, n):
    L = [r[f"Node {n} L"] for r in results]
    lw = [r[f"Node {n} throughput"] * r[f"Node {n} W"] for r in results]
    L_mean, L_hw = confidence_interval(L)
    lw_mean, lw_hw = confidence_interval(lw)
    diff = 100 * (lw_mean - L_mean) / L_mean
    print(f"Node {n} {L_mean:10.4f} ± {L_hw:<8.4f} {lw_mean:10.4f} ± {lw_hw:<8.4f} {diff:9.2f}%")


header = f"{'Node':6s} {'L':>21s} {'lambda * W':>21s} {'Difference':>10s}"

print(f"Little's Law check (L = lambda * W), {N_REPS} replications, 95% CIs\n")
print(header)
results = [run_replication(FIRST_SEED + i) for i in range(N_REPS)]
for n in range(1, 8):
    check(results, n)

print("\nNode 2 with blocking (Node 3: 2 threads, K = 3)\n")
print(header)
blocked = [run_small_node3(FIRST_SEED + i) for i in range(N_REPS)]
check(blocked, 2)

p_block = np.mean([r["Node 3 blocking prob"] for r in blocked])
b = np.mean([r["Node 2 blocked servers"] for r in blocked])
L2 = np.mean([r["Node 2 L"] for r in blocked])
print(f"\nBlocking probability at Node 3: {p_block:.4f}")
print(f"Average blocked Node 2 servers: {b:.4f}")
print(f"Node 2 L without blocked packets: {L2 - b:.4f} (would not match lambda * W)")