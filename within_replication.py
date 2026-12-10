import csv
from project_engine import SimulationEngine, make_nodes
from replications import N_REPS, FIRST_SEED, WARMUP_MS, RUN_MS

with open("within_replication_latencies.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["run", "seed", "completion_time_ms", "latency_ms"])
    for i in range(N_REPS):
        seed = FIRST_SEED + i
        nodes = make_nodes(seed, peak_start=WARMUP_MS)
        eng = SimulationEngine(nodes, sim_duration=WARMUP_MS + RUN_MS, warmup=WARMUP_MS)
        eng.run(report=False)
        for t, lat in zip(eng.completion_times, eng.e2e_latencies):
            writer.writerow([i + 1, seed, round(t, 3), round(lat, 3)])
        print(f"Run {i + 1}: {len(eng.e2e_latencies)} packets")