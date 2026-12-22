# Seed stability

The selected configuration of each embedding model refitted with different UMAP seeds
(seed_stability.py / seed_stability_embeddings.py). One subfolder per run, each with
`robbert/` and `qwen3/`: metrics per seed, pairwise agreement between seeds, reproduction check
(seed 42 vs the primary model) and the per-seed topic assignments (`*.npy`, ids only, not shared).

| Folder | Hardware | Seeds | Use |
|---|---|---|---|
| `intel/` | Intel Xeon Platinum 8360Y (the processor type of the primary fit), 4 CPU threads | 42, 1–9 | Seed stability, Section 3.1, Tables S2a/S2b. Seed 42 reproduces the primary models exactly. |
| `amd_seed42/` | AMD EPYC 7F72, 4 CPU threads | 42 | Hardware check (Section 3.1, Table S2a): same seed, other processor type. |
| `amd_10_seeds/` | AMD EPYC 7F72, 1 CPU thread per seed (slurm/topic_modeling/seed_stability.slurm) | 42, 1–9 | First seed analysis (5 Dec 2026), on a different processor type than the primary fit. Kept for reference, not reported. Its seed 42 is identical to `amd_seed42/`. |

`cpu_*.txt`: processor of the node that ran the seeds. Summary of all runs:
`results/model_comparison/seed_stability_summary.csv` (model_selection_summary.py).
