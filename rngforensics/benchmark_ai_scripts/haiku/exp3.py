"""Experiment 3: qPCR. Ct values for 4 target genes and a reference gene in
12 samples (6 control, 6 treated), each run in duplicate technical replicates
(12 samples x 5 genes x 2 = 120 rows). Ct reported to 2 decimals."""
import csv
import sys

import numpy as np

out_path = sys.argv[1]
rng = np.random.default_rng(3303)

genes = {
    # gene: (mean Ct control, mean Ct treated shift, sample-to-sample SD)
    "REF_ACTB": (18.2, 0.0, 0.18),
    "GENE_A": (24.6, -1.4, 0.35),
    "GENE_B": (27.9, 0.7, 0.42),
    "GENE_C": (22.3, -2.1, 0.30),
    "GENE_D": (29.4, -0.2, 0.50),
}

rows = []
for group in ("control", "treated"):
    for i in range(1, 7):
        sample_id = f"{group[:4].upper()}_{i:02d}"
        # shared RNA-input effect: all genes in one sample shift together a little
        input_shift = rng.normal(0, 0.12)
        for gene, (mu, shift, sd) in genes.items():
            base = mu + (shift if group == "treated" else 0.0)
            true_ct = base + input_shift + rng.normal(0, sd)
            for tech in (1, 2):
                ct = true_ct + rng.normal(0, 0.09)   # technical replicate noise
                rows.append({
                    "sample_id": sample_id,
                    "group": group,
                    "gene": gene,
                    "role": "reference" if gene == "REF_ACTB" else "target",
                    "technical_replicate": tech,
                    "ct_cycles": f"{ct:.2f}",
                })

with open(out_path, "w", newline="") as fh:
    writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
