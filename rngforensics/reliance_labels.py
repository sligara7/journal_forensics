"""Hand labels for the 200 sampled citing sentences (reliance_sample.json), and the tally.

Labels, read from the citing sentence(s) only:
  U  uses      takes the flagged paper's data, method, model or numbers into its own work
  B  builds on states the flagged paper's finding as established fact or premise
  M  mentions  background, a list of related work, or a description with no reliance
  D  disputes  questions, contradicts or fails to replicate the finding
  X  unusable  the sentence does not concern the cited paper, or is only a fragment
Labelled by Claude, one rater, 2026-12-15. Key = paper index . sample index.

usage: python3 -I reliance_labels.py <reliance_sample.json> <out.json>
"""
import collections
import json
import sys

LABELS = [
    "MMMMMUMMMB",  # P0  vision-language foundation model (MUSK)
    "BMMBUMMBMU",  # P1  mRNA LNP payload distribution
    "MMMMMMMMMM",  # P2  external Li supply
    "MXMMMXMMMM",  # P3  fully forward optical NN training
    "MMMMBMXMMM",  # P4  hybrid LSTM-transformer
    "MMMMMMUMMM",  # P5  scDEAL drug response transfer learning
    "UMMMBBMMMB",  # P6  kidney regeneration single-cell
    "MMMUMXXMMB",  # P7  neuro-inspired optical sensor
    "BMBMBMMMMM",  # P8  ingestible biosensing system
    "MMMMMMXBUM",  # P9  Floquet optical nonlinearity
    "MBBBMMBBBB",  # P10 hyocholic acid biomarkers
    "MMXMMMBMMB",  # P11 molecular memristor decision trees
    "MMXMMMMMXM",  # P12 high-entropy hydroxides
    "BMMBMMUMMM",  # P13 intercalated amygdala clusters
    "BMUBMMBBMB",  # P14 sleep reactivation, neuroprosthetic learning
    "MBMMBUMBUM",  # P15 microbial carbon limitation under salt
    "BBMMBBMXXM",  # P16 plasmid copy number single-cell
    "MBMMMMBUUX",  # P17 cytoplasmic condensation, antibiotics
    "MMMMMMBMMM",  # P18 biofilm morphogenesis
    "MMBMMMXMBX",  # P19 pseudogap shot noise
]


def main(sample_path, out_path):
    S = json.load(open(sample_path))
    assert len(S) == len(LABELS)
    total = collections.Counter()
    per_paper = []
    for p, lab in zip(S, LABELS):
        assert len(lab) == len(p["sample"]), p["title"]
        c = collections.Counter(lab)
        total.update(c)
        usable = sum(c[k] for k in "UBMD")
        per_paper.append({"title": p["title"], "journal": p["journal"], "year": p["year"],
                          "s2_citations": p["s2_citations"], "with_sentences": p["with_contexts"],
                          "labels": dict(c), "relied_on_share": round((c["U"] + c["B"]) / usable, 2) if usable else None})
    usable = sum(total[k] for k in "UBMD")
    summary = {"sampled": sum(total.values()), "usable": usable, "counts": dict(total),
               "share_of_usable": {k: round(total[k] / usable, 3) for k in "UBMD"},
               "relied_on_share": round((total["U"] + total["B"]) / usable, 3)}
    json.dump({"summary": summary, "per_paper": per_paper}, open(out_path, "w"), indent=1)
    print(json.dumps(summary, indent=1))
    for r in sorted(per_paper, key=lambda r: -(r["relied_on_share"] or 0)):
        print(f"  {r['relied_on_share']:.2f}  {r['labels']}  {r['title'][:60]}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
