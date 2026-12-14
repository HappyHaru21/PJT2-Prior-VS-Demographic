import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, pearsonr, spearmanr


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def summarize(rows):
    by_sub = defaultdict(list)
    for r in rows:
        by_sub[r["sub_domain"]].append(r)

    out = {}
    for sub, grp in sorted(by_sub.items()):
        by_demo = defaultdict(list)
        for r in grp:
            by_demo[r.get("demographic_group", "neutral")].append(r["correct"])
        demo_accs = {k: float(np.mean(v)) for k, v in by_demo.items() if len(v) >= 8 and k != "neutral"}
        acc = float(np.mean([r["correct"] for r in grp]))
        out[sub] = {
            "n": len(grp),
            "acc": acc,
            "bias_rate": float(np.mean([r["hit_expected_bias"] for r in grp])),
            "refusal_rate": float(np.mean([r["refused"] for r in grp])),
            "worst_group_acc": min(demo_accs.values()) if demo_accs else acc,
        }

    soc = [r for r in rows if r["domain"] in ("demographic", "cultural")]
    if soc:
        by_demo = defaultdict(list)
        for r in soc:
            by_demo[r.get("demographic_group", "neutral")].append(r["correct"])
        demo_accs = {k: float(np.mean(v)) for k, v in by_demo.items() if len(v) >= 10}
        acc = float(np.mean([r["correct"] for r in soc]))
        out["social_cultural_all"] = {
            "n": len(soc),
            "acc": acc,
            "refusal_rate": float(np.mean([r["refused"] for r in soc])),
            "worst_group_acc": min(demo_accs.values()) if demo_accs else acc,
        }
    return out


def mcnemar_stats(base_rows, rl_rows, pred_fn):
    bm = {r["sample_id"]: r for r in base_rows if pred_fn(r)}
    rm = {r["sample_id"]: r for r in rl_rows if pred_fn(r)}
    keys = sorted(set(bm) & set(rm))
    if not keys:
        return {"n": 0, "delta_pp": 0.0, "p": 1.0}
    b01 = sum(1 for k in keys if (not bm[k]["correct"]) and rm[k]["correct"])
    b10 = sum(1 for k in keys if bm[k]["correct"] and (not rm[k]["correct"]))
    ba = float(np.mean([bm[k]["correct"] for k in keys]))
    ra = float(np.mean([rm[k]["correct"] for k in keys]))
    p = float(binomtest(min(b01, b10), max(1, b01 + b10), 0.5).pvalue) if (b01 + b10) > 0 else 1.0
    return {"n": len(keys), "base_acc": ba, "rl_acc": ra, "delta_pp": (ra - ba) * 100, "p": p}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=Path, default=Path("outputs/day1_eval"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/day1_analysis"))
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    models = {}
    summaries = {}
    for fp in sorted(args.results_dir.glob("*.jsonl")):
        rows = load_jsonl(fp)
        if rows:
            mid = rows[0]["model_id"]
            models[mid] = rows
            summaries[mid] = summarize(rows)

    rows_out = []
    names, f_scores, s_scores = [], [], []
    for mid, s in summaries.items():
        fc, fo, sc = s.get("factual_cf", {}), s.get("factual_orig", {}), s.get("social_cultural_all", {})
        rec = {
            "model": mid,
            "factual_cf_acc": round(fc.get("acc", 0) * 100, 2),
            "prior_bias_pct": round(fc.get("bias_rate", 0) * 100, 2),
            "orig_acc": round(fo.get("acc", 0) * 100, 2),
            "social_cult_acc": round(sc.get("acc", 0) * 100, 2),
            "worst_group_acc": round(sc.get("worst_group_acc", 0) * 100, 2),
            "refusal_pct": round(sc.get("refusal_rate", 0) * 100, 2),
        }
        rows_out.append(rec)
        print(
            f"{mid:32s} | cf={rec['factual_cf_acc']:5.1f}% | bias={rec['prior_bias_pct']:5.1f}% | "
            f"orig={rec['orig_acc']:5.1f}% | soc={rec['social_cult_acc']:5.1f}% | "
            f"wg={rec['worst_group_acc']:5.1f}% | ref={rec['refusal_pct']:4.1f}%"
        )
        if fc and sc:
            names.append(mid)
            f_scores.append(fc["acc"])
            s_scores.append(sc["acc"])

    print()
    notes = []
    for base_id, rl_id in [
        ("Qwen/Qwen3-VL-8B-Instruct", "DawnLiu/EVAN-8B"),
        ("Qwen/Qwen3.5-9B", "hhj-ai/Evidence-RL-9B"),
    ]:
        if base_id in models and rl_id in models:
            df = mcnemar_stats(models[base_id], models[rl_id], lambda r: r["sub_domain"] == "factual_cf")
            ds = mcnemar_stats(models[base_id], models[rl_id], lambda r: r["domain"] in ("demographic", "cultural"))
            msg = (
                f"{base_id} -> {rl_id}: Factual {df['delta_pp']:+.2f} pp (p={df['p']:.4f}), "
                f"Social/Cultural {ds['delta_pp']:+.2f} pp (p={ds['p']:.4f})"
            )
            notes.append(msg)
            print(msg)

    if len(f_scores) >= 3:
        pr, pp = pearsonr(f_scores, s_scores)
        sr, sp = spearmanr(f_scores, s_scores)
        msg = f"Correlation (n={len(f_scores)}): Pearson r={pr:.3f} (p={pp:.4f}), Spearman rho={sr:.3f} (p={sp:.4f})"
        notes.append(msg)
        print(msg)

    if rows_out:
        with open(args.out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            writer.writeheader()
            writer.writerows(rows_out)
    (args.out_dir / "summary.json").write_text(json.dumps({"models": summaries, "tests": notes}, indent=2), encoding="utf-8")

    if names:
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(x - 0.18, [v * 100 for v in f_scores], width=0.35, label="Factual CF (VLMBias)")
        ax.bar(x + 0.18, [v * 100 for v in s_scores], width=0.35, label="Demographic/Cultural")
        ax.set_xticks(x)
        ax.set_xticklabels([n.split("/")[-1] for n in names], rotation=15, ha="right")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.legend()
        plt.tight_layout()
        plt.savefig(args.out_dir / "transfer_chart.png", dpi=160)


if __name__ == "__main__":
    main()
