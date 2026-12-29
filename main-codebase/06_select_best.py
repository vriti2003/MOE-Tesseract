#!/usr/bin/env python3
"""
Step 6: Rank MoE sweep results.

Reads outputs/reports/sweep_results.jsonl (produced by
05_sweep_model_b.py) and prints a comparison table sorted by test CER.
Optionally, prints the matching VGSL spec + HP overrides for the winner so
you can paste them into ocr/config.py.
"""
import argparse
import json
from pathlib import Path

from ocr.config import REPORTS_DIR


def _fmt(v, width: int, prec: int = 4) -> str:
    if v is None:
        return f"{'—':>{width}}"
    return f"{v:>{width}.{prec}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-file",
                    default=str(REPORTS_DIR / "sweep_results.jsonl"))
    ap.add_argument("--top", type=int, default=None,
                    help="Show only top-N rows.")
    ap.add_argument("--metric", choices=["cer", "wer", "p95"], default="cer",
                    help="Sort key.")
    args = ap.parse_args()

    p = Path(args.results_file)
    if not p.exists():
        raise SystemExit(f"No sweep results at {p}. Run 05_sweep_model_b.py first.")

    rows = []
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "test_mean_cer" in r:
            rows.append(r)

    rows = [r for r in rows if "dff" in r]
    if not rows:
        raise SystemExit(f"No completed runs in {p}.")

    key = {"cer": "test_mean_cer", "wer": "test_mean_wer",
           "p95": "test_p95_cer"}[args.metric]
    rows.sort(key=lambda r: r[key])

    header = (
        f"{'tag':<42} {'K':>3} {'dff':>4} {'params':>10} "
        f"{'pre_CER':>8} {'ft_CER':>8} "
        f"{'CER':>8} {'WER':>8} {'P95':>8} "
        f"{'MB':>6} {'ms':>6}"
    )
    print(header)
    print("─" * len(header))
    take = rows if args.top is None else rows[:args.top]
    for r in take:
        print(
            f"{r['tag']:<42} {r['K']:>3} {r['dff']:>4} "
            f"{r.get('approx_params', 0):>10,} "
            f"{_fmt(r.get('pretrain_best_cer'), 8)} "
            f"{_fmt(r.get('finetune_best_cer'), 8)} "
            f"{_fmt(r['test_mean_cer'], 8)} "
            f"{_fmt(r['test_mean_wer'], 8)} "
            f"{_fmt(r.get('test_p95_cer'), 8)} "
            f"{_fmt(r.get('model_size_mb'), 6, 1)} "
            f"{_fmt(r.get('mean_time_ms'), 6, 1)}"
        )

    best = rows[0]
    print()
    print(f"[BEST by {args.metric}] {best['tag']}  CER={best['test_mean_cer']:.4f}  "
          f"WER={best['test_mean_wer']:.4f}")
    print(f"  VGSL: {best['vgsl']}")
    print(f"  HP:   {json.dumps(best.get('hp', {}), indent=2)}")
    print(f"  Model: {best.get('model_path')}")


if __name__ == "__main__":
    main()
