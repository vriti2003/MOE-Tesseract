#!/usr/bin/env python3
"""Print paper Tables 2-4 from the eval_<split>.json files under ablations/."""
import argparse
import json

from ocr.config import ABLATIONS_DIR, ANCIDEV_BENCHMARK, EXTENDED_ANCIDEV_BENCHMARK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    results = {}
    for path in sorted(ABLATIONS_DIR.glob(f"**/eval_{args.eval_split}.json")):
        if "smoke" in path.parts:
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        key = (report["arch"], report["bench"])
        if key in results:
            raise SystemExit(f"Two results for {key}; move the old run away: {path}")
        results[key] = report

    def cells(arch, bench):
        r = results.get((arch, bench))
        if r is None:
            return f"{'-':>8} {'-':>8}"
        return f"{100 * r['mean_cer']:8.2f} {100 * r['mean_wer']:8.2f}"

    benches = (ANCIDEV_BENCHMARK, EXTENDED_ANCIDEV_BENCHMARK)
    print(f"Table 2 ({args.eval_split}; CER% WER%)")
    print(f"  {'model':<24}" + "".join(f"{b:>19}" for b in benches))
    for label, arch in (("Tesseract 5 zero-shot", "tess5_zeroshot"),
                        ("Tesseract 5 fine-tuned", "tess5_baseline"),
                        ("MoE-Tesseract", "moe_K4_dff128")):
        print(f"  {label:<24}" + "".join(f"  {cells(arch, b)}" for b in benches))

    print(f"\nTable 3 ({EXTENDED_ANCIDEV_BENCHMARK}; experts, neurons, CER%, WER%)")
    for K in (2, 4, 8):
        for dff in (128, 256, 384):
            print(f"  {K:>2} {dff:>4} {cells(f'moe_K{K}_dff{dff}', EXTENDED_ANCIDEV_BENCHMARK)}")

    print(f"\nTable 4 ({EXTENDED_ANCIDEV_BENCHMARK}; k, CER%, fine-tuning time relative to k=1)")
    k1 = results.get(("moe_K4_dff128", EXTENDED_ANCIDEV_BENCHMARK), {})
    for k, arch in ((1, "moe_K4_dff128"), (2, "moe_K4_dff128_top2")):
        r = results.get((arch, EXTENDED_ANCIDEV_BENCHMARK), {})
        cer = f"{100 * r['mean_cer']:.2f}" if r else "-"
        seconds, base = r.get("finetune_seconds"), k1.get("finetune_seconds")
        ratio = f"{seconds / base:.2f}x" if seconds and base else "-"
        print(f"  {k}  {cer:>7}  {ratio}")


if __name__ == "__main__":
    main()
