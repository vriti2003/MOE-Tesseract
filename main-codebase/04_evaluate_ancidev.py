#!/usr/bin/env python3
"""
Step 4 (AnciDev): Evaluate a fine-tuned MoE Tesseract model
================================================================
Computes CER/WER on the prepared AnciDev validation split using two
complementary methods:

  Stage A — `lstmeval`  : Tesseract's native, fast, official BCER/BWER on
                          the .lstmf list. Single-number summary.
  Stage B — pytesseract : Per-image OCR (--oem 1 --psm 13) on the matching
                          .png + .gt.txt pairs in splits/val/. Yields
                          per-sample stats, worst-case analysis, and a
                          JSON report.

The MoE network type (`Xe...`) requires the patched binaries at
`/usr/local/tesseract-moe/bin/{tesseract,lstmeval}` — auto-detected when
present, overridable via --tess-bin / --lstmeval-bin.

Usage:
  python 04_evaluate_ancidev.py \\
      --model-path outputs/experiments/AnciDev/moe_hindi/moe_hindi.traineddata

  python 04_evaluate_ancidev.py \\
      --model-path .../moe_hindi.traineddata \\
      --eval-list .../eval_files.txt \\
      --output reports/my_run.json --worst-n 20
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import pytesseract
from PIL import Image

# Reuse metrics + dataclasses from the existing evaluator.
# 04_evaluate.py is not importable as a module name (starts with a digit),
# so we vendor cer/wer/SampleResult/ModelReport here. Keeping them
# byte-for-byte identical avoids drift.
import editdistance

from ocr.config import ANCIDEV_BENCHMARK, DATA_DIR, REPORTS_DIR
from ocr.dataset_paths import resolve_split_path, tesseract_list


# ─── Metrics (mirrors 04_evaluate.py) ─────────────────────────────────────────

def cer(prediction: str, ground_truth: str) -> float:
    """Character Error Rate = edit_distance(pred, gt) / len(gt)"""
    if not ground_truth:
        return 0.0 if not prediction else 1.0
    return editdistance.eval(prediction, ground_truth) / len(ground_truth)


def wer(prediction: str, ground_truth: str) -> float:
    """Word Error Rate = edit_distance(pred_words, gt_words) / len(gt_words)"""
    pw = prediction.split()
    gw = ground_truth.split()
    if not gw:
        return 0.0 if not pw else 1.0
    return editdistance.eval(pw, gw) / len(gw)


# ─── Binary resolution ───────────────────────────────────────────────────────

MOE_BIN_DIR = Path("/usr/local/tesseract-moe/bin")


def _resolve_bin(name: str, override: Optional[str]) -> str:
    """Resolve a tesseract training binary. Prefer the moe-patched build."""
    if override:
        if not Path(override).exists():
            raise FileNotFoundError(f"--{name}-bin path does not exist: {override}")
        return override
    moe = MOE_BIN_DIR / name
    if moe.exists():
        return str(moe)
    sys_bin = shutil.which(name)
    if sys_bin:
        print(f"[WARN] {name} not found at {moe}; falling back to {sys_bin}.")
        print(f"       MoE traineddata (Xe... network type) will NOT load with "
              f"the unpatched binary.")
        return sys_bin
    raise RuntimeError(
        f"Cannot locate '{name}'. Build the MoE-patched Tesseract via "
        f"build_moe_tesseract.sh, or pass --{name}-bin explicitly."
    )


# ─── Stage A: lstmeval ───────────────────────────────────────────────────────

_BCER_RE = re.compile(r"BCER\s+eval\s*=\s*([\d.]+)%?")
_BWER_RE = re.compile(r"BWER\s+eval\s*=\s*([\d.]+)%?")
# Older / alternate phrasings sometimes seen in lstmeval output:
_CER_FALLBACK_RE = re.compile(r"Char(?:acter)?\s+error\s+rate\s*=\s*([\d.]+)", re.I)
_WER_FALLBACK_RE = re.compile(r"Word\s+error\s+rate\s*=\s*([\d.]+)", re.I)


def _parse_lstmeval_output(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Return (last_bcer, last_bwer) parsed from lstmeval stdout.

    lstmeval prints lines like:
      "At iteration 0, ...BCER eval=12.345%, BWER eval=27.101%..."
    We take the LAST occurrence (lstmeval may print intermediate lines).
    """
    bcers = _BCER_RE.findall(text)
    bwers = _BWER_RE.findall(text)
    if bcers and bwers:
        return float(bcers[-1]), float(bwers[-1])
    # Fallback to "Character/Word error rate=" phrasing
    cers = _CER_FALLBACK_RE.findall(text)
    wers_ = _WER_FALLBACK_RE.findall(text)
    bcer = float(cers[-1]) if cers else (float(bcers[-1]) if bcers else None)
    bwer = float(wers_[-1]) if wers_ else (float(bwers[-1]) if bwers else None)
    return bcer, bwer


def run_lstmeval(
    lstmeval_bin: str,
    model_path: Path,
    eval_list: Path,
) -> Tuple[Optional[float], Optional[float], str]:
    """Run lstmeval and return (bcer_pct, bwer_pct, raw_output)."""
    captured_lines: List[str] = []
    with tesseract_list(eval_list) as eval_input:
        cmd = [
            lstmeval_bin,
            "--model", str(model_path),
            "--eval_listfile", str(eval_input),
        ]
        print(f"\n  $ {' '.join(cmd)}")
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                captured_lines.append(line)

    raw = "".join(captured_lines)
    if proc.returncode != 0:
        print(f"\n  [WARN] lstmeval exited with code {proc.returncode}; "
              f"continuing — last BCER/BWER (if any) parsed from output.")

    bcer, bwer = _parse_lstmeval_output(raw)
    return bcer, bwer, raw


# ─── Stage B: per-image OCR ──────────────────────────────────────────────────

def _read_eval_list(eval_list: Path) -> List[Path]:
    paths: List[Path] = []
    for raw in eval_list.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        paths.append(resolve_split_path(line, eval_list))
    return paths


def _pair_from_lstmf(lstmf: Path) -> Optional[Tuple[Path, Path]]:
    """Given a .lstmf path, derive the matching .png and .gt.txt siblings."""
    stem = lstmf.with_suffix("")  # drops .lstmf
    # Try common image extensions in order of likelihood for this dataset
    for ext in (".png", ".tif", ".tiff", ".jpg", ".jpeg"):
        img = Path(str(stem) + ext)
        if img.exists():
            break
    else:
        return None
    gt = Path(str(stem) + ".gt.txt")
    if not gt.exists():
        return None
    return img, gt


def run_per_image_ocr(
    tess_bin: str,
    model_path: Path,
    eval_list: Path,
) -> Tuple[List[dict], int, int]:
    """Run OCR on each .lstmf-derived image. Returns (samples, total_in_list, skipped)."""
    pytesseract.pytesseract.tesseract_cmd = tess_bin

    lang = model_path.stem  # e.g. "moe_hindi"
    tessdata_dir = str(model_path.parent.resolve())
    config = f"--oem 1 --psm 13 --tessdata-dir {tessdata_dir}"

    lstmfs = _read_eval_list(eval_list)
    total = len(lstmfs)
    print(f"\n  [Stage B] Per-image OCR over {total} .lstmf entries")
    print(f"           lang        = {lang}")
    print(f"           tessdata    = {tessdata_dir}")
    print(f"           tesseract   = {tess_bin}")

    samples: List[dict] = []
    skipped = 0

    for i, lstmf in enumerate(lstmfs):
        pair = _pair_from_lstmf(lstmf)
        if pair is None:
            skipped += 1
            if skipped <= 5:
                print(f"    [SKIP] No .png/.gt.txt sibling for: {lstmf}")
            continue
        img_path, gt_path = pair

        try:
            gt_text = gt_path.read_text(encoding="utf-8").strip()
        except Exception as e:
            print(f"    [WARN] Cannot read GT {gt_path}: {e}")
            skipped += 1
            continue

        try:
            pil_img = Image.open(img_path)
        except Exception as e:
            print(f"    [WARN] Cannot open image {img_path}: {e}")
            skipped += 1
            continue

        t0 = time.perf_counter()
        try:
            pred = pytesseract.image_to_string(
                pil_img, lang=lang, config=config).strip()
        except pytesseract.TesseractError as e:
            pred = ""
            print(f"    [WARN] OCR failed: {img_path.name}: {e}")
        elapsed_ms = (time.perf_counter() - t0) * 1000

        samples.append({
            "image": str(img_path),
            "ground_truth": gt_text,
            "prediction": pred,
            "cer": cer(pred, gt_text),
            "wer": wer(pred, gt_text),
            "time_ms": elapsed_ms,
        })

        if (i + 1) % 50 == 0 and samples:
            running_cer = sum(s["cer"] for s in samples) / len(samples)
            print(f"    {i+1}/{total} — running CER: {running_cer:.4f}")

    return samples, total, skipped


def aggregate(samples: List[dict]) -> dict:
    """Compute aggregate statistics over per-sample results."""
    if not samples:
        return {}
    cers = [s["cer"] for s in samples]
    wers = [s["wer"] for s in samples]
    times = [s["time_ms"] for s in samples]
    n = len(cers)
    sc = sorted(cers)
    mean_c = sum(cers) / n
    var_c = sum((c - mean_c) ** 2 for c in cers) / n
    return {
        "num_samples": n,
        "mean_cer": mean_c,
        "mean_wer": sum(wers) / n,
        "median_cer": sc[n // 2],
        "std_cer": var_c ** 0.5,
        "p95_cer": sc[int(n * 0.95)] if n >= 20 else sc[-1],
        "min_cer": sc[0],
        "max_cer": sc[-1],
        "mean_time_ms": sum(times) / n,
        "pct_cer_below_1": sum(1 for c in cers if c < 0.01) / n * 100,
        "pct_cer_below_5": sum(1 for c in cers if c < 0.05) / n * 100,
        "pct_cer_above_20": sum(1 for c in cers if c > 0.20) / n * 100,
    }


# ─── Reporting ───────────────────────────────────────────────────────────────

def print_lstmeval_report(bcer: Optional[float], bwer: Optional[float]) -> None:
    print(f"\n{'─'*60}")
    print(f"  STAGE A — lstmeval (native)")
    print(f"{'─'*60}")
    if bcer is None and bwer is None:
        print(f"  [ERROR] Could not parse BCER/BWER from lstmeval output.")
        return
    if bcer is not None:
        print(f"  BCER (Char Error Rate, eval): {bcer:7.4f}%")
    if bwer is not None:
        print(f"  BWER (Word Error Rate, eval): {bwer:7.4f}%")


def print_per_image_report(
    agg: dict,
    samples: List[dict],
    total: int,
    skipped: int,
    worst_n: int,
) -> None:
    print(f"\n{'─'*60}")
    print(f"  STAGE B — per-image OCR (pytesseract)")
    print(f"{'─'*60}")
    if not agg:
        print(f"  [ERROR] No samples evaluated.")
        return
    n = agg["num_samples"]
    print(f"  Samples evaluated: {n}/{total}  (skipped: {skipped})")
    print(f"  CER (mean):        {agg['mean_cer']:.4f}  ({agg['mean_cer']*100:.2f}%)")
    print(f"  WER (mean):        {agg['mean_wer']:.4f}  ({agg['mean_wer']*100:.2f}%)")
    print(f"  CER (median):      {agg['median_cer']:.4f}")
    print(f"  CER (std):         {agg['std_cer']:.4f}")
    print(f"  CER (P95):         {agg['p95_cer']:.4f}")
    print(f"  CER (min/max):     {agg['min_cer']:.4f} / {agg['max_cer']:.4f}")
    print(f"  CER < 1%:          {agg['pct_cer_below_1']:.1f}%")
    print(f"  CER < 5%:          {agg['pct_cer_below_5']:.1f}%")
    print(f"  CER > 20%:         {agg['pct_cer_above_20']:.1f}%")
    print(f"  Inference:         {agg['mean_time_ms']:.1f} ms/image")

    worst = sorted(samples, key=lambda s: s["cer"], reverse=True)[:worst_n]
    print(f"\n  Worst {len(worst)} samples:")
    for s in worst:
        name = Path(s["image"]).stem
        print(f"    {name}: CER={s['cer']:.4f}  WER={s['wer']:.4f}")
        print(f"      GT:   {s['ground_truth'][:60]}")
        print(f"      Pred: {s['prediction'][:60]}")


def save_json_report(
    output_path: Path,
    model_path: Path,
    eval_list: Path,
    lang: str,
    total: int,
    skipped: int,
    bcer: Optional[float],
    bwer: Optional[float],
    agg: dict,
    samples: List[dict],
    worst_n: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    worst = sorted(samples, key=lambda s: s["cer"], reverse=True)[:worst_n]
    payload = {
        "model_path": str(model_path),
        "lang": lang,
        "eval_list": str(eval_list),
        "num_samples_in_list": total,
        "num_samples_evaluated": agg.get("num_samples", 0),
        "num_samples_skipped": skipped,
        "lstmeval": {"bcer_pct": bcer, "bwer_pct": bwer},
        "per_image": agg,
        "worst_samples": [
            {
                "image": s["image"],
                "cer": s["cer"],
                "wer": s["wer"],
                "gt": s["ground_truth"],
                "pred": s["prediction"],
            }
            for s in worst
        ],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVED] {output_path}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a fine-tuned MoE Tesseract model on the "
                    "AnciDev validation set (CER + WER).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model-path", required=True, type=Path,
        help="Path to the fine-tuned <name>.traineddata file.",
    )
    parser.add_argument(
        "--eval-list", type=Path,
        default=DATA_DIR / ANCIDEV_BENCHMARK / "splits" / "eval_files.txt",
        help="File listing .lstmf paths (one per line). "
             "Defaults to datasets/AnciDev/splits/eval_files.txt.",
    )
    parser.add_argument(
        "--tess-bin", default=None,
        help="tesseract binary (default: /usr/local/tesseract-moe/bin/tesseract).",
    )
    parser.add_argument(
        "--lstmeval-bin", default=None,
        help="lstmeval binary (default: /usr/local/tesseract-moe/bin/lstmeval).",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Where to write JSON report. "
             "Default: outputs/reports/AnciDev_<model_stem>_eval.json",
    )
    parser.add_argument("--skip-lstmeval", action="store_true",
                        help="Skip Stage A (lstmeval).")
    parser.add_argument("--skip-per-image", action="store_true",
                        help="Skip Stage B (per-image pytesseract OCR).")
    parser.add_argument("--worst-n", type=int, default=600,
                        help="Number of worst samples to print/save (default: 600).")
    args = parser.parse_args()

    model_path: Path = args.model_path.resolve()
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        sys.exit(1)
    if not args.eval_list.exists():
        print(f"[ERROR] Eval list not found: {args.eval_list}")
        sys.exit(1)

    lang = model_path.stem
    output_path = args.output or (
        REPORTS_DIR / f"{ANCIDEV_BENCHMARK}_{lang}_eval.json"
    )

    print(f"\n{'='*60}")
    print("  AnciDev evaluation")
    print(f"  Model:     {model_path}")
    print(f"  Lang:      {lang}")
    print(f"  Eval list: {args.eval_list}")
    print(f"  Output:    {output_path}")
    print(f"{'='*60}")

    bcer: Optional[float] = None
    bwer: Optional[float] = None

    if not args.skip_lstmeval:
        lstmeval_bin = _resolve_bin("lstmeval", args.lstmeval_bin)
        bcer, bwer, _ = run_lstmeval(lstmeval_bin, model_path, args.eval_list)
        print_lstmeval_report(bcer, bwer)
    else:
        print("\n[Stage A] Skipped (--skip-lstmeval).")

    samples: List[dict] = []
    total = 0
    skipped = 0
    agg: dict = {}

    if not args.skip_per_image:
        tess_bin = _resolve_bin("tesseract", args.tess_bin)
        samples, total, skipped = run_per_image_ocr(
            tess_bin, model_path, args.eval_list)
        agg = aggregate(samples)
        print_per_image_report(agg, samples, total, skipped, args.worst_n)
    else:
        print("\n[Stage B] Skipped (--skip-per-image).")
        # Still record the list size for the JSON
        total = len(_read_eval_list(args.eval_list))

    save_json_report(
        output_path=output_path,
        model_path=model_path,
        eval_list=args.eval_list,
        lang=lang,
        total=total,
        skipped=skipped,
        bcer=bcer,
        bwer=bwer,
        agg=agg,
        samples=samples,
        worst_n=args.worst_n,
    )

    print("\n[DONE] AnciDev evaluation complete.")


if __name__ == "__main__":
    main()
