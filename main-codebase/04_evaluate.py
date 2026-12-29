#!/usr/bin/env python3
"""
Step 4: Evaluate Both Models on the SAME Test Set
===================================================
Reads test_manifest.txt (created by 01_prepare_data.py) and runs
BOTH models on IDENTICAL test images. Computes CER and WER for each.

Output:
  - Per-sample results for each model
  - Aggregate CER/WER comparison table
  - Statistical significance test (paired sign test)
  - JSON report saved to reports/

Usage:
  python 04_evaluate.py --benchmark synth_printed
"""

import argparse
import json
import time
import sys
import math
import os
from pathlib import Path
from typing import List, Tuple
from dataclasses import dataclass, field

import editdistance
import pytesseract
from PIL import Image
from ocr.config import (
    ANCIDEV_BENCHMARK, DATA_DIR, EXPERIMENTS_DIR, REPORTS_DIR, SYNTH_820_BENCHMARK,
    MODEL_A_NAME, MODEL_A_DESC, MODEL_A_VGSL,
    MODEL_B_NAME, MODEL_B_DESC, MODEL_B_VGSL,
)
from ocr.dataset_paths import evaluation_manifest, resolve_split_path


# ─── Metrics ──────────────────────────────────────────────────────────────────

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


# ─── Result Structures ────────────────────────────────────────────────────────

@dataclass
class SampleResult:
    image: str
    ground_truth: str
    prediction: str
    cer_val: float
    wer_val: float
    time_ms: float


@dataclass
class ModelReport:
    model_name: str
    model_desc: str
    vgsl: str
    model_path: str
    model_size_mb: float
    num_test_samples: int
    # Aggregates
    mean_cer: float
    mean_wer: float
    median_cer: float
    std_cer: float
    p95_cer: float
    min_cer: float
    max_cer: float
    mean_time_ms: float
    # Bands
    pct_cer_below_1: float
    pct_cer_below_5: float
    pct_cer_above_20: float
    # Raw
    samples: List[SampleResult] = field(default_factory=list)


# ─── Evaluation ───────────────────────────────────────────────────────────────

def use_patched_tesseract() -> None:
    """MoE models load only in the patched tesseract beside MOE_LSTMTRAINING."""
    patched = os.environ.get("MOE_LSTMTRAINING")
    if patched and Path(patched).with_name("tesseract").is_file():
        pytesseract.pytesseract.tesseract_cmd = str(Path(patched).with_name("tesseract"))


def load_test_manifest(manifest_path: Path) -> List[Tuple[str, str]]:
    """Load test_manifest.txt: tab-separated image_path \\t ground_truth."""
    pairs = []
    for line in manifest_path.read_text(encoding="utf-8").strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2:
            pairs.append((str(resolve_split_path(parts[0], manifest_path)), parts[1]))
    return pairs


def evaluate_model(
    model_name: str,
    model_desc: str,
    vgsl: str,
    model_path: Path,
    test_pairs: List[Tuple[str, str]],
) -> ModelReport:
    """
    Run one model on ALL test samples.
    Uses pytesseract for inference. PSM 13 (raw line) for pre-segmented lines.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    use_patched_tesseract()
    tessdata_dir = str(model_path.parent)
    results = []

    print(f"\n  Evaluating {model_name} on {len(test_pairs)} test samples...")

    for i, (img_path, gt_text) in enumerate(test_pairs):
        config = f"--oem 1 --psm 13 --tessdata-dir {tessdata_dir}"
        try:
            pil_img = Image.open(img_path)
        except Exception as e:
            print(f"    [WARN] Cannot open {img_path}: {e}")
            continue

        t0 = time.perf_counter()
        try:
            pred = pytesseract.image_to_string(
                pil_img, lang=model_name, config=config).strip()
        except pytesseract.TesseractError as e:
            pred = ""
            print(f"    [WARN] OCR failed: {Path(img_path).name}: {e}")
        elapsed_ms = (time.perf_counter() - t0) * 1000

        results.append(SampleResult(
            image=img_path,
            ground_truth=gt_text,
            prediction=pred,
            cer_val=cer(pred, gt_text),
            wer_val=wer(pred, gt_text),
            time_ms=elapsed_ms,
        ))

        # Progress
        if (i + 1) % 50 == 0:
            running_cer = sum(r.cer_val for r in results) / len(results)
            print(f"    {i+1}/{len(test_pairs)} — running CER: {running_cer:.4f}")

    if not results:
        raise ValueError(f"No valid test results for {model_name}")

    # ── Aggregate ──
    cers = [r.cer_val for r in results]
    wers = [r.wer_val for r in results]
    times = [r.time_ms for r in results]
    n = len(cers)
    sc = sorted(cers)
    mean_c = sum(cers) / n
    var_c = sum((c - mean_c) ** 2 for c in cers) / n

    model_size = model_path.stat().st_size / (1024 * 1024)

    return ModelReport(
        model_name=model_name,
        model_desc=model_desc,
        vgsl=vgsl,
        model_path=str(model_path),
        model_size_mb=model_size,
        num_test_samples=n,
        mean_cer=mean_c,
        mean_wer=sum(wers) / n,
        median_cer=sc[n // 2],
        std_cer=var_c ** 0.5,
        p95_cer=sc[int(n * 0.95)] if n >= 20 else sc[-1],
        min_cer=sc[0],
        max_cer=sc[-1],
        mean_time_ms=sum(times) / n,
        pct_cer_below_1=sum(1 for c in cers if c < 0.01) / n * 100,
        pct_cer_below_5=sum(1 for c in cers if c < 0.05) / n * 100,
        pct_cer_above_20=sum(1 for c in cers if c > 0.20) / n * 100,
        samples=results,
    )


# ─── Statistical Test ────────────────────────────────────────────────────────

def paired_sign_test(
    cers_a: List[float], cers_b: List[float], alpha: float = 0.05,
) -> Tuple[float, bool, str]:
    """
    Non-parametric paired sign test.
    Returns (p_value, is_significant, interpretation_string).
    """
    n = len(cers_a)
    assert n == len(cers_b), "Mismatched sample counts"

    better_b = 0   # MoE better
    better_a = 0   # Baseline better
    for a, b in zip(cers_a, cers_b):
        diff = a - b
        if abs(diff) < 1e-10:
            continue
        if diff > 0:
            better_b += 1
        else:
            better_a += 1

    total = better_a + better_b
    if total == 0:
        return 1.0, False, "No difference on any sample"

    k = min(better_a, better_b)
    mu = total * 0.5
    sigma = (total * 0.25) ** 0.5
    if sigma < 1e-10:
        return 1.0, False, "Insufficient variation"

    z = (k + 0.5 - mu) / sigma
    p_one = 0.5 * (1 + math.erf(z / (2 ** 0.5)))
    p_val = min(2 * p_one, 1.0)

    if p_val < alpha:
        if better_b > better_a:
            interp = f"MoE significantly better (p={p_val:.4f}, {better_b}/{total} wins)"
        else:
            interp = f"Baseline significantly better (p={p_val:.4f}, {better_a}/{total} wins)"
    else:
        interp = f"No significant difference (p={p_val:.4f})"

    return p_val, p_val < alpha, interp


# ─── Reporting ────────────────────────────────────────────────────────────────

def print_report(r: ModelReport, label: str, worst_n: int = 5) -> None:
    print(f"\n{'─'*60}")
    print(f"  {label}: {r.model_name}")
    print(f"  {r.model_desc}")
    print(f"{'─'*60}")
    print(f"  Test samples:    {r.num_test_samples}")
    print(f"  CER (mean):      {r.mean_cer:.4f}  ({r.mean_cer*100:.2f}%)")
    print(f"  WER (mean):      {r.mean_wer:.4f}  ({r.mean_wer*100:.2f}%)")
    print(f"  CER (median):    {r.median_cer:.4f}")
    print(f"  CER (std):       {r.std_cer:.4f}")
    print(f"  CER (P95):       {r.p95_cer:.4f}")
    print(f"  CER (min/max):   {r.min_cer:.4f} / {r.max_cer:.4f}")
    print(f"  CER < 1%:        {r.pct_cer_below_1:.1f}%")
    print(f"  CER < 5%:        {r.pct_cer_below_5:.1f}%")
    print(f"  CER > 20%:       {r.pct_cer_above_20:.1f}%")
    print(f"  Inference:       {r.mean_time_ms:.1f} ms/image")
    print(f"  Model size:      {r.model_size_mb:.1f} MB")

    worst = sorted(r.samples, key=lambda s: s.cer_val, reverse=True)
    print(f"\n  Worst {min(worst_n, len(worst))} samples:")
    for s in worst[:worst_n]:
        name = Path(s.image).stem
        print(f"    {name}: CER={s.cer_val:.4f}")
        print(f"      GT:   {s.ground_truth[:50]}")
        print(f"      Pred: {s.prediction[:50]}")


def print_comparison(ra: ModelReport, rb: ModelReport,
                     p_val: float, is_sig: bool, interp: str) -> None:
    cer_delta = rb.mean_cer - ra.mean_cer
    wer_delta = rb.mean_wer - ra.mean_wer
    cer_rel = (cer_delta / ra.mean_cer * 100) if ra.mean_cer > 0 else 0
    wer_rel = (wer_delta / ra.mean_wer * 100) if ra.mean_wer > 0 else 0
    speed_ratio = rb.mean_time_ms / ra.mean_time_ms if ra.mean_time_ms > 0 else 1
    size_delta = rb.model_size_mb - ra.model_size_mb

    print(f"\n{'#'*60}")
    print(f"  HEAD-TO-HEAD: Model A vs Model B")
    print(f"{'#'*60}")
    print(f"\n  {'Metric':<20} {'Model A':>12} {'Model B':>12} {'Delta':>12} {'Rel %':>8}")
    print(f"  {'-'*64}")
    print(f"  {'CER':<20} {ra.mean_cer:>11.4f} {rb.mean_cer:>11.4f} "
          f"{cer_delta:>+11.4f} {cer_rel:>+7.1f}%")
    print(f"  {'WER':<20} {ra.mean_wer:>11.4f} {rb.mean_wer:>11.4f} "
          f"{wer_delta:>+11.4f} {wer_rel:>+7.1f}%")
    print(f"  {'Inference (ms)':<20} {ra.mean_time_ms:>11.1f} {rb.mean_time_ms:>11.1f} "
          f"{rb.mean_time_ms - ra.mean_time_ms:>+11.1f} {(speed_ratio-1)*100:>+7.1f}%")
    print(f"  {'Model size (MB)':<20} {ra.model_size_mb:>11.1f} {rb.model_size_mb:>11.1f} "
          f"{size_delta:>+11.1f}")

    print(f"\n  Statistical test: Paired sign test")
    print(f"  p-value:          {p_val:.4f}")
    print(f"  Result:           {interp}")

    print(f"\n  {'='*40}")
    if is_sig and cer_delta < 0:
        print(f"  WINNER: Model B (MoE) — {abs(cer_rel):.1f}% CER reduction")
    elif is_sig and cer_delta > 0:
        print(f"  WINNER: Model A (Baseline) — {abs(cer_rel):.1f}% CER advantage")
    else:
        print(f"  RESULT: No statistically significant difference")
    print(f"  {'='*40}")
    print(f"{'#'*60}\n")


def save_results(
    ra: ModelReport, rb: ModelReport,
    p_val: float, is_sig: bool, interp: str,
    output_path: Path,
) -> None:
    """Save complete results as JSON."""
    def report_dict(r: ModelReport) -> dict:
        return {
            "model": r.model_name, "desc": r.model_desc, "vgsl": r.vgsl,
            "model_path": r.model_path, "model_size_mb": r.model_size_mb,
            "num_samples": r.num_test_samples,
            "mean_cer": r.mean_cer, "mean_wer": r.mean_wer,
            "median_cer": r.median_cer, "std_cer": r.std_cer,
            "p95_cer": r.p95_cer, "min_cer": r.min_cer, "max_cer": r.max_cer,
            "mean_time_ms": r.mean_time_ms,
            "pct_cer_below_1": r.pct_cer_below_1,
            "pct_cer_below_5": r.pct_cer_below_5,
            "pct_cer_above_20": r.pct_cer_above_20,
        }

    data = {
        "model_a": report_dict(ra),
        "model_b": report_dict(rb),
        "comparison": {
            "cer_delta": rb.mean_cer - ra.mean_cer,
            "wer_delta": rb.mean_wer - ra.mean_wer,
            "p_value": p_val,
            "is_significant": is_sig,
            "interpretation": interp,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[SAVED] {output_path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate both models on test set")
    parser.add_argument("--benchmark", choices=[
        "synth_printed", "iiit_hw_dev", "iiit_indic_hw",
        "real_printed", "synth_bilingual", ANCIDEV_BENCHMARK, SYNTH_820_BENCHMARK],
        default="synth_printed")
    args = parser.parse_args()

    # Load test manifest (SAME for both models)
    try:
        test_manifest = evaluation_manifest(DATA_DIR / args.benchmark / "splits")
    except FileNotFoundError as error:
        print(f"[ERROR] {error}")
        sys.exit(1)

    test_pairs = load_test_manifest(test_manifest)
    print(f"\n{'='*60}")
    print(f"  HINDI OCR EVALUATION")
    print(f"  Benchmark: {args.benchmark}")
    print(f"  Test samples: {len(test_pairs)}")
    print(f"{'='*60}")

    # Verify split checksum
    checksum_file = DATA_DIR / args.benchmark / "splits" / "split_checksum.txt"
    if checksum_file.exists():
        print(f"  Split info:\n{checksum_file.read_text().strip()}")

    # ── Locate models ──
    model_a_path = EXPERIMENTS_DIR / args.benchmark / MODEL_A_NAME / f"{MODEL_A_NAME}.traineddata"
    model_b_path = EXPERIMENTS_DIR / args.benchmark / MODEL_B_NAME / f"{MODEL_B_NAME}.traineddata"

    if not model_a_path.exists():
        print(f"[ERROR] Model A not found: {model_a_path}")
        print(f"  Run 02_train_model_a.py --benchmark {args.benchmark}")
        sys.exit(1)
    if not model_b_path.exists():
        print(f"[ERROR] Model B not found: {model_b_path}")
        print(f"  Run 03_train_model_b.py --benchmark {args.benchmark}")
        sys.exit(1)

    # ── Evaluate Model A ──
    report_a = evaluate_model(
        MODEL_A_NAME, MODEL_A_DESC, MODEL_A_VGSL, model_a_path, test_pairs)
    print_report(report_a, "MODEL A (Baseline)")

    # ── Evaluate Model B ──
    report_b = evaluate_model(
        MODEL_B_NAME, MODEL_B_DESC, MODEL_B_VGSL, model_b_path, test_pairs)
    print_report(report_b, "MODEL B (MoE)")

    # ── Statistical Comparison ──
    cers_a = [s.cer_val for s in report_a.samples]
    cers_b = [s.cer_val for s in report_b.samples]
    p_val, is_sig, interp = paired_sign_test(cers_a, cers_b)

    print_comparison(report_a, report_b, p_val, is_sig, interp)

    # ── Save ──
    report_path = REPORTS_DIR / f"{args.benchmark}_results.json"
    save_results(report_a, report_b, p_val, is_sig, interp, report_path)

    print(f"\n[DONE] Full results: {report_path}")


if __name__ == "__main__":
    main()
