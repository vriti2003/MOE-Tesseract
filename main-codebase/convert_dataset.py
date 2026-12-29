#!/usr/bin/env python3
"""
Convert Custom Dataset to Benchmark Format
============================================
Reads your train/val/test text files where each line is:
  /path/to/image.png  ground truth text here
  (separated by a single space — split on first space only)

Produces the four files required by train_engine.py and 04_evaluate.py:
  splits/train_files.txt    .lstmf paths for lstmtraining
  splits/eval_files.txt     .lstmf paths for lstmtraining eval
  splits/test_manifest.txt  image_path<TAB>ground_truth
  splits/split_checksum.txt integrity hash

Why we write a .box file:
  Tesseract's lstm.train config requires a WordStr .box file alongside
  each image. Passing only a .gt.txt is NOT sufficient — Tesseract will
  error with "Cannot read box data". We create the .box file ourselves
  from the image dimensions and ground truth text.

Usage:
  python convert_dataset.py \\
      --train /path/to/train.txt \\
      --val   /path/to/val.txt   \\
      --test  /path/to/test.txt  \\
      --benchmark synth_printed

  python convert_dataset.py --train train.txt --val val.txt \\
      --test test.txt --dry-run
"""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

from PIL import Image

from ocr.config import DATA_DIR
from ocr.dataset_paths import split_path


# ─── Parse input file ────────────────────────────────────────────────────────

def parse_input_file(txt_path: Path) -> List[Tuple[Path, str]]:
    """
    Read a text file where each line is:
      image_path<SPACE>ground truth text

    Split on the FIRST space only so ground truth can contain spaces.
    Skips blank lines and missing image files.
    """
    if not txt_path.exists():
        raise FileNotFoundError(f"Input file not found: {txt_path}")

    pairs = []
    skipped_missing = 0
    skipped_bad = 0

    for lineno, raw in enumerate(
            txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue

        parts = line.split(" ", 1)
        if len(parts) < 2:
            skipped_bad += 1
            if skipped_bad <= 3:
                print(f"  [WARN] line {lineno}: no space found, skipping: "
                      f"{line[:60]}")
            continue

        img_path = Path(parts[0].strip())
        gt_text  = parts[1].strip()

        if not gt_text:
            skipped_bad += 1
            continue

        if not img_path.exists():
            skipped_missing += 1
            if skipped_missing <= 3:
                print(f"  [WARN] line {lineno}: not found: {img_path}")
            continue

        pairs.append((img_path, gt_text))

    if skipped_missing:
        print(f"  [WARN] {skipped_missing} images not found (skipped)")
    if skipped_bad:
        print(f"  [INFO] {skipped_bad} malformed lines skipped")

    return pairs


# ─── WordStr box file ─────────────────────────────────────────────────────────

def write_wordstr_box(img_path: Path, gt_text: str, box_path: Path) -> None:
    """
    Write a WordStr .box file for one line image.

    Tesseract lstm.train requires this format — it does NOT accept .gt.txt
    alone (causes "Cannot read box data" error).

    Format:
      WordStr <left> <bottom> <right> <top> <page> #<text>
      <TAB> <left> <bottom> <right> <top> <page>
    """
    try:
        with Image.open(img_path) as img:
            w, h = img.size
    except Exception:
        w, h = 3200, 120  # safe fallback

    # Tesseract box coords: origin is BOTTOM-LEFT, y-axis inverted
    # For a full-line box: left=0, bottom=0, right=w, top=h
    box_path.write_text(
        # FIX: No EOL line — \t0 0 0 0 0 gets stored in lstmf transcription
        # causing "Can't encode transcription: '...\t0'" in lstmtraining.
        f"WordStr 0 0 {w} {h} 0 #{gt_text}\n",
        encoding="utf-8"
    )


# ─── Generate .lstmf files ────────────────────────────────────────────────────

def generate_lstmf(
    pairs: List[Tuple[Path, str]],
    lstmf_dir: Path,
    prefix: str,
    dry_run: bool = False,
) -> List[str]:
    """
    For each (image, gt_text) pair:
      1. Copy image to lstmf_dir under a stable name
      2. Write WordStr .box file (required by lstm.train)
      3. Write .gt.txt alongside it
      4. Run: tesseract <image> <base> --psm 13 --dpi 300 lstm.train
      5. Collect the .lstmf path
    """
    lstmf_dir.mkdir(parents=True, exist_ok=True)
    lstmf_paths = []
    failed = 0

    for idx, (img_path, gt_text) in enumerate(pairs):
        safe_name  = f"{prefix}_{idx:06d}_{img_path.stem}"
        target_img = lstmf_dir / f"{safe_name}{img_path.suffix}"
        target_box = lstmf_dir / f"{safe_name}.box"
        target_gt  = lstmf_dir / f"{safe_name}.gt.txt"
        lstmf_out  = lstmf_dir / f"{safe_name}.lstmf"
        out_base   = lstmf_dir / safe_name

        if dry_run:
            lstmf_paths.append(str(lstmf_out))
            continue

        # Resume: skip if already done
        if lstmf_out.exists():
            lstmf_paths.append(str(lstmf_out))
            continue

        # Copy image
        if not target_img.exists():
            shutil.copy2(img_path, target_img)

        # Write WordStr box (FIX: this is what lstm.train actually reads)
        write_wordstr_box(target_img, gt_text, target_box)

        # Also write .gt.txt (used by lstmeval and 04_evaluate.py)
        target_gt.write_text(gt_text, encoding="utf-8")

        # Generate .lstmf
        cmd = [
            "tesseract", str(target_img), str(out_base),
            "--psm", "13", "--dpi", "300", "lstm.train",
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30)
            if lstmf_out.exists():
                lstmf_paths.append(str(lstmf_out))
            else:
                failed += 1
                if failed <= 3:
                    err = (result.stderr or "").strip().split("\n")[0]
                    print(f"  [WARN] {img_path.name}: {err[:80]}")
        except subprocess.TimeoutExpired:
            failed += 1
            if failed <= 3:
                print(f"  [WARN] timeout: {img_path.name}")
        except Exception as e:
            failed += 1
            if failed <= 3:
                print(f"  [WARN] {img_path.name}: {e}")

        if (idx + 1) % 500 == 0:
            pct = (idx + 1) / len(pairs) * 100
            print(f"  [{pct:5.1f}%] {idx+1}/{len(pairs)}  "
                  f"ok={len(lstmf_paths)}  failed={failed}")

    if failed:
        print(f"  Total failed: {failed}/{len(pairs)}")

    return lstmf_paths


# ─── Write split files ────────────────────────────────────────────────────────

def write_splits(
    train_lstmf: List[str],
    eval_lstmf:  List[str],
    test_pairs:  List[Tuple[Path, str]],
    splits_dir:  Path,
) -> None:
    """Write the four split files consumed by train_engine.py / 04_evaluate.py."""
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_list    = splits_dir / "train_files.txt"
    eval_list     = splits_dir / "eval_files.txt"
    test_manifest = splits_dir / "test_manifest.txt"

    train_list.write_text("\n".join(split_path(Path(p), train_list) for p in train_lstmf) + "\n")
    eval_list.write_text("\n".join(split_path(Path(p), eval_list) for p in eval_lstmf) + "\n")

    with open(test_manifest, "w", encoding="utf-8") as f:
        for img_path, gt_text in test_pairs:
            f.write(f"{split_path(img_path, test_manifest)}\t{gt_text}\n")

    content   = (train_list.read_text() + eval_list.read_text() +
                 test_manifest.read_text())
    checksum  = hashlib.sha256(content.encode()).hexdigest()[:16]
    (splits_dir / "split_checksum.txt").write_text(
        f"source=custom_dataset\n"
        f"train={len(train_lstmf)}\neval={len(eval_lstmf)}\n"
        f"test={len(test_pairs)}\nsha256_prefix={checksum}\n"
    )

    print(f"\n[SPLITS] {splits_dir}")
    print(f"  train_files.txt    {len(train_lstmf):>6} .lstmf paths")
    print(f"  eval_files.txt     {len(eval_lstmf):>6} .lstmf paths")
    print(f"  test_manifest.txt  {len(test_pairs):>6} pairs")
    print(f"  split_checksum     {checksum}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Convert custom dataset to benchmark format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Input file format — one entry per line, first space separates path from text:
  /data/hindi/img001.png नमस्ते भारत, यह परीक्षण वाक्य है
  /data/hindi/img002.tif कृत्रिम बुद्धिमत्ता आधुनिक तकनीक है

Examples:
  python convert_dataset.py \\
      --train data/train.txt --val data/val.txt --test data/test.txt

  # Dry run: validate paths without generating .lstmf
  python convert_dataset.py \\
      --train train.txt --val val.txt --test test.txt --dry-run
        """,
    )
    parser.add_argument("--train",     required=True)
    parser.add_argument("--val",       required=True)
    parser.add_argument("--test",      help="Optional; without it no test lines are written")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--benchmark", default="synth_printed",
                             help="Write under datasets/<benchmark> (default: synth_printed)")
    destination.add_argument("--dataset-dir", type=Path,
                             help="Write the prepared splits under this dataset directory")
    parser.add_argument("--dry-run",   action="store_true",
                        help="Validate paths only; skip .lstmf generation")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve() if args.dataset_dir else DATA_DIR / args.benchmark
    splits_dir = dataset_dir / "splits"
    lstmf_dir  = splits_dir / "lstmf"

    print(f"\n{'='*60}")
    print(f"  CONVERT DATASET → BENCHMARK FORMAT")
    print(f"  Dataset:    {dataset_dir}")
    print(f"  Output:     {splits_dir}")
    print(f"{'='*60}\n")

    # Parse
    print("[1/4] Parsing input files...")
    train_pairs = parse_input_file(Path(args.train))
    eval_pairs  = parse_input_file(Path(args.val))
    test_pairs  = parse_input_file(Path(args.test)) if args.test else []

    print(f"\n  Train: {len(train_pairs):>7,} pairs")
    print(f"  Val:   {len(eval_pairs):>7,} pairs")
    print(f"  Test:  {len(test_pairs):>7,} pairs")

    if not train_pairs:
        print("\n[ERROR] No valid training pairs found.")
        sys.exit(1)

    # Sample
    print("\n[SAMPLE] First 2 lines from train.txt:")
    for img, gt in train_pairs[:2]:
        print(f"  img: {img.name}")
        print(f"  gt:  {gt[:70]}{'...' if len(gt)>70 else ''}")
        print()

    if args.dry_run:
        print("[DRY RUN] Check the counts and warnings before generating .lstmf files.")
        return

    if not shutil.which("tesseract"):
        print("[ERROR] tesseract not found. Install Tesseract 5.")
        sys.exit(1)

    # Train lstmf
    print(f"\n[2/4] Generating .lstmf for {len(train_pairs):,} train pairs...")
    print("      (each pair: copy image → write .box → run tesseract lstm.train)")
    train_lstmf = generate_lstmf(train_pairs, lstmf_dir, "train")

    # Eval lstmf
    print(f"\n[3/4] Generating .lstmf for {len(eval_pairs):,} val pairs...")
    eval_lstmf = generate_lstmf(eval_pairs, lstmf_dir, "eval")

    if not train_lstmf:
        print("\n[ERROR] Zero .lstmf generated for train. Check image format.")
        sys.exit(1)

    # Write split files
    print("\n[4/4] Writing split files...")
    write_splits(train_lstmf, eval_lstmf, test_pairs, splits_dir)

    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"\n  Next steps:")
    print(f'    python 02_train_model_a.py --dataset-dir "{dataset_dir}"')
    print(f'    python 03_train_model_b.py --dataset-dir "{dataset_dir}"')
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
