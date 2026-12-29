#!/usr/bin/env python3
"""
Manuscript-level train/validation lists for a folder of line images.

Use only if the released dataset does not already define its splits.

  python make_splits.py --images DIR/images --texts DIR/texts --out datasets/Extended-AnciDev
  python convert_dataset.py --dataset-dir datasets/Extended-AnciDev \\
      --train datasets/Extended-AnciDev/lists/train.txt \\
      --val datasets/Extended-AnciDev/lists/val.txt

The manuscript name is taken from the file name by removing the leading
"<line number>_<page>_". Check the printed groups before training.
"""
import argparse
import random
import re
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--texts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    groups = defaultdict(list)
    skipped = 0
    for image in sorted(args.images.iterdir()):
        text_file = args.texts / f"{image.stem}.txt"
        text = " ".join(text_file.read_text(encoding="utf-8-sig").split()) if text_file.is_file() else ""
        if not text or " " in str(image.resolve()):
            skipped += 1
            continue
        groups[re.sub(r"^\d+_\d+_", "", image.stem)].append(f"{image.resolve()} {text}")

    names = sorted(groups)
    random.Random(args.seed).shuffle(names)
    total = sum(len(v) for v in groups.values())
    validation, count = [], 0
    for name in names:  # whole manuscripts, without overshooting the target
        if count + len(groups[name]) <= total * args.val_fraction:
            validation.append(name)
            count += len(groups[name])

    lists = args.out / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    for split, wanted in (("train", [n for n in names if n not in validation]), ("val", validation)):
        lines = [line for name in sorted(wanted) for line in groups[name]]
        (lists / f"{split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{split}: {len(lines)} lines from {len(wanted)} manuscripts")
        for name in sorted(wanted):
            print(f"    {len(groups[name]):6d}  {name}")
    print(f"skipped (no transcription, or space in path): {skipped}")


if __name__ == "__main__":
    main()
