#!/usr/bin/env python3
"""
Step 1: Prepare Data
=====================
Generates synthetic Hindi data from your local fonts directory and creates
a SINGLE train/eval/test split saved to disk.

Both Model A and Model B will read the SAME split files.

Usage:
  # Use your fonts directory explicitly
  python 01_prepare_data.py --benchmark synth_printed \\
      --fonts-dir /path/to/hindi_fonts

  # Set it permanently in config.py USER_FONTS_DIR instead
  python 01_prepare_data.py --benchmark synth_printed --num-pages 100

  # Real / external benchmarks (no font dir needed)
  python 01_prepare_data.py --benchmark real_printed
"""

import argparse
import os
import subprocess
import shutil
import random
import hashlib
from pathlib import Path
from typing import List, Tuple, Optional

from ocr.config import DATA_DIR, HP, BENCHMARKS
from ocr.dataset_paths import split_path

# ─── Default Fonts Directory ──────────────────────────────────────────────────
# Set this to your Hindi fonts path. Can also be overridden via --fonts-dir CLI.
DEFAULT_FONTS_DIR = os.environ.get("HINDI_FONTS_DIR", "fonts")

# ─── Hindi Corpus ─────────────────────────────────────────────────────────────
HINDI_CORPUS = """नमस्ते भारत, यह एक परीक्षण वाक्य है।
हिंदी भाषा में ओसीआर सटीकता का मूल्यांकन।
श्री राम ने अयोध्या में जन्म लिया।
कृपया अपना नाम और पता लिखें।
भारतीय संविधान का अनुच्छेद 370 हटाया गया।
विज्ञान और प्रौद्योगिकी में भारत का योगदान।
क्षत्रिय, ज्ञान, श्रेष्ठ, अनुष्ठान, संस्कृत।
दिनांक: 15/03/2024 | समय: 14:30 बजे।
कुल राशि: ₹1,25,000.00 (एक लाख पच्चीस हज़ार)।
रोगी का नाम: राहुल शर्मा | आयु: 35 वर्ष।
गुरुग्राम, हरियाणा से दिल्ली की दूरी लगभग 30 किलोमीटर है।
प्रधानमंत्री श्री नरेन्द्र मोदी ने आज संसद को संबोधित किया।
अंतरिक्ष अनुसंधान में इसरो की उपलब्धियाँ उल्लेखनीय हैं।
सूचना प्रौद्योगिकी अधिनियम, 2000 की धारा 66अ।
कृत्रिम बुद्धिमत्ता और यंत्र अधिगम आधुनिक तकनीक हैं।
भारत की जनसंख्या 1.4 अरब से अधिक है।
हिमालय पर्वत की सबसे ऊँची चोटी माउंट एवरेस्ट है।
राष्ट्रीय भाषा हिंदी पूरे देश में बोली जाती है।
"""

BILINGUAL_CORPUS = """Patient Name: राहुल शर्मा | Age: 35 years
Invoice #INV-2024-0087 dated 15/03/2024
Total Amount: ₹1,25,000.00 (One Lakh Twenty Five Thousand)
Address: 42, महात्मा गांधी रोड, New Delhi - 110001
Email: rahul.sharma@example.com | Phone: +91 98765 43210
Section 3.2: कृत्रिम बुद्धिमत्ता का परिचय (Introduction to AI)
Registration No: DL-05-AB-1234 | Valid until: 31/12/2025
डॉ. प्रिया सिंह, MBBS, MD (Medicine), AIIMS Delhi
Report Date: 22/07/2024 | Blood Group: B+ve
"""


# ─── Font Discovery ────────────────────────────────────────────────────────────

def _extract_font_family_name(ttf_path: str) -> Optional[str]:
    """
    Extract the registered family name from inside a TTF/TTF file.

    text2image --font expects the font's internal family name
    (e.g. "Lohit Devanagari"), NOT the filename (e.g. "lohit-devanagari.ttf").

    Uses fonttools if available; falls back to filename stem.
    """
    try:
        from fontTools.ttLib import TTFont  # optional dependency
        tt = TTFont(ttf_path, lazy=True)
        name_table = tt['name']

        # nameID 1 = Family Name  (preferred for text2image)
        # nameID 4 = Full Name    (fallback)
        for name_id in [1, 4]:
            # Platform 3 (Windows), encoding 1, language English
            rec = name_table.getName(nameID=name_id,
                                     platformID=3, platEncID=1, langID=0x409)
            if rec:
                return rec.toUnicode().strip()
            # Platform 1 (Mac) fallback
            rec = name_table.getName(nameID=name_id,
                                     platformID=1, platEncID=0)
            if rec:
                return rec.toStr().strip()

    except ImportError:
        pass  # fonttools not installed: fall back to filename
    except Exception:
        pass  # Corrupt or unreadable font file

    # Last resort: derive from filename
    stem = Path(ttf_path).stem
    return stem.replace("-", " ").replace("_", " ")


def scan_fonts_directory(fonts_dir: str) -> List[str]:
    """
    Scan a directory for .ttf and .TTF files and return their registered
    family names, de-duplicated and sorted.

    Returns a list of font family names ready to pass to text2image --font.
    """
    fonts_path = Path(fonts_dir)
    if not fonts_path.exists():
        raise FileNotFoundError(
            f"Fonts directory not found: {fonts_dir}\n"
            f"Check the path — it should contain .ttf or .TTF files."
        )

    # Collect both .ttf and .TTF (macOS filesystem is case-sensitive in some configs)
    ttf_files = sorted(
        list(fonts_path.glob("**/*.ttf")) +
        list(fonts_path.glob("**/*.TTF"))
    )

    if not ttf_files:
        raise FileNotFoundError(
            f"No .ttf or .TTF files found in: {fonts_dir}\n"
            f"Found files: {list(fonts_path.iterdir())[:5]}"
        )

    print(f"[FONTS] Found {len(ttf_files)} TTF files in {fonts_dir}")

    # Extract registered family names
    seen = set()
    names = []
    failed = 0

    for ttf in ttf_files:
        name = _extract_font_family_name(str(ttf))
        if name and name not in seen:
            seen.add(name)
            names.append(name)
        elif not name:
            failed += 1

    if failed:
        print(f"[FONTS] {failed} font files could not be read (skipped)")

    names.sort()
    print(f"[FONTS] Extracted {len(names)} unique font family names")
    print(f"[FONTS] Sample names: {names[:5]}")
    return names


def verify_fonts_with_text2image(
    font_names: List[str],
    fonts_dir: str,
    corpus_file: Path,
    max_test: int = 20,
) -> List[str]:
    """
    Probe font names against text2image to find which ones actually render
    Hindi text. Returns only verified working fonts.

    text2image may reject a font if:
      - The name doesn't match its fontconfig name in the custom dir
      - The font doesn't cover the Devanagari Unicode block
      - Pango can't find it via fontconfig

    Args:
        max_test: Maximum number of fonts to probe (set higher = slower but
                  more complete discovery; lower = faster for large font sets)
    """
    if not shutil.which("text2image"):
        print("[WARN] text2image not found; skipping font verification")
        return font_names

    working = []
    probe_text = "नमस्ते"  # Short Hindi word for quick probe
    probe_file = corpus_file.parent / "_probe.txt"
    probe_file.write_text(probe_text, encoding="utf-8")

    print(f"[FONTS] Probing up to {min(max_test, len(font_names))} fonts "
          f"against text2image...")

    for font in font_names[:max_test]:
        probe_base = corpus_file.parent / "_probe_out"
        result = subprocess.run(
            ["text2image",
             "--text", str(probe_file),
             "--outputbase", str(probe_base),
             "--font", font,
             "--fonts_dir", fonts_dir,
             "--ptsize", "14",
             "--resolution", "300",
             "--xsize", "600",
             "--ysize", "120"],
            capture_output=True, text=True, timeout=10,
        )

        # Clean up probe output files
        for ext in [".tif", ".box"]:
            p = Path(str(probe_base) + ext)
            if p.exists():
                p.unlink()

        if result.returncode == 0:
            working.append(font)
        # else: font failed (not found or can't render Hindi) — silently skip

    probe_file.unlink(missing_ok=True)

    if not working:
        print("[WARN] No fonts verified via text2image probe.")
        print("  Possible causes:")
        print("  1. fontconfig can't find fonts — check fonts_dir path is absolute")
        print("  2. Font names from TTF metadata don't match fontconfig names")
        print("  3. Fonts don't cover Devanagari Unicode block (U+0900-U+097F)")
        print("  Falling back to all scanned font names (some may fail silently).")
        return font_names[:max_test]

    print(f"[FONTS] {len(working)}/{min(max_test, len(font_names))} fonts "
          f"verified working with text2image")
    if len(font_names) > max_test:
        # Include the unprobed remainder (assume they work; errors are skipped)
        remaining = [f for f in font_names[max_test:] if f not in working]
        return working + remaining

    return working


# ─── Synthetic Data Generation ────────────────────────────────────────────────

def generate_synthetic_hindi(
    output_dir: Path,
    fonts_dir: str,
    num_pages: int = 80,
    corpus: str = HINDI_CORPUS,
    degrade: bool = True,
) -> List[Path]:
    """
    Generate synthetic Hindi line images using text2image with your custom fonts.

    Args:
        output_dir: Where to write .tif + .gt.txt pairs
        fonts_dir:  Path to your Hindi fonts directory (e.g. your 1472_hindi_fonts)
        num_pages:  Number of pages to generate (each yields multiple line pairs)
        corpus:     Hindi text corpus to render
        degrade:    Apply noise/rotation augmentation for robustness
    """
    if not shutil.which("text2image"):
        raise RuntimeError(
            "text2image not found. Build Tesseract from source with:\n"
            "  sudo apt install libpango1.0-dev libcairo2-dev\n"
            "  cd tesseract && make training && sudo make training-install"
        )

    # Validate fonts dir exists before doing anything
    fonts_path = Path(fonts_dir)
    if not fonts_path.exists():
        raise FileNotFoundError(
            f"Fonts directory not found: {fonts_dir}\n"
            f"Check the path in config.py (USER_FONTS_DIR) or --fonts-dir argument."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_file = output_dir / "_corpus.txt"
    corpus_file.write_text(corpus, encoding="utf-8")

    # Step 1: Scan fonts directory for TTF names
    font_names = scan_fonts_directory(fonts_dir)

    # Step 2: Verify which ones text2image can actually render
    font_names = verify_fonts_with_text2image(
        font_names, fonts_dir, corpus_file, max_test=50)

    if not font_names:
        raise RuntimeError(
            f"No working Hindi fonts found in {fonts_dir}.\n"
            f"Ensure fonts cover the Devanagari block (U+0900-U+097F) and\n"
            f"Pango/fontconfig can locate them via the fonts_dir path."
        )

    print(f"[DATA] Generating data with {len(font_names)} verified fonts")

    exposures = [0, 1, 2] if degrade else [0]
    generated = []
    page = 0
    font_failures = {}  # Track per-font failures to skip persistent failures

    for font in font_names:
        for exp in exposures:
            if page >= num_pages:
                break

            # Skip fonts that have failed 3+ times
            if font_failures.get(font, 0) >= 3:
                continue

            safe_font = font.replace(" ", "_").replace("/", "_")
            base = output_dir / f"hin_{safe_font}_exp{exp}_{page:04d}"

            cmd = [
                "text2image",
                "--text", str(corpus_file),
                "--outputbase", str(base),
                "--font", font,
                "--fonts_dir", fonts_dir,   # ← your custom directory
                "--ptsize", "14",
                "--resolution", "300",
                "--xsize", "3600",
                "--ysize", "480",
                "--margin", "20",
                "--leading", "16",
                "--exposure", str(exp),
                "--char_spacing", "0.0",
            ]
            if degrade:
                cmd.extend(["--degrade_image", "true"])

            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60)
            tif = Path(str(base) + ".tif")
            box = Path(str(base) + ".box")

            if result.returncode == 0 and tif.exists():
                lines = _extract_lines_from_box(box)
                line_count = 0
                for i, line_text in enumerate(lines):
                    line_text = line_text.strip()
                    if not line_text:
                        continue
                    gt_name = f"{base.stem}_L{i:03d}"
                    gt_path = output_dir / f"{gt_name}.gt.txt"
                    gt_path.write_text(line_text, encoding="utf-8")
                    img_link = output_dir / f"{gt_name}.tif"
                    if not img_link.exists():
                        try:
                            img_link.symlink_to(tif.resolve())
                        except OSError:
                            shutil.copy2(tif, img_link)
                    generated.append(img_link)
                    line_count += 1

                if line_count > 0:
                    page += 1
                    font_failures[font] = 0  # Reset failure count on success
                else:
                    font_failures[font] = font_failures.get(font, 0) + 1
            else:
                font_failures[font] = font_failures.get(font, 0) + 1
                if result.stderr and font_failures[font] == 1:
                    print(f"  [WARN] '{font}' exp={exp}: "
                          f"{result.stderr.strip()[:100]}")

        if page >= num_pages:
            break

    corpus_file.unlink(missing_ok=True)

    skipped = sum(1 for f, c in font_failures.items() if c >= 3)
    if skipped:
        print(f"[FONTS] {skipped} fonts skipped (too many failures)")

    print(f"[DATA] Generated {len(generated)} Hindi line samples "
          f"from {page} pages using {len(font_names) - skipped} fonts")
    return generated


# ─── Box File Parser ──────────────────────────────────────────────────────────

def _extract_lines_from_box(box_file: Path) -> List[str]:
    """Extract line texts from a text2image .box file."""
    if not box_file.exists():
        return []
    lines = []
    current = []
    prev_bottom = -1
    try:
        for raw in box_file.read_text(encoding="utf-8").strip().split("\n"):
            parts = raw.split()
            if len(parts) < 5:
                continue
            char = parts[0]
            bottom = int(parts[2])
            if prev_bottom >= 0 and abs(bottom - prev_bottom) > 20:
                if current:
                    lines.append("".join(current))
                    current = []
            current.append(char if char != "\t" else " ")
            prev_bottom = bottom
        if current:
            lines.append("".join(current))
    except Exception:
        pass
    return lines


# ─── Three-Way Split ──────────────────────────────────────────────────────────

def create_three_way_split(
    all_samples_dir: Path,
    splits_dir: Path,
) -> Tuple[Path, Path, Path]:
    """
    Create train/eval/test split and save to disk.
    Uses HP.seed → IDENTICAL splits for both models.

    Split files written:
      splits_dir/train_files.txt   — .lstmf paths for lstmtraining
      splits_dir/eval_files.txt    — .lstmf paths for lstmtraining eval
      splits_dir/test_manifest.txt — image_path<TAB>ground_truth per line
      splits_dir/split_checksum.txt — SHA-256 prefix for integrity check
    """
    splits_dir.mkdir(parents=True, exist_ok=True)

    image_exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    pairs = []
    for img in sorted(all_samples_dir.iterdir()):
        if img.suffix.lower() not in image_exts:
            continue
        gt = all_samples_dir / (img.stem + ".gt.txt")
        if gt.exists():
            text = gt.read_text(encoding="utf-8").strip()
            if text:
                pairs.append((str(img), text))

    if len(pairs) < 3:
        raise ValueError(
            f"Need at least 3 image+gt pairs, found {len(pairs)} "
            f"in {all_samples_dir}"
        )

    random.seed(HP.seed)
    random.shuffle(pairs)

    n = len(pairs)
    n_train = max(1, int(n * HP.train_ratio))
    n_eval = max(1, int(n * HP.eval_ratio))
    n_test = n - n_train - n_eval
    if n_test < 1:
        n_test = 1
        n_train = n - n_eval - n_test

    train_pairs = pairs[:n_train]
    eval_pairs  = pairs[n_train:n_train + n_eval]
    test_pairs  = pairs[n_train + n_eval:]

    # Generate .lstmf for train and eval
    lstmf_dir = splits_dir / "lstmf"
    lstmf_dir.mkdir(exist_ok=True)
    train_lstmf = _generate_lstmf_for_split(train_pairs, lstmf_dir, "train")
    eval_lstmf  = _generate_lstmf_for_split(eval_pairs,  lstmf_dir, "eval")

    train_list    = splits_dir / "train_files.txt"
    eval_list     = splits_dir / "eval_files.txt"
    test_manifest = splits_dir / "test_manifest.txt"

    train_list.write_text("\n".join(split_path(Path(p), train_list) for p in train_lstmf) + "\n")
    eval_list.write_text("\n".join(split_path(Path(p), eval_list) for p in eval_lstmf) + "\n")
    with open(test_manifest, "w", encoding="utf-8") as f:
        for img_path, gt_text in test_pairs:
            f.write(f"{split_path(Path(img_path), test_manifest)}\t{gt_text}\n")

    # Integrity checksum
    all_content = (train_list.read_text() +
                   eval_list.read_text() +
                   test_manifest.read_text())
    checksum = hashlib.sha256(all_content.encode()).hexdigest()[:16]
    (splits_dir / "split_checksum.txt").write_text(
        f"seed={HP.seed}\n"
        f"total={n}\ntrain={len(train_pairs)}\n"
        f"eval={len(eval_pairs)}\ntest={len(test_pairs)}\n"
        f"sha256_prefix={checksum}\n"
    )

    print(f"[SPLIT] Train: {len(train_pairs)}, Eval: {len(eval_pairs)}, "
          f"Test: {len(test_pairs)} (seed={HP.seed})")
    print(f"[SPLIT] Checksum: {checksum}  (must match for both models)")
    print(f"[SPLIT] Files saved to: {splits_dir}")
    return train_list, eval_list, test_manifest


def _generate_lstmf_for_split(
    pairs: List[Tuple[str, str]],
    lstmf_dir: Path,
    prefix: str,
) -> List[str]:
    """Generate .lstmf binary training files for a set of image+gt pairs."""
    lstmf_paths = []
    for img_path, gt_text in pairs:
        img = Path(img_path)
        stem = f"{prefix}_{img.stem}"
        target_img = lstmf_dir / f"{stem}{img.suffix}"
        target_gt  = lstmf_dir / f"{stem}.gt.txt"
        if not target_img.exists():
            shutil.copy2(img, target_img)
        target_gt.write_text(gt_text, encoding="utf-8")

        output_base = lstmf_dir / stem
        cmd = ["tesseract", str(target_img), str(output_base),
               "--psm", "13", "--dpi", "300", "lstm.train"]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (subprocess.TimeoutExpired, Exception):
            continue

        lstmf = lstmf_dir / f"{stem}.lstmf"
        if lstmf.exists():
            lstmf_paths.append(str(lstmf))

    return lstmf_paths


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Step 1: Prepare Hindi OCR benchmark data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python 01_prepare_data.py --benchmark synth_printed \\
      --fonts-dir /path/to/hindi_fonts

  python 01_prepare_data.py --benchmark synth_printed \\
      --fonts-dir /path/to/fonts --num-pages 200

  python 01_prepare_data.py --benchmark real_printed
        """,
    )
    parser.add_argument(
        "--benchmark",
        choices=list(BENCHMARKS.keys()),
        default="synth_printed",
    )
    parser.add_argument(
        "--fonts-dir",
        default=DEFAULT_FONTS_DIR,
        help=(
            "Path to directory containing .ttf/.TTF Hindi font files. "
            f"Default: {DEFAULT_FONTS_DIR}"
        ),
    )
    parser.add_argument(
        "--num-pages", type=int, default=80,
        help="Synthetic pages to generate (default: 80). "
             "More pages = more training data. Recommended: 200+ for good coverage.",
    )
    parser.add_argument(
        "--no-degrade", action="store_true",
        help="Disable image degradation (noise, rotation). "
             "Use only for debugging — degradation improves robustness.",
    )
    args = parser.parse_args()

    bench = BENCHMARKS[args.benchmark]
    data_dir   = DATA_DIR / args.benchmark / "all"
    splits_dir = DATA_DIR / args.benchmark / "splits"

    print(f"\n{'='*60}")
    print(f"  STEP 1: PREPARE DATA — {bench['name']}")
    print(f"  Benchmark: {args.benchmark}")
    if bench["type"] == "synthetic":
        print(f"  Fonts dir: {args.fonts_dir}")
    print(f"{'='*60}\n")

    if bench["type"] == "synthetic":
        corpus = (BILINGUAL_CORPUS if "bilingual" in args.benchmark
                  else HINDI_CORPUS)
        generate_synthetic_hindi(
            output_dir=data_dir,
            fonts_dir=args.fonts_dir,
            num_pages=args.num_pages,
            corpus=corpus,
            degrade=not args.no_degrade,
        )

    elif bench["type"] == "user_provided":
        if not data_dir.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Place your .tif + .gt.txt pairs in: {data_dir}")
            return

    elif bench["type"] == "external":
        if not data_dir.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INFO] Download {bench['name']} dataset from: {bench['source']}")
            print(f"  Paper: {bench.get('paper', 'N/A')}")
            print(f"  Place images + ground truth in: {data_dir}")
            return

    create_three_way_split(data_dir, splits_dir)
    print(f"\n[DONE] Data ready.")
    print(f"  Run: python 02_train_model_a.py --benchmark {args.benchmark}")
    print(f"  Then: python 03_train_model_b.py --benchmark {args.benchmark}")


if __name__ == "__main__":
    main()
