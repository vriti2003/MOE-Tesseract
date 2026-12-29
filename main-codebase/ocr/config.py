"""
Hindi OCR Benchmark — Shared Configuration
=============================================
Everything shared between Model A (Tesseract 5) and Model B (MoE Tesseract 5).
Both models use IDENTICAL data, hyperparameters, and evaluation protocol.

Only the VGSL network specification differs.
"""

from dataclasses import dataclass
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════════════════
# PATHS — adjust these to your local setup
# ═══════════════════════════════════════════════════════════════════════════════

CODE_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = CODE_DIR.parent
DATA_DIR = PROJECT_DIR / "datasets"
ABLATIONS_DIR = PROJECT_DIR / "ablations"
EXPERIMENTS_DIR = CODE_DIR / "outputs" / "experiments"
REPORTS_DIR = CODE_DIR / "outputs" / "reports"

TESSDATA_BEST = CODE_DIR / "tesseract" / "tessdata_best"
LANGDATA_DIR = CODE_DIR / "tesseract" / "langdata_lstm"


# ═══════════════════════════════════════════════════════════════════════════════
# HINDI OCR BENCHMARKS
# ═══════════════════════════════════════════════════════════════════════════════

ANCIDEV_BENCHMARK = "AnciDev"
SYNTH_820_BENCHMARK = "synth_printed-820-fonts"
EXTENDED_ANCIDEV_BENCHMARK = "Extended-AnciDev"

# Pretraining starts from this tessdata_best model. Its layers up to Lfx512 are
# kept (lstmtraining --append_index) and the rest is replaced.
BASE_MODEL = "hin"
APPEND_INDEX = 6

# Validation used to pick a checkpoint after training.
SELECT_CANDIDATES = 10        # best checkpoints by training BCER to score
SELECT_MAX_LINES = 2000       # validation lines per checkpoint

BENCHMARKS = {

    EXTENDED_ANCIDEV_BENCHMARK: {
        "name": "Extended-AnciDev",
        "description": "Extended set of annotated historical Devanagari line images.",
        "type": "user_provided",
        "source": "See make_splits.py and convert_dataset.py.",
    },

    # ── 1. Synthetic printed Hindi (text2image) ──────────────────────────────
    # Generated from langdata_lstm/hin/hin.training_text using Devanagari fonts.
    # Controlled environment: known ground truth, multiple fonts, degradation.
    # Best for measuring raw architecture difference without data noise.
    "synth_printed": {
        "name": "Synthetic Printed Hindi",
        "description": (
            "Synthetic line images generated via text2image with Devanagari fonts. "
            "Controlled ground truth. Tests printed text recognition across fonts."
        ),
        "type": "synthetic",
        "source": "text2image + langdata_lstm/hin/hin.training_text",
    },

    # ── 2. IIIT-HW-Dev (Devanagari Handwriting) ─────────────────────────────
    # Source: Dutta et al., DAS 2018 — "Offline Handwriting Recognition on
    #         Devanagari Using a New Benchmark Dataset"
    # 95K+ word images, CNN-RNN baseline.
    # NOTE: Tesseract is designed for PRINTED text. Handwriting accuracy will
    # be low for both models, but the relative difference is informative.
    "iiit_hw_dev": {
        "name": "IIIT-HW-Dev (Devanagari Handwriting)",
        "description": (
            "Handwritten Devanagari word dataset from IIIT Hyderabad. "
            "95K+ word images. Measures robustness to handwriting variation."
        ),
        "type": "external",
        "source": "https://ilocr.iiit.ac.in/dataset/18/",
        "paper": "Dutta et al., DAS 2018",
    },

    # ── 3. IIIT-Indic-HW-Words (Multi-script Indic) ─────────────────────────
    # Source: Gongidi & Jawahar, ICDAR 2021
    # Hindi subset of multi-script dataset.
    "iiit_indic_hw": {
        "name": "IIIT-Indic-HW-Words (Hindi subset)",
        "description": (
            "Hindi subset from the multi-script Indic handwriting dataset. "
            "ICDAR 2021 benchmark."
        ),
        "type": "external",
        "source": "https://ilocr.iiit.ac.in/dataset/18/",
        "paper": "Gongidi & Jawahar, ICDAR 2021",
    },

    # ── 4. Real-world scanned Hindi documents ────────────────────────────────
    # User-provided printed Hindi documents (government forms, books, etc.)
    "real_printed": {
        "name": "Real Scanned Hindi Documents",
        "description": (
            "User-provided scanned Hindi documents with manual ground truth. "
            "Tests real-world printed document OCR."
        ),
        "type": "user_provided",
        "source": "Place .tif + .gt.txt pairs in data/real_printed/all/",
    },

    # ── 5. Mixed Hindi-English (bilingual) ───────────────────────────────────
    # Synthetic bilingual text — common in Indian government/business docs.
    "synth_bilingual": {
        "name": "Synthetic Hindi-English Bilingual",
        "description": (
            "Synthetic line images with mixed Hindi and English text. "
            "Tests script-switching within lines."
        ),
        "type": "synthetic",
        "source": "text2image with mixed Devanagari+Latin corpus",
    },

    ANCIDEV_BENCHMARK: {
        "name": "AnciDev",
        "description": "Annotated line images from historical Devanagari manuscripts.",
        "type": "user_provided",
        "source": "Prepare AnciDev split files with convert_dataset.py.",
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURES — THE ONLY DIFFERENCE BETWEEN THE TWO MODELS
# ═══════════════════════════════════════════════════════════════════════════════
# Source: tessdoc Data-Files-in-tessdata_fast.html
# Hindi uses 48px input height (verified from official tessdata_fast specs)

MODEL_A_NAME = "tess5_hindi"
MODEL_A_VGSL = "[1,48,0,1 Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx512 O1c###]"
MODEL_A_DESC = "Standard Tesseract 5 (no MoE)"

MODEL_B_NAME = "moe_hindi"
MODEL_B_VGSL = "[1,48,0,1 Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx512 Xe4,512,128,1 O1c###]"
MODEL_B_DESC = "Tesseract 5 + MoE (4 experts, 128 neurons each, top-1)"


# ═══════════════════════════════════════════════════════════════════════════════
# SHARED HYPERPARAMETERS — IDENTICAL FOR BOTH MODELS
# ═══════════════════════════════════════════════════════════════════════════════
# Source: tesstrain Makefile defaults, lstmtraining documentation

@dataclass(frozen=True)
class Hyperparams:
    learning_rate_scratch: float = 0.002
    learning_rate_finetune: float = 0.00001
    max_iterations: int = 100000
    target_error_rate: float = 0.005    # 0.5% CER
    momentum: float = 0.2
    adam_beta: float = 0.999
    debug_interval: int = 0            # Progress every 100 iters

    # Data split ratios (fixed seed → identical splits)
    train_ratio: float = 0.80          # 80% train
    eval_ratio: float = 0.10           # 10% eval (during training)
    test_ratio: float = 0.10           # 10% test (final evaluation)
    seed: int = 42                     # Reproducibility

    # Indic-specific (MANDATORY for Hindi)
    # Source: tesstrain Makefile LANG_TYPE=Indic
    lang_type: str = "Indic"
    norm_mode: int = 2                 # Split graphemes mode
    pass_through_recoder: bool = True  # Prevents virama compression errors


HP = Hyperparams()


# ═══════════════════════════════════════════════════════════════════════════════
# DATA SPLIT CONTRACT
# ═══════════════════════════════════════════════════════════════════════════════
# The split is done ONCE and saved to disk. Both models read the same split files.
# This guarantees identical train/eval/test sets.
#
# Split files (created by 01_prepare_data.py):
#   data/<benchmark>/splits/
#     train_files.txt    — one .lstmf path per line (for lstmtraining)
#     eval_files.txt     — one .lstmf path per line (for lstmtraining eval)
#     test_manifest.txt  — one "<image_path>\t<gt_text>" per line (for final CER/WER)
#
# Both 02_train_model_a.py and 03_train_model_b.py read the SAME split files.
# 04_evaluate.py reads the SAME test_manifest.txt for both models.
