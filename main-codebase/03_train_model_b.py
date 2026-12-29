#!/usr/bin/env python3
"""Train MoE-Tesseract 5 with the patched Tesseract binaries."""

from ocr.config import MODEL_B_DESC, MODEL_B_NAME, MODEL_B_VGSL
from ocr.training_cli import run_training


def main():
    run_training(MODEL_B_NAME, MODEL_B_VGSL, MODEL_B_DESC)


if __name__ == "__main__":
    main()
