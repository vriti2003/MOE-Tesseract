#!/usr/bin/env python3
"""Train the standard Tesseract 5 baseline."""

from ocr.config import MODEL_A_DESC, MODEL_A_NAME, MODEL_A_VGSL
from ocr.training_cli import run_training


def main():
    run_training(MODEL_A_NAME, MODEL_A_VGSL, MODEL_A_DESC)


if __name__ == "__main__":
    main()
