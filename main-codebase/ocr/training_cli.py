"""Command-line training options shared by Model A and Model B."""

import argparse
from pathlib import Path

from .config import (
    ANCIDEV_BENCHMARK, DATA_DIR, EXPERIMENTS_DIR, EXTENDED_ANCIDEV_BENCHMARK,
    SYNTH_820_BENCHMARK,
)
from .train_engine import selected_checkpoint, train_model


def run_training(model_name: str, vgsl: str, description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument(
        "--benchmark", default="synth_printed",
        choices=["synth_printed", "iiit_hw_dev", "iiit_indic_hw", "real_printed",
                 "synth_bilingual", ANCIDEV_BENCHMARK, SYNTH_820_BENCHMARK,
                 EXTENDED_ANCIDEV_BENCHMARK],
        help="Dataset name under datasets/ (default: synth_printed)",
    )
    dataset.add_argument("--dataset-dir", type=Path,
                         help="Dataset directory containing splits/train_files.txt and splits/eval_files.txt")
    parser.add_argument("--approach", choices=["pretrain", "finetune", "scratch"], default="pretrain",
                        help="pretrain: hin layers up to Lfx512 plus a new head (default)")
    initializer = parser.add_mutually_exclusive_group()
    initializer.add_argument("--start-model", help="Model name in tessdata_best (fine-tuning default: hin)")
    initializer.add_argument(
        "--checkpoint", type=Path,
        help="Pretraining checkpoint file, or run directory (uses the checkpoint chosen on validation data)",
    )
    parser.add_argument("--output-dir", type=Path,
                        help="Experiment directory (default: main-codebase/outputs/experiments/<dataset>/<model>)")
    parser.add_argument("--max-iterations", type=int, help="Override the training iteration limit")
    parser.add_argument("--learning-rate", type=float, help="Override the learning rate for this stage")
    args = parser.parse_args()

    checkpoint = args.checkpoint
    if checkpoint is not None:
        if args.approach != "finetune":
            parser.error("--checkpoint requires --approach finetune")
        checkpoint = checkpoint.resolve()
        if checkpoint.is_dir():
            checkpoint_dir = checkpoint
            checkpoint = selected_checkpoint(checkpoint_dir, model_name)
            if checkpoint is None:
                parser.error(f"No checkpoint for {model_name} in {checkpoint_dir}")
        elif not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")

    dataset_dir = args.dataset_dir.resolve() if args.dataset_dir else DATA_DIR / args.benchmark
    splits = dataset_dir / "splits"
    train_list = splits / "train_files.txt"
    eval_list = splits / "eval_files.txt"
    if not train_list.is_file() or not eval_list.is_file():
        parser.error(f"Missing train_files.txt or eval_files.txt in {splits}. Prepare the data with convert_dataset.py.")

    output_dir = (args.output_dir.resolve() if args.output_dir
                  else EXPERIMENTS_DIR / dataset_dir.name / model_name)
    checksum = splits / "split_checksum.txt"
    if checksum.is_file() and (summary := checksum.read_text().strip()):
        print(f"Split checksum: {summary.splitlines()[-1]}")
    print(f"Dataset: {dataset_dir}")
    print(f"Output: {output_dir}")
    if checkpoint is not None:
        print(f"Selected pretraining checkpoint: {checkpoint}")
    start_model = None
    if args.approach == "finetune" and checkpoint is None:
        start_model = args.start_model or "hin"
        if "Xe" in vgsl:
            parser.error("--approach finetune needs --checkpoint for MoE: "
                         "the tessdata_best models have no MoE layer")

    log = train_model(
        model_name=model_name,
        vgsl=vgsl,
        train_list=train_list,
        eval_list=eval_list,
        experiment_dir=output_dir,
        approach=args.approach,
        start_model=start_model,
        continue_from_checkpoint=checkpoint,
        max_iterations=args.max_iterations,
        learning_rate=args.learning_rate,
    )
    if log["status"] != "completed":
        parser.exit(1, f"Training failed: {log['status']}\n")
    print(f"Model saved: {log['model_path']}")
