#!/usr/bin/env python3
"""
Step 5: Sweep MoE Tesseract 5 architectures + hyperparameters.

For every (arch, hp) combination in sweep_configs.{ARCH_GRID, HP_GRID}:

  1. Pretrain  on --pretrain-bench  (synth_printed-820-fonts) from scratch
  2. Fine-tune on --finetune-bench  (AnciDev) from the pretraining checkpoint
  3. Evaluate on the fine-tune benchmark's test/eval manifest
  4. Append a JSON row to outputs/reports/sweep_results.jsonl

Resumable: each combo's `train_log.json` is checked first; combos already
present in sweep_results.jsonl are skipped.

Parallel mode (--workers N):
  Tesseract's lstmtraining is single-threaded, so to use all CPU cores the
  driver fork-execs one child process per combo. Each child:
    - is pinned to a contiguous CPU range via `taskset -c`
    - writes its own log to its run directory under ablations/
    - appends its result row to the shared sweep_results.jsonl
  JSONL appends are atomic on Linux for writes < PIPE_BUF (4096 B); each
  row is well under that, so concurrent appends are safe.

Examples:
  export MOE_LSTMTRAINING=/usr/local/tesseract-moe/bin/lstmtraining

  # full sweep, default = (physical cores - reserved) workers
  python 05_sweep_model_b.py --workers auto

  # explicit worker count + cores per worker (for OpenMP-ready future builds)
  python 05_sweep_model_b.py --workers 6 --cores-per-worker 2

  # serial fallback (one combo at a time)
  python 05_sweep_model_b.py --workers 1

  # restrict to a single arch (debugging)
  python 05_sweep_model_b.py --only-arch moe_K4_no256

  # smoke: 200 pretrain iters + 100 finetune iters
  python 05_sweep_model_b.py --only-arch moe_K2_no128 --smoke

  # dry run: print what would be trained, don't launch
  python 05_sweep_model_b.py --dry-run
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

from ocr.config import (
    ABLATIONS_DIR, ANCIDEV_BENCHMARK, BASE_MODEL, DATA_DIR, REPORTS_DIR,
    SYNTH_820_BENCHMARK, TESSDATA_BEST,
)
from ocr.dataset_paths import evaluation_manifest, validation_pairs
from ocr.sweep_configs import ARCH_GRID, BASELINE, MoEArch, HPOverride, iter_combinations
from ocr.train_engine import selected_checkpoint, train_model


def _load_evaluator():
    """Lazy import of 04_evaluate (which needs editdistance/pytesseract/PIL).
    Keeps --dry-run usable even without those deps installed."""
    import importlib
    return importlib.import_module("04_evaluate")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _set_moe_env(hp: HPOverride) -> None:
    """Settings the patched layer reads when a new network is built."""
    os.environ["MOE_BALANCE_ALPHA"] = f"{hp.moe_balance_alpha}"
    os.environ["MOE_DROPOUT"] = f"{hp.moe_dropout}"


def _benchmark_dir(benchmark: str) -> Path:
    path = Path(benchmark)
    return path.resolve() if "/" in benchmark else DATA_DIR / path


def _run_dir(arch: MoEArch, hp: HPOverride, smoke: bool) -> Path:
    run_dir = ABLATIONS_DIR / arch.name / hp.tag
    return run_dir / "smoke" if smoke else run_dir


def _load_pairs(data_dir: Path, split: str) -> list:
    """Evaluation lines: the validation split (as in the paper) or the test manifest."""
    splits = data_dir / "splits"
    if split == "val":
        pairs = validation_pairs(splits)
    else:
        manifest = evaluation_manifest(splits)
        pairs = _load_evaluator().load_test_manifest(manifest)
    if not pairs:
        raise ValueError(f"No evaluation samples in {splits}")
    missing = next((image for image, _ in pairs if not Path(image).is_file()), None)
    if missing:
        raise FileNotFoundError(f"Missing evaluation image {missing}")
    return pairs


def _write_report(path: Path, report, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**asdict(report), **extra}, ensure_ascii=False, indent=1),
                    encoding="utf-8")


def run_zero_shot(finetune_bench: str, split: str) -> None:
    """Table 2 zero-shot row: the unmodified tessdata_best model."""
    data = _benchmark_dir(finetune_bench)
    report = _load_evaluator().evaluate_model(
        BASE_MODEL, "Tesseract 5 zero-shot", "", TESSDATA_BEST / f"{BASE_MODEL}.traineddata",
        _load_pairs(data, split))
    path = ABLATIONS_DIR / "tess5_zeroshot" / "eval" / data.name / f"eval_{split}.json"
    _write_report(path, report, bench=data.name, arch="tess5_zeroshot")
    print(f"  [DONE] zero-shot CER={report.mean_cer:.4f} -> {path}")


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _completed_tags(path: Path, finetune_bench: str, split: str) -> set:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ("test_mean_cer" in row and row.get("finetune_bench") == finetune_bench
                and row.get("eval_split") == split):
            out.add(row.get("tag"))
    return out


# ─── Per-combo runner ─────────────────────────────────────────────────────────

def run_one(
    arch: MoEArch,
    hp: HPOverride,
    pretrain_bench: str,
    finetune_bench: str,
    results_path: Path,
    smoke: bool = False,
    dry_run: bool = False,
    skip_eval: bool = False,
    eval_split: str = "val",
) -> dict:
    full_tag = f"{arch.name}__{hp.tag}"
    run_dir = _run_dir(arch, hp, smoke)
    pretrain_data = _benchmark_dir(pretrain_bench)
    finetune_data = _benchmark_dir(finetune_bench)
    pretrain_iters = 200 if smoke else hp.pretrain_iters
    finetune_iters = 100 if smoke else hp.finetune_iters

    print(f"\n{'#'*72}")
    print(f"  SWEEP RUN: {full_tag}")
    print(f"  VGSL:  {arch.vgsl()}")
    print(f"  Output: {run_dir}")
    print(f"  Params (gate+experts+O): ~{arch.approx_params():,}")
    print(f"  Pretrain  on '{pretrain_bench}' for {pretrain_iters} iters  "
          f"(LR={hp.pretrain_lr})")
    print(f"  Fine-tune on '{finetune_bench}' for {finetune_iters} iters "
          f"(LR={hp.finetune_lr})")
    print(f"{'#'*72}")

    if dry_run:
        return {"tag": full_tag, "dry_run": True}

    pairs = None if skip_eval else _load_pairs(finetune_data, eval_split)

    _set_moe_env(hp)

    # ── 1. Pretrain ─────────────────────────────────────────────────────
    pre_dir = run_dir / "pretrain" / pretrain_data.name
    reusable = _finished_log(pre_dir, pretrain_iters)
    pre_log = reusable or train_model(
        model_name=full_tag,
        vgsl=arch.vgsl(),
        train_list=pretrain_data / "splits" / "train_files.txt",
        eval_list=pretrain_data / "splits" / "eval_files.txt",
        experiment_dir=pre_dir,
        approach="pretrain",
        max_iterations=pretrain_iters,
        learning_rate=hp.pretrain_lr,
    )
    if reusable:
        print(f"  [REUSE] finished pretraining in {pre_dir}")
    if pre_log.get("status") != "completed":
        return {"tag": full_tag, "stage": "pretrain", "status": pre_log.get("status"),
                "log": pre_log}

    # ── 2. Fine-tune from stage-1 checkpoint ─────────────────────────────
    cp = selected_checkpoint(pre_dir, full_tag)
    if cp is None:
        return {"tag": full_tag, "stage": "pretrain",
                "status": "no_checkpoint_after_pretrain"}

    ft_dir = run_dir / "finetune" / finetune_data.name
    ft_log = train_model(
        model_name=full_tag,
        vgsl=arch.vgsl(),
        train_list=finetune_data / "splits" / "train_files.txt",
        eval_list=finetune_data / "splits" / "eval_files.txt",
        experiment_dir=ft_dir,
        approach="finetune",
        start_model=None,
        continue_from_checkpoint=cp,
        max_iterations=finetune_iters,
        learning_rate=hp.finetune_lr,
    )
    if ft_log.get("status") != "completed":
        return {"tag": full_tag, "stage": "finetune", "status": ft_log.get("status"),
                "log": ft_log}

    final = Path(ft_log["model_path"])

    row = {
        "tag": full_tag,
        "K": arch.K, "dff": arch.dff, "top_k": arch.top_k,
        "eval_split": eval_split,
        "vgsl": arch.vgsl(),
        "approx_params": arch.approx_params(),
        "hp": asdict(hp),
        "pretrain_bench": pretrain_bench,
        "finetune_bench": finetune_bench,
        "pretrain_iters_run": pretrain_iters,
        "finetune_iters_run": finetune_iters,
        "pretrain_best_cer": pre_log.get("validation_bcer"),
        "finetune_best_cer": ft_log.get("validation_bcer"),
        "pretrain_seconds": pre_log.get("training_seconds"),
        "finetune_seconds": ft_log.get("training_seconds"),
        "model_path":     str(final),
        "checkpoint":     str(cp),
        "smoke":          smoke,
    }

    if skip_eval:
        # Plumbing-only validation. Test metrics are required by
        # _completed_tags() to consider a run "done", so do NOT append to
        # the resumable results file when eval was skipped.
        print(f"  [DONE/no-eval] {full_tag}: model={final}")
        return row

    # ── 3. Evaluate on the fine-tune benchmark's test/eval set ───────────
    ev = _load_evaluator()
    rep = ev.evaluate_model(full_tag, "MoE sweep", arch.vgsl(), final, pairs)

    row.update({
        "test_mean_cer":  rep.mean_cer,
        "test_mean_wer":  rep.mean_wer,
        "test_p95_cer":   rep.p95_cer,
        "model_size_mb":  rep.model_size_mb,
        "mean_time_ms":   rep.mean_time_ms,
    })
    _write_report(ft_dir / f"eval_{eval_split}.json", rep, bench=finetune_data.name,
                  arch=arch.name, finetune_seconds=ft_log.get("training_seconds"))
    _append_jsonl(results_path, row)
    print(f"  [DONE] {full_tag}: test CER={rep.mean_cer:.4f}, WER={rep.mean_wer:.4f}")
    return row


# ─── Parallel orchestration ──────────────────────────────────────────────────

def _finished_log(directory: Path, iterations: int):
    """The log of a completed run with the same iteration budget, if any."""
    path = directory / "train_log.json"
    if not path.is_file():
        return None
    log = json.loads(path.read_text())
    done = log.get("status") == "completed" and log.get("max_iterations") == iterations
    return log if done else None


def _physical_cores() -> int:
    """Number of physical cores (Linux only). Falls back to logical CPUs."""
    try:
        out = subprocess.check_output(
            ["lscpu", "-p=Core,Socket"], text=True)
        cores = set()
        for line in out.splitlines():
            if not line or line.startswith("#"):
                continue
            cores.add(line.strip())
        return max(1, len(cores))
    except Exception:
        return os.cpu_count() or 1


def _resolve_workers(workers_arg: str, reserve_cores: int) -> int:
    """`--workers auto` → max(1, physical_cores - reserve_cores)."""
    if workers_arg == "auto":
        return max(1, _physical_cores() - max(0, reserve_cores))
    n = int(workers_arg)
    if n < 1:
        raise ValueError("--workers must be >= 1")
    return n


def _cpu_ranges(num_workers: int, cores_per_worker: int,
                reserve_cores: int) -> List[str]:
    """Return one taskset -c range string per worker.
    Pins workers to the *highest-numbered* logical CPUs first; the lowest
    `reserve_cores` are left free for the OS + any pre-existing jobs."""
    total = os.cpu_count() or 1
    free_start = max(0, reserve_cores)
    free_end = total                              # exclusive
    available = free_end - free_start
    if num_workers * cores_per_worker > available:
        # Allow oversubscription with a warning — you'll just get slower
        # combos, not a failure.
        print(f"[WARN] {num_workers}*{cores_per_worker} > {available} "
              f"available CPUs (oversubscribed)", file=sys.stderr)
    ranges = []
    cursor = free_start
    for _ in range(num_workers):
        end = min(free_end - 1, cursor + cores_per_worker - 1)
        if end < cursor:
            end = cursor
        ranges.append(f"{cursor}-{end}" if end > cursor else f"{cursor}")
        cursor = end + 1
        if cursor >= free_end:
            cursor = free_start  # wrap (oversubscribed case)
    return ranges


def _spawn_child(
    arch: MoEArch, hp: HPOverride,
    args, results_path: Path,
    cpu_range: str,
) -> Tuple[subprocess.Popen, Path, str]:
    """Launch a single combo as a self-invocation of this script.
    Returns (Popen, log_path, full_tag)."""
    full_tag = f"{arch.name}__{hp.tag}"
    log_dir = _run_dir(arch, hp, args.smoke)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "sweep_child.log"

    child_cmd = [
        "taskset", "-c", cpu_range,
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--workers", "1",
        "--only-arch", arch.name,
        "--pretrain-bench", args.pretrain_bench,
        "--finetune-bench", args.finetune_bench,
        "--eval-split", args.eval_split,
        "--results-file", str(results_path),
    ]
    if args.smoke:     child_cmd.append("--smoke")
    if args.skip_eval: child_cmd.append("--skip-eval")
    if args.no_resume: child_cmd.append("--no-resume")

    env = os.environ.copy()
    # Belt-and-braces: even if a future build links libgomp, force one
    # math thread per child so workers don't oversubscribe each other.
    env.setdefault("OMP_NUM_THREADS",       str(args.cores_per_worker))
    env.setdefault("OPENBLAS_NUM_THREADS",  str(args.cores_per_worker))
    env.setdefault("MKL_NUM_THREADS",       str(args.cores_per_worker))

    log_fp = open(log_path, "w", buffering=1)
    log_fp.write(f"# cmd: {' '.join(child_cmd)}\n")
    log_fp.write(f"# cpu_range: {cpu_range}\n")
    log_fp.flush()
    p = subprocess.Popen(child_cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
    return p, log_path, full_tag


def _run_parallel(combos, args, out: Path, num_workers: int,
                  cpu_ranges: List[str]) -> None:
    """Pool of `num_workers` Popens, refilled as combos finish."""
    pending = list(combos)
    active: List[Tuple[subprocess.Popen, Path, str, int, float]] = []
    next_idx = 0
    free_slots = list(range(num_workers))

    print(f"[PARALLEL] {len(pending)} combos × {num_workers} workers; "
          f"CPU ranges: {cpu_ranges}")

    while pending or active:
        # Fill empty slots
        while pending and free_slots:
            arch, hp = pending.pop(0)
            slot = free_slots.pop(0)
            p, log, tag = _spawn_child(arch, hp, args, out, cpu_ranges[slot])
            active.append((p, log, tag, slot, time.time()))
            print(f"  [LAUNCH] slot={slot} cpus={cpu_ranges[slot]} "
                  f"tag={tag}  log={log}")
            next_idx += 1

        # Wait for any one to finish
        time.sleep(2.0)
        still_running = []
        for p, log, tag, slot, t0 in active:
            rc = p.poll()
            if rc is None:
                still_running.append((p, log, tag, slot, t0))
                continue
            elapsed = time.time() - t0
            status = "OK" if rc == 0 else f"rc={rc}"
            print(f"  [DONE]   slot={slot} tag={tag}  {status}  "
                  f"{elapsed/60:.1f} min  log={log}")
            free_slots.append(slot)
        active = still_running


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-bench", default=SYNTH_820_BENCHMARK,
                    help=f"Pretraining dataset name or directory path (default: {SYNTH_820_BENCHMARK})")
    ap.add_argument("--finetune-bench", default=ANCIDEV_BENCHMARK,
                    help=f"Fine-tuning dataset name or directory path (default: {ANCIDEV_BENCHMARK})")
    ap.add_argument("--only-arch",
                    help="One of: moe_K4_dff128 (any grid name), tess5_baseline, tess5_zeroshot")
    ap.add_argument("--eval-split", choices=["val", "test"], default="val",
                    help="Lines scored after fine-tuning (the paper reports val)")
    ap.add_argument("--smoke", action="store_true",
                    help="Tiny iteration budgets — to validate plumbing")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would run; do not launch")
    ap.add_argument("--results-file",
                    default=None,
                    help="Override default reports/sweep_results.jsonl")
    ap.add_argument("--no-resume", action="store_true",
                    help="Do not skip combos already present in results file")
    ap.add_argument("--skip-eval", action="store_true",
                    help="Skip the final evaluate_model step (plumbing only)")
    ap.add_argument("--workers", default="1",
                    help="N parallel children, or 'auto' for "
                         "(physical_cores - reserve_cores). Default: 1.")
    ap.add_argument("--cores-per-worker", type=int, default=1,
                    help="CPU cores pinned to each worker (default 1; "
                         "lstmtraining is single-threaded).")
    ap.add_argument("--reserve-cores", type=int, default=2,
                    help="Cores left free for the OS / other jobs "
                         "(only used with --workers auto). Default 2.")
    args = ap.parse_args()

    if not args.dry_run and not os.environ.get("MOE_LSTMTRAINING"):
        print("[WARN] MOE_LSTMTRAINING is unset — train_engine will raise. "
              "Set it before running:\n"
              "       export MOE_LSTMTRAINING=/usr/local/tesseract-moe/bin/lstmtraining",
              file=sys.stderr)

    results_name = "sweep_smoke_results.jsonl" if args.smoke else "sweep_results.jsonl"
    out = Path(args.results_file) if args.results_file else REPORTS_DIR / results_name
    if args.only_arch == "tess5_zeroshot":
        if not args.dry_run:
            run_zero_shot(args.finetune_bench, args.eval_split)
        return
    done = set() if args.no_resume else _completed_tags(out, args.finetune_bench, args.eval_split)
    if done:
        print(f"[RESUME] {len(done)} combos already complete in {out}")

    # Build the list of pending (arch, hp) combos
    combos = []
    grid = ARCH_GRID + [BASELINE] if args.only_arch else ARCH_GRID
    for arch, hp in iter_combinations(grid):
        if args.only_arch and arch.name != args.only_arch:
            continue
        full_tag = f"{arch.name}__{hp.tag}"
        if full_tag in done:
            print(f"  [SKIP] {full_tag} (already in results)")
            continue
        combos.append((arch, hp))

    print(f"[SWEEP] writing results to {out}")
    print(f"[SWEEP] {len(combos)} combo(s) pending of "
          f"{sum(1 for _ in iter_combinations())} total")

    # Resolve worker count
    workers = _resolve_workers(args.workers, args.reserve_cores)

    # ── Parallel mode: spawn one child process per combo, up to `workers`
    # at a time. Each child re-invokes this script with --workers 1.
    if workers > 1 and not args.dry_run:
        if shutil.which("taskset") is None:
            print("[WARN] taskset not found — workers will not be CPU-pinned",
                  file=sys.stderr)
        cpu_ranges = _cpu_ranges(workers, args.cores_per_worker,
                                 args.reserve_cores)
        _run_parallel(combos, args, out, workers, cpu_ranges)
        return

    # ── Serial / single-worker mode (original behaviour, also used
    # transparently inside each child).
    failed = []
    for arch, hp in combos:
        full_tag = f"{arch.name}__{hp.tag}"
        try:
            row = run_one(arch, hp,
                    args.pretrain_bench, args.finetune_bench,
                    out, smoke=args.smoke, dry_run=args.dry_run,
                    skip_eval=args.skip_eval, eval_split=args.eval_split)
        except Exception as e:
            traceback.print_exc()
            _append_jsonl(out, {
                "tag": full_tag, "error": repr(e),
            })
            failed.append(full_tag)
        else:
            if row.get("status"):  # set only when a training stage failed
                failed.append(full_tag)
    if failed:
        sys.exit(f"[FAILED] {', '.join(failed)}")


if __name__ == "__main__":
    main()
