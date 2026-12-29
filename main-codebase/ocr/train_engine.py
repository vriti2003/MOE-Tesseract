"""
Shared Training Engine (fixed)
================================
Bug fixes applied:
  1. WordStr box EOL line removed (was causing \\t0 in transcriptions)
  2. Unicharset built from filtered hin.training_text (avoids multi-script errors)
  3. output_dir mkdir before combine_lang_model
  4. Inherited.unicharset created if missing
"""

import os
import subprocess
import shutil
import time
import json
import re
import unicodedata
from pathlib import Path
from typing import Optional, Dict, List

from .config import (
    APPEND_INDEX, BASE_MODEL, HP, LANGDATA_DIR, SELECT_CANDIDATES,
    SELECT_MAX_LINES, TESSDATA_BEST,
)
from .dataset_paths import resolve_split_path, tesseract_list


def check_tools() -> None:
    required = ["tesseract", "lstmtraining", "lstmeval",
                "combine_tessdata", "combine_lang_model",
                "unicharset_extractor"]
    missing = [t for t in required if shutil.which(t) is None]
    if missing:
        raise RuntimeError(
            f"Missing: {', '.join(missing)}\n"
            "Build Tesseract from source with 'make training'."
        )


def _run(cmd, desc="", allow_warnings=False):
    print(f"  $ {' '.join(str(c) for c in cmd[:6])}"
          f"{'...' if len(cmd) > 6 else ''}")
    result = subprocess.run(
        [str(c) for c in cmd], capture_output=True, text=True)
    if result.returncode != 0 and not allow_warnings:
        print(f"  [ERROR] stderr: {result.stderr[:400]}")
        print(f"  [ERROR] stdout: {result.stdout[:200]}")
        raise subprocess.CalledProcessError(
            result.returncode, cmd, result.stdout, result.stderr)
    return result


def _find_traineddata(output_dir: Path, model_name: str) -> Optional[Path]:
    """combine_lang_model writes to output_dir/<lang>/<lang>.traineddata."""
    for p in [
        output_dir / model_name / f"{model_name}.traineddata",
        output_dir / f"{model_name}.traineddata",
    ]:
        if p.exists():
            return p
    return None


def _resolve_vgsl(vgsl: str, experiment_dir: Path, model_name: str) -> str:
    """
    Replace ### in VGSL with actual unicharset size.
    ### is a tesstrain Makefile placeholder — lstmtraining does NOT expand it.
    """
    if "###" not in vgsl:
        return vgsl

    subdir = experiment_dir / model_name
    # Method 1: charset_size file written by combine_lang_model
    for d in [subdir, experiment_dir]:
        cs_files = list(d.glob("*.charset_size=*.txt"))
        if cs_files:
            size = int(cs_files[0].name.split("charset_size=")[1].replace(".txt", ""))
            print(f"  [VGSL] ### → {size}")
            return vgsl.replace("###", str(size))

    # Method 2: first line of unicharset file
    for p in [subdir / f"{model_name}.unicharset", experiment_dir / "unicharset"]:
        if p.exists():
            size = int(p.read_text().strip().split("\n")[0])
            print(f"  [VGSL] ### → {size} (unicharset)")
            return vgsl.replace("###", str(size))

    raise FileNotFoundError(
        f"Cannot resolve ### in VGSL. charset_size file not found in {subdir}")


def _build_unicharset(experiment_dir: Path, langdata_dir: Path) -> Path:
    """
    Build unicharset for Hindi from hin.training_text, filtered to
    Devanagari + ASCII only. This avoids the "Failed to load script unicharset"
    error caused by rare Unicode chars (e.g. Vedic Extension U+1CDA).

    Returns path to the generated unicharset file.
    """
    hin_training = langdata_dir / "hin" / "hin.training_text"
    if not hin_training.exists():
        raise FileNotFoundError(
            f"Required: {hin_training}\n"
            f"Clone langdata_lstm: git clone "
            f"https://github.com/tesseract-ocr/langdata_lstm.git {langdata_dir}"
        )

    # Filter to chars that have unicharset support in langdata_lstm
    def is_trainable(c: str) -> bool:
        if c in ' \t\n':
            return True
        cp = ord(c)
        if 0x20 <= cp <= 0x7E:       return True  # ASCII
        if 0x0900 <= cp <= 0x097F:   return True  # Devanagari
        if cp == 0x20B9:             return True  # ₹
        if 0x2018 <= cp <= 0x201F:   return True  # Quotes
        return False

    filtered_lines = []
    for line in hin_training.read_text(encoding="utf-8").splitlines():
        if all(is_trainable(c) for c in line):
            filtered_lines.append(line)

    filtered_gt = experiment_dir / "hin_filtered_gt.txt"
    filtered_gt.write_text("\n".join(filtered_lines), encoding="utf-8")

    unicharset_path = experiment_dir / "unicharset"
    _run([
        "unicharset_extractor",
        "--output_unicharset", str(unicharset_path),
        "--norm_mode", "2",
        str(filtered_gt),
    ], "Building unicharset")

    size = int(unicharset_path.read_text().split("\n")[0])
    print(f"  Unicharset: {size} chars")
    return unicharset_path


def _ensure_inherited_unicharset(langdata_dir: Path) -> None:
    """
    Create Inherited.unicharset in langdata_dir if it doesn't exist.
    Required by combine_lang_model when Devanagari text contains ZWJ/ZWNJ.
    """
    inherited = langdata_dir / "Inherited.unicharset"
    if inherited.exists():
        return
    inherited.write_text(
        "3\nNULL 0 NULL 0\n"
        "\u200c 0 0,0,0,0,0,0,0,0,0,0 Inherited 1 0 1 \u200c\t# ZWNJ\n"
        "\u200d 0 0,0,0,0,0,0,0,0,0,0 Inherited 2 0 2 \u200d\t# ZWJ\n",
        encoding="utf-8",
    )
    print(f"  Created Inherited.unicharset in {langdata_dir}")



def _get_lstmtraining_bin(vgsl: str) -> str:
    """
    Return the correct lstmtraining binary for this VGSL spec.

    MoE specs (containing 'Xe') require a patched Tesseract build.
    Set MOE_LSTMTRAINING=/path/to/patched/lstmtraining to use it.
    Standard specs use the system lstmtraining.
    """
    if "Xe" in vgsl:
        patched = os.environ.get("MOE_LSTMTRAINING", "")
        if patched and Path(patched).exists():
            print(f"  [MoE] Using patched lstmtraining: {patched}")
            return patched
        else:
            raise RuntimeError(
                "MoE VGSL spec requires a patched Tesseract build.\n"
                "\n"
                "The 'Xe' VGSL code is NOT in standard Tesseract.\n"
                "You must build Tesseract with the MoE patch applied.\n"
                "\n"
                "OPTION A — Build patched Tesseract (recommended):\n"
                "  bash build_moe_tesseract.sh\n"
                "  export MOE_LSTMTRAINING=/usr/local/tesseract-moe/bin/lstmtraining\n"
                "  python 03_train_model_b.py --benchmark synth_printed\n"
                "\n"
                "OPTION B — Use fallback architecture (no MoE, for comparison):\n"
                "  Edit config.py: change MODEL_B_VGSL to a standard spec\n"
                "  e.g. MODEL_B_VGSL = \"[1,48,0,1 Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx512 O1c###]\"\n"
                "  (This trains a second baseline for ablation, not a true MoE comparison)\n"
                "\n"
                "Set MOE_LSTMTRAINING to suppress this error once patched build is ready."
            )
    return shutil.which("lstmtraining") or "lstmtraining"

def best_checkpoint(directory: Path, model_name: str) -> Optional[Path]:
    """Select the checkpoint with the lowest Tesseract training BCER."""
    candidates = sorted(p for p in directory.glob(f"{model_name}*checkpoint") if p.is_file())
    pattern = re.compile(rf"{re.escape(model_name)}_(\d+(?:\.\d+)?)_(\d+)_(\d+)\.checkpoint")
    scored = []
    for path in candidates:
        if match := pattern.fullmatch(path.name):
            score, learning_iteration, iteration = match.groups()
            scored.append((float(score), -int(iteration), -int(learning_iteration), path))
    if scored:
        return min(scored)[-1]

    named_best = next((p for p in candidates if "best" in p.name[len(model_name):].lower()), None)
    if named_best:
        return named_best
    rolling = directory / f"{model_name}_checkpoint"
    return rolling if rolling.is_file() else None


def _sibling_tool(lstmtraining_bin: str, name: str) -> str:
    """Use the tool installed beside lstmtraining, so MoE layers can be read."""
    candidate = Path(lstmtraining_bin).with_name(name)
    return str(candidate) if candidate.is_file() else name


def _scored(directory: Path, model_name: str) -> List[Path]:
    """Numbered checkpoints, lowest training BCER first, plus the rolling one."""
    pattern = re.compile(rf"{re.escape(model_name)}_(\d+(?:\.\d+)?)_(\d+)_(\d+)\.checkpoint")
    scored = []
    for path in directory.glob(f"{model_name}*checkpoint"):
        if match := pattern.fullmatch(path.name):
            score, _, iteration = match.groups()
            scored.append((float(score), -int(iteration), path))
    paths = [item[-1] for item in sorted(scored)[:SELECT_CANDIDATES]]
    rolling = directory / f"{model_name}_checkpoint"
    if rolling.is_file():
        paths.append(rolling)
    return paths


def select_by_validation(directory: Path, model_name: str, starter: Path,
                         eval_list: Path, lstmeval: str):
    """Return (checkpoint, validation BCER %) with the lowest validation error."""
    candidates = _scored(directory, model_name)
    if not candidates:
        return None, None
    lines = [l.strip() for l in eval_list.read_text(encoding="utf-8").splitlines() if l.strip()]
    step = max(1, len(lines) // SELECT_MAX_LINES)
    sample = directory / "selection_eval_files.txt"
    sample.write_text("".join(f"{resolve_split_path(l, eval_list)}\n"
                              for l in lines[::step][:SELECT_MAX_LINES]), encoding="utf-8")
    results = []
    for checkpoint in candidates:
        run = _run([lstmeval, "--model", str(checkpoint), "--traineddata", str(starter),
                    "--eval_listfile", str(sample)])
        match = re.search(r"(?:BCER eval|Eval Char error rate)=([\d.]+)",
                          run.stdout + run.stderr)
        if not match:
            raise RuntimeError(f"No BCER in lstmeval output for {checkpoint}")
        results.append((float(match.group(1)), checkpoint))
        print(f"  validation BCER {results[-1][0]:.3f}%  {checkpoint.name}")
    bcer, checkpoint = min(results, key=lambda item: item[0])
    return checkpoint, bcer


def selected_checkpoint(directory: Path, model_name: str) -> Optional[Path]:
    """The checkpoint chosen on validation data by an earlier train_model run."""
    log_path = directory / "train_log.json"
    if log_path.is_file():
        recorded = json.loads(log_path.read_text()).get("checkpoint_path")
        if recorded:
            local = directory / Path(recorded).name
            if local.is_file():
                return local
    return best_checkpoint(directory, model_name)


def train_model(
    model_name: str,
    vgsl: str,
    train_list: Path,
    eval_list: Path,
    experiment_dir: Path,
    approach: str = "scratch",
    start_model: Optional[str] = None,
    continue_from_checkpoint: Optional[Path] = None,
    max_iterations: Optional[int] = None,
    learning_rate: Optional[float] = None,
) -> Dict:
    """
    approach:
      pretrain  keep BASE_MODEL's layers up to Lfx512 and add the head in vgsl
      finetune  continue from continue_from_checkpoint, or from start_model
      scratch   random initialisation of the whole network
    """
    check_tools()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    langdata_dir = Path(LANGDATA_DIR)

    # ── Step A: Build starter traineddata ──────────────────────────────────
    print(f"\n[{model_name}] Building starter traineddata...")

    # FIX 2+4: Build unicharset from filtered hin.training_text.
    # Using hin.unicharset directly misses chars like ॐ (U+0950).
    # Extracting from user data hits multi-script chars (᳚, ꣳ) that have
    # no script unicharset in langdata_lstm, causing combine_lang_model to fail.
    # Filtering hin.training_text to Devanagari+ASCII gives a clean unicharset
    # that covers standard Hindi and avoids all script-lookup failures.
    unicharset_path = _build_unicharset(experiment_dir, langdata_dir)

    # FIX 4: Create Inherited.unicharset if missing (needed for ZWJ/ZWNJ chars)
    _ensure_inherited_unicharset(langdata_dir)

    # FIX 3: output_dir must exist before calling combine_lang_model
    clm_output_dir = experiment_dir
    clm_output_dir.mkdir(parents=True, exist_ok=True)

    cmd_clm = [
        "combine_lang_model",
        "--input_unicharset", str(unicharset_path),
        "--script_dir",       str(langdata_dir),
        "--output_dir",       str(clm_output_dir),
        "--lang",             model_name,
        "--pass_through_recoder",
    ]

    # Add optional wordlist/punc/number files if they exist
    for flag, fname in [
        ("--words",   "hin/hin.wordlist"),
        ("--puncs",   "hin/hin.punc"),
        ("--numbers", "hin/hin.numbers"),
    ]:
        p = langdata_dir / fname
        if p.exists():
            cmd_clm.extend([flag, str(p)])

    # allow_warnings=True: combine_lang_model prints "Warning: properties
    # incomplete" for Indic combining marks — harmless, file IS written.
    _run(cmd_clm, "combine_lang_model", allow_warnings=True)

    starter = _find_traineddata(clm_output_dir, model_name)
    if not starter:
        raise FileNotFoundError(
            f"combine_lang_model did not produce traineddata.\n"
            f"Expected in: {clm_output_dir / model_name}\n"
            f"Contents: {list(clm_output_dir.iterdir()) if clm_output_dir.exists() else 'dir missing'}"
        )
    print(f"  Starter: {starter} ({starter.stat().st_size // 1024} KB)")

    # ── Step B: Fine-tuning base model ────────────────────────────────────
    continue_from   = None
    old_traineddata = None
    head_spec       = None

    if continue_from_checkpoint is not None:
        cp = Path(continue_from_checkpoint)
        if not cp.exists():
            raise FileNotFoundError(
                f"continue_from_checkpoint not found: {cp}")
        continue_from = cp
        # No --old_traineddata: both stages share an identical starter
        # built from the same langdata_lstm/hin filter, so the unicharset
        # and recoder match.
        print(f"  Continuing from checkpoint: {cp}")
    elif approach == "pretrain":
        base_path = Path(TESSDATA_BEST) / f"{BASE_MODEL}.traineddata"
        if not base_path.exists():
            raise FileNotFoundError(f"Base model not found: {base_path}")
        continue_from = experiment_dir / f"{BASE_MODEL}.lstm"
        _run(["combine_tessdata", "-e", str(base_path), str(continue_from)])
    elif approach == "finetune" and start_model:
        base_path = Path(TESSDATA_BEST) / f"{start_model}.traineddata"
        if not base_path.exists():
            raise FileNotFoundError(
                f"Base model not found: {base_path}\n"
                f"Clone tessdata_best: git clone "
                f"https://github.com/tesseract-ocr/tessdata_best.git {TESSDATA_BEST}"
            )
        lstm_path = experiment_dir / f"{start_model}.lstm"
        _run(["combine_tessdata", "-e", str(base_path), str(lstm_path)])
        continue_from   = lstm_path
        old_traineddata = base_path

    # ── Step C: Run lstmtraining ──────────────────────────────────────────
    lr = learning_rate
    if lr is None:
        lr = HP.learning_rate_finetune if approach == "finetune" else HP.learning_rate_scratch

    # FIX: resolve ### → actual unicharset size BEFORE passing to lstmtraining
    if "###" in vgsl:
        vgsl = _resolve_vgsl(vgsl, clm_output_dir, model_name)

    if approach == "pretrain":
        head_spec = "[" + vgsl.split("Lfx512 ", 1)[1]

    model_output = experiment_dir / model_name
    lstmtraining_bin = _get_lstmtraining_bin(vgsl)
    iters = int(max_iterations) if max_iterations is not None else HP.max_iterations
    cmd_train = [
        lstmtraining_bin,
        "--traineddata",       str(starter),
        "--model_output",      str(model_output),
        "--max_iterations",    str(iters),
        "--target_error_rate", str(HP.target_error_rate),
        "--learning_rate",     str(lr),
        "--momentum",          str(HP.momentum),
        "--adam_beta",         str(HP.adam_beta),
        "--debug_interval",    str(HP.debug_interval),
    ]

    if head_spec:
        cmd_train.extend(["--continue_from", str(continue_from),
                          "--append_index", str(APPEND_INDEX),
                          "--net_spec", head_spec])
    elif continue_from:
        cmd_train.extend(["--continue_from", str(continue_from)])
        if approach == "finetune":
            cmd_train.append("--reset_learning_rate")
        if old_traineddata:
            cmd_train.extend(["--old_traineddata", str(old_traineddata)])
    else:
        cmd_train.extend(["--net_spec", vgsl])

    print(f"\n{'='*60}")
    print(f"  TRAINING: {model_name}")
    print(f"  VGSL:     {vgsl}")
    print(f"  Approach: {approach}  |  LR: {lr}")
    print(f"  Iterations: {iters}")
    print(f"{'='*60}\n")

    start_time = time.time()
    log = {
        "model": model_name, "vgsl": vgsl,
        "approach": approach, "lr": lr,
        "cer_history": [], "wer_history": [],
    }

    with tesseract_list(train_list) as train_input, tesseract_list(eval_list) as eval_input, \
            (experiment_dir / "lstmtraining.log").open("a", encoding="utf-8") as log_file:
        cmd_train.extend(["--train_listfile", str(train_input),
                          "--eval_listfile", str(eval_input)])
        with subprocess.Popen(
            [str(c) for c in cmd_train],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        ) as process:
            for line in process.stdout:
                print(line, end="")
                log_file.write(line)
                if "Eval Char error rate=" in line:
                    try:
                        cer = float(line.split("Char error rate=")[1].split(",")[0])
                        log["cer_history"].append(cer)
                    except (ValueError, IndexError):
                        pass
                    try:
                        wer = float(line.split("=")[-1].strip())
                        log["wer_history"].append(wer)
                    except (ValueError, IndexError):
                        pass

    log["training_seconds"] = time.time() - start_time
    log["return_code"] = process.returncode

    if process.returncode != 0:
        log["status"] = "failed"
        print(f"[ERROR] Training failed (rc={process.returncode})")
        return log

    # ── Step D: Export best checkpoint ───────────────────────────────────
    best_cp, val_bcer = select_by_validation(
        experiment_dir, model_name, starter, eval_list,
        _sibling_tool(lstmtraining_bin, "lstmeval"))
    if not best_cp:
        log["status"] = "no_checkpoint"
        return log

    final_model = experiment_dir / f"{model_name}.traineddata"
    _run([lstmtraining_bin, "--stop_training",
          "--continue_from", str(best_cp),
          "--traineddata",   str(starter),
          "--model_output",  str(final_model)])

    log["model_path"]    = str(final_model)
    log["checkpoint_path"] = str(best_cp)
    log["validation_bcer"] = val_bcer
    log["max_iterations"] = iters
    log["model_size_mb"] = final_model.stat().st_size / (1024 * 1024)
    log["best_cer"]      = min(log["cer_history"]) if log["cer_history"] else None
    log["status"]        = "completed"

    print(f"\n[DONE] {model_name}: {log['training_seconds']:.0f}s, "
          f"{log['model_size_mb']:.1f}MB, CER={log['best_cer']}")

    with open(experiment_dir / "train_log.json", "w") as f:
        json.dump(log, f, indent=2)

    return log
