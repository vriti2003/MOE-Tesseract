# Shared OCR code

Run the numbered Python scripts from this directory or prefix their paths with `main-codebase/` from the repository root.

| Location | Contents |
| --- | --- |
| `ocr/` | Shared configuration, split-file handling, training engine, and MoE architecture grid |
| `tesseract/` | MoE C++ sources and the local `langdata_lstm` and `tessdata_best` checkouts |
| `analysis/` | Notebook for plotting and summarizing training logs |
| `outputs/` | Local checkpoints, trained models, evaluation reports, logs, and analysis exports |

`ocr/config.py` locates the shared `datasets/` directory at the repository root. The MoE sweep writes individual runs to `ablations/` and its aggregate report to `outputs/reports/`. The analysis notebook reads from `outputs/logs/` and writes to `outputs/analysis/`.

For MoE training, set `MOE_LSTMTRAINING` to the patched binary built by `build_moe_tesseract.sh`. Use the corresponding patched `tesseract` for MoE inference.

Relative paths inside training lists and evaluation manifests are relative to the file that lists them. Absolute paths are supported for external data.

| Script | Purpose |
| --- | --- |
| `make_splits.py` | Manuscript-level train/validation lists |
| `make_tables.py` | Paper Tables 2-4 from the evaluation reports |
| `tests/run_gradcheck.sh` | Gradient check of the MoE layer |
