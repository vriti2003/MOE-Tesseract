# MoE experiments

[sweep_configs.py](../main-codebase/ocr/sweep_configs.py) defines the runs: nine combinations of expert count `K` (2, 4, 8) and expert width `dff` (128, 256, 384), plus `k = 2` at `K = 4`, `dff = 128`. See the [main README](../README.md) for the commands.

`ablations/<model>/<settings>/` holds:

- `pretrain/<dataset>/` and `finetune/<dataset>/`: checkpoints, `.traineddata`, `lstmtraining.log`, `train_log.json`
- `finetune/<dataset>/eval_val.json`: CER, WER and settings used by `make_tables.py`
- `smoke/`: the same layout for `--smoke` runs, which the tables ignore
