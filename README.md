# MoE-Tesseract

MoE-Tesseract adds a Mixture-of-Experts (MoE) layer to the Tesseract 5 LSTM recognizer, for OCR of historical Devanagari manuscripts. See the [paper](MOE-Tesseract.pdf).

[![Paper Status](https://img.shields.io/badge/Paper-Accepted_(_ICDAR_HIP_2026_)-success)](https://arxiv.org/your-link) <br>

## Overall Workflow

```
line image -> Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx512 -> MoE -> O1c -> CTC
```

## 1. Set up

Debian or Ubuntu, Python 3.12 or newer. Run everything from the repository root.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

git clone https://github.com/tesseract-ocr/langdata_lstm.git main-codebase/tesseract/langdata_lstm
git -C main-codebase/tesseract/langdata_lstm checkout 07930fd9f246622c26eb5de794d9212ceac432d3
git clone https://github.com/tesseract-ocr/tessdata_best.git main-codebase/tesseract/tessdata_best
git -C main-codebase/tesseract/tessdata_best checkout e12c65a915945e4c28e237a9b52bc4a8f39a0cec

bash main-codebase/build_moe_tesseract.sh      # patched Tesseract 5.3.4
```

The build installs to `/usr/local/tesseract-moe` and uses `sudo`. Without root, with the build packages already installed:

```bash
SKIP_APT=1 INSTALL_PREFIX="$HOME/tesseract-moe" bash main-codebase/build_moe_tesseract.sh
```

Then, in every new shell (change the prefix if you changed it above):

```bash
export PREFIX=/usr/local/tesseract-moe
export PATH="$PREFIX/bin:$PATH"
export MOE_LSTMTRAINING="$PREFIX/bin/lstmtraining"
export TESSDATA_PREFIX="$PREFIX/share/tessdata"
```

Check the layer's gradients before a long run:

```bash
bash main-codebase/tests/run_gradcheck.sh       # must end with PASS
```

## 2. Data

Dataset download: **TODO: add the link to the released dataset.**

Each dataset is a folder under `datasets/` with prepared splits:

```
datasets/<name>/splits/train_files.txt   one .lstmf path per line
datasets/<name>/splits/eval_files.txt    validation lines; each .lstmf has a .png/.jpg and .gt.txt beside it
```

| Folder | Used for |
| --- | --- |
| `datasets/synth_printed-820-fonts/` | pretraining |
| `datasets/AnciDev/` | fine-tuning and evaluation |
| `datasets/Extended-AnciDev/` | fine-tuning and evaluation |

To prepare a folder from your own line images, write `train.txt` and `val.txt` with one `image-path transcription` per line, then:

```bash
python main-codebase/convert_dataset.py --dataset-dir datasets/<name> \
    --train train.txt --val val.txt
```

If a release has only images and transcriptions, [make_splits.py](main-codebase/make_splits.py) writes manuscript-level 80/20 lists (seed 42). Those lists may differ from the ones used in the paper.

## 3. Fine-tuning of the Tesseract and MOE-Tesseract models

Try one run with tiny iteration counts first (add `--smoke`). `--dry-run` lists the runs.

```bash
SWEEP="python main-codebase/05_sweep_model_b.py"
EXT=Extended-AnciDev

# Tables 3 and 4: nine K x dff models and the k=2 model
$SWEEP --finetune-bench $EXT

# Table 2: zero-shot, fine-tuned baseline and MoE (K=4, dff=128) on both datasets
for DATA in AnciDev $EXT; do
    $SWEEP --finetune-bench $DATA --only-arch tess5_zeroshot
    $SWEEP --finetune-bench $DATA --only-arch tess5_baseline
    $SWEEP --finetune-bench $DATA --only-arch moe_K4_dff128
done

python main-codebase/make_tables.py
```

Settings are in [sweep_configs.py](main-codebase/ocr/sweep_configs.py): pretraining 200,000 iterations at learning rate 0.002, fine-tuning 100,000 at 0.00001, momentum 0.2, Adam beta 0.999. A finished pretraining run is reused when you change the fine-tuning dataset.

Results are written under `ablations/<model>/<settings>/`. `--workers N` runs `N` models at once.

The training log prints the share of time steps each expert received (`MoE utilization`). **Check it early:** an expert that stays near 0% means routing has collapsed.

Run times depend on the machine. The fine-tuning step with 100,000 iterations took about 42 hours on the original hardware with the earlier layer.

## 4. Train and use a single model

```bash
python main-codebase/03_train_model_b.py --dataset-dir datasets/synth_printed-820-fonts \
    --output-dir runs/pretrain --max-iterations 200000 --learning-rate 0.002
python main-codebase/03_train_model_b.py --approach finetune --checkpoint runs/pretrain \
    --dataset-dir datasets/AnciDev --output-dir runs/finetune

tesseract line.png stdout --tessdata-dir runs/finetune -l moe_hindi --oem 1 --psm 13
```

`02_train_model_a.py` does the same for standard Tesseract. MoE models need the patched `tesseract`. Models made with the earlier MoE layer cannot be loaded.

## License

[Creative Commons Attribution 4.0 International](LICENSE). [Tesseract](https://github.com/tesseract-ocr/tesseract/blob/5.3.4/LICENSE) and other third-party resources keep their own licenses.
