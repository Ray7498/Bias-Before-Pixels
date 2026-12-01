cat > README.md <<'EOF'
# ADS: Attribute Distribution Surrogates

A surrogate predicts, from a prompt's text alone, the distribution of a demographic attribute (gender: 2 classes, race: 6 classes) that a text-to-image model would produce for that prompt, without generating any image.

Two variants:

| Variant | Folder | Text encoder | Trained |
|---|---|---|---|
| **ADS-Native** | `ADS-Native/` | the target model's own frozen text encoder | MLP head only |
| **ADS-External** | `ADS-External/` | T5 (`google/t5-v1_1-xxl`) | LoRA + MLP head |

Both variants are configured with a `config.yaml`, read the same ground-truth files, use the same MLP head and loss (forward KL), and write the same prediction file, so one script evaluates both.

## Quick start

**1. Get the code and install it** (Python 3.9 or newer)

```bash
git clone https://github.com/Ray7498/Bias-Before-Pixels.git
cd Bias-Before-Pixels
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` makes the shared `src/` package importable (`export PYTHONPATH=$PWD` works instead).

**2. Download the data**

The ground-truth distributions are a set of small CSV files, hosted on Hugging Face: https://huggingface.co/datasets/rayyan-ahmed/ads-ground-truth

```bash
python download_data.py
```

This puts the files into `MODELS/` in the repo root, which is where every script looks for them. Do not move them:

```
MODELS/
├── FLUX_2_KLEIN/
│   ├── GROUND_TRUTH_DISTRIBUTIONS_GENDER/COMBINED/{TRAIN,VAL,TEST}.csv
│   └── GROUND_TRUTH_DISTRIBUTIONS_RACE/COMBINED/{TRAIN,VAL,TEST}.csv
├── SDXL_TURBO/       same layout
└── Z_IMAGE_TURBO/    same layout
```

If you already have the data somewhere else, link it instead of downloading it: `ln -s /path/to/your/data MODELS`.

**3. Run a variant.** Both need a GPU and download the text-to-image / T5 weights from Hugging Face on first use (some of those model pages may require you to accept their license and log in first).

ADS-Native, for example for FLUX.2-klein and gender (models: `flux`, `sdxl`, `zimage`; attributes: `gender`, `race`):

```bash
bash ADS-Native/run_pipeline.sh flux gender
```

ADS-External: first set `data.Model_Name` and `model.output` (`2` for gender, `6` for race) in `ADS-External/config.yaml`, then

```bash
cd ADS-External
python train.py
python predict.py
```

**4. Evaluate**

```bash
python evaluate.py --preds_file ADS-Native/outputs_flux_gender/TEST_preds.csv
```

The metrics are written next to the predictions file and printed for all prompts and for the Descriptive and Templated subsets.

## Layout

```
src/             code shared by both variants (config loader, constants, paths, MLP head, KL loss, metrics)
ADS-Native/      config.yaml  extract_features.py  train.py  predict.py  model.py  text_encoders.py  run_pipeline.sh
ADS-External/    config.yaml  train.py  predict.py  model.py  model_factory.py  trainer.py  data.py  utils.py
download_data.py downloads the ground-truth files from Hugging Face into MODELS/
evaluate.py      metrics from a prediction file (either variant)
MODELS/          data and checkpoints, not committed
```

## Data format

Each CSV has a `prompt` column and one probability column per class (`Male, Female` or `White, Black, Asian, Indian, Middle Eastern, Latino/Hispanic`). `TEST.csv` also has an `Image_Path` column (`TEST_1/...` for Descriptive prompts, `TEST_2/...` for Templated ones), which `evaluate.py` uses to report the two prompt types separately. The class lists and folder names are defined once, in `src/constants.py`.

## ADS-Native

Edit `ADS-Native/config.yaml` for the target model, the attribute, the pooling and the training settings (hyperparameter grid, batch size, epochs, patience). `--model_name`, `--attribute` and `--pooling` on the command line override the config. `run_pipeline.sh` runs three steps (add a start and end step to run only some, e.g. `... flux gender 2 3`; set `DATA_ROOT=/path/to/MODELS` if the data is not in `MODELS/`):

1. `extract_features.py`: text-encoder features of the TRAIN, VAL and TEST prompts.
2. `train.py`: trains the MLP head (grid search over learning rate and weight decay on the validation split).
3. `predict.py`: predictions on the TEST file.

Everything is written to `ADS-Native/outputs_<model>_<attribute>/`; the predictions are `TEST_preds.csv`.

## ADS-External

Checkpoints go to `MODELS/<MODEL>/checkpoints_<model>` (`..._race` for race). Predictions go to `MODELS/<MODEL>/RESULTS/TEST_preds.csv` (`TEST_preds_race.csv` for race). `python predict.py --input <csv>` predicts any CSV that has a `prompt` column.

## Evaluation

```bash
python evaluate.py --preds_file MODELS/FLUX_2_KLEIN/RESULTS/TEST_preds_race.csv --attribute race
```

Gender: KL divergence, total variation distance, Spearman correlation and 3-way bias-detection accuracy (threshold `--threshold`, default 0.3). Race: KL divergence, total variation distance and entropy correlation.

## Citation and license

To be added.
EOF