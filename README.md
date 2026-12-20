# Skin lesion classification with a Keras CNN

A university deep learning assignment. A convolutional network written in Keras classifies dermatoscopic images of skin lesions into 7 diagnostic categories (akiec, bcc, bkl, df, mel, nv, vasc). The repository holds the executed notebook, the scripts that generate it, and the training logs of 16 compared configurations.

## Data

The data is HAM10000, taken from the Kaggle dataset `farjanakabirsamanta/skin-cancer-dataset` (10,015 images of 7,470 lesions). The notebook keeps one image per lesion, so the same lesion cannot land in both training and test data, and it caps the largest class `nv` at the size of the second largest (727). That leaves 2,794 images, split 70/15/15 with stratification: 1,955 training, 419 validation and 420 test images. The dataset is not in the repository.

## Model

The network has `conv_num` blocks of Conv, BatchNorm, max or average pooling and Dropout, with the filter count doubling in each block. After them come Flatten, a dense layer, Dropout and a softmax output. The classes are unbalanced, so the metric is the Matthews correlation coefficient (MCC) instead of accuracy.

## Experiments

There are 16 configurations, each trained for 20 epochs on CPU (about 3.7 hours in total). Every experiment changes one setting of the baseline, except `exp_014`, which combines the best single changes.

| Experiment | Change | Validation MCC | Parameters (millions) | Training time (min) |
|---|---|---|---|---|
| exp_000 | baseline (128x128, 3 blocks, 32 filters, 3x3, dropout 0.2, relu, max pooling) | 0.455 | 29.5 | 14.2 |
| exp_001 | 64x64 input | 0.555 | 7.4 | 5.5 |
| exp_002 | 192x192 input | 0.428 | 66.2 | 35.4 |
| exp_003 | 2 conv blocks | 0.501 | 58.7 | 12.6 |
| exp_004 | 4 conv blocks | 0.501 | 15.1 | 11.4 |
| exp_005 | 16 filters | 0.478 | 14.7 | 6.5 |
| exp_006 | 64 filters | 0.423 | 59.1 | 27.8 |
| exp_007 | 5x5 filters | 0.479 | 29.6 | 19.5 |
| exp_008 | dropout 0.1 | 0.498 | 29.5 | 12.9 |
| exp_009 | dropout 0.4 | 0.395 | 29.5 | 13.6 |
| exp_010 | elu activation | 0.473 | 29.5 | 13.1 |
| exp_011 | selu activation | 0.478 | 29.5 | 13.1 |
| exp_012 | tanh activation | 0.331 | 29.5 | 12.8 |
| exp_013 | average pooling | 0.463 | 29.5 | 12.3 |
| exp_014 | combination of the best single changes | 0.449 | 7.4 | 4.0 |
| exp_015 | baseline without batch normalization | 0.510 | 29.5 | 10.0 |

Validation MCC is taken at the epoch with the lowest validation loss. The full table is in `logs/experiments_summary.csv` (column names are in Slovak).

![Validation MCC of all experiments](figures/compare_all.png)

## Result

The best model is `exp_001` with 64x64 input and a validation MCC of 0.555. On the test set (420 images) it reaches MCC 0.570 and accuracy 0.660. Each configuration was trained only once, and differences under about 0.05 validation MCC are within the epoch-to-epoch noise, so the ranking of the closer experiments is not reliable.

![Confusion matrix of exp_001 on the test set](figures/confusion_matrix.png)

## Repository layout

- `main.ipynb` is the executed notebook. Its text is in Slovak.
- `tools/` has the scripts that generate the notebook, the figures and the PDF report.
- `logs/` has one folder per experiment with the configuration, per-epoch history, TensorBoard logs and, for the chosen model, the test predictions. Model files are not included.
- `figures/` has the training curves and comparison plots.

## How to reproduce

The run used Python 3.12, TensorFlow 2.21.0 and Keras 3.15.1. `requirements.txt` is a pip freeze from Windows, so skip the `pywinpty` line on macOS and Linux.

```bash
python tools/build_notebook.py --epochs 20
jupyter nbconvert --to notebook --execute main.ipynb --output main.executed.ipynb --ExecutePreprocessor.timeout=-1
python tools/build_docs.py
```

The first command regenerates `main.ipynb` from `tools/main.original.ipynb` (the notebook as handed out) plus the cells defined in the script. The second runs it; experiments that already have a `time.json` in `logs/` are skipped. The third builds the PDF report from `logs/` and `figures/`, with the title-page details read from an untracked `tools/title_page_local.py`.
