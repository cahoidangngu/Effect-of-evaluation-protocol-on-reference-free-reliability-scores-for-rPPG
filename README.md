# Effect of evaluation protocol on reference-free reliability scores for rPPG

## Overview
This study investigated how the method of estimating the heart rate and the choice of reference affect the relative performance of reference-free reliability scores for remote photoplethysmography.

![Pipeline: An example of the use of the heart rate obtained from facial images](figures/fig_pipeline.png)

## Project Structure

```
rPPG_reliability/
├── configs/             # Datasets, extractors and protocol parameters
├── scripts/             # Entry points, numbered in running order
│   ├── 1_extract_signals.py
│   ├── 2_build_windows.py
│   ├── 3_train_scores.py
│   ├── 4_evaluate_scores.py
│   ├── 5_make_tables.py
│   ├── 6_make_figures.py
│   └── run_analysis.py  # Steps 3-6
├── core/                # Configuration, column names, windows, labels, window tables
├── datasets/            # One loader per dataset
├── extraction/          # Face crops, the 12 extractors, motion features
├── heart_rate/          # Camera readouts and reference heart rates
├── scores/              # SNR, signal quality, features, trained scores
├── analysis/            # AUROC, bootstrap, comparisons, result tables
├── plots/               # Code that draws the result figures
├── figures/             # Pipeline diagram
└── third_party/         # rPPG-Toolbox setup and licence
```

## Datasets

The datasets are not included. Obtain them from their owners and follow their terms of use. `--root` points to
the folder that has the layout below.

| `--dataset` | Dataset | How to obtain |
|---|---|---|
| `ubfc_rppg` | [UBFC-rPPG](https://sites.google.com/view/ybenezeth/ubfcrppg) | project page |
| `pure` | [PURE](https://www.tu-ilmenau.de/universitaet/fakultaeten/fakultaet-informatik-und-automatisierung/profil/institute-und-fachgebiete/institut-fuer-technische-informatik-und-ingenieurinformatik/fachgebiet-neuroinformatik-und-kognitive-robotik/data-sets-code/pulse-rate-detection-dataset-pure) | request from the authors |
| `mmpd` | [MMPD](https://github.com/McJackTang/MMPD_rPPG_dataset) | request from the authors |
| `tspr` | TSPR  | -- |

```
UBFC-rPPG/                     PURE/
├── subject1/                  ├── 01-01/
│   ├── vid.avi                │   └── *.png
│   └── ground_truth.txt       ├── 01-01.json
├── subject3/                  ├── 01-02/
└── ...                        └── ...

MMPD/                          TSPR/
├── subject1/                  └── <condition>/          # Headmotion, Normal, Talk
│   ├── p1_0.mat                   ├── videos/<subject>.mkv
│   ├── p1_1.mat                   └── <subject>/
│   └── ...                            ├── ppg.csv
└── ...                                └── frame_timestamps.csv
```

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install --force-reinstall --no-deps opencv-python==4.9.0.80  
```
Use [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) for third-party components.
```bash
bash third_party/setup_toolbox.sh                                
```

## Usage

```bash
python scripts/1_extract_signals.py --dataset pure --root /path/to/PURE
python scripts/2_build_windows.py --dataset pure --root /path/to/PURE
# repeat steps 1 and 2 for every dataset then:
python scripts/run_analysis.py --workers 16                              
```


