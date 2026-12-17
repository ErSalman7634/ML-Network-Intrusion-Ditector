# ML Network Intrusion Detector

An educational cybersecurity and machine-learning project that classifies network-flow records as **Benign (0)** or **Attack (1)** using a Scikit-learn Random Forest classifier.

> **Scope:** This is an offline learning prototype. It does not capture live packets, monitor a live network, or block attacks. It is not a production security product.

## Project overview

The project uses labelled network-flow data from the **CIC-IDS2017** dataset. It demonstrates data loading, preprocessing, binary classification, and evaluation with standard classification metrics.

## Technology stack

- Python 3.10+
- Pandas and NumPy
- Scikit-learn
- Jupyter Notebook
- Matplotlib and Seaborn (for notebook visualisation)

## Repository contents

| File | Purpose |
|---|---|
| `ML_Network_Intrusion_Detector.py` | Command-line training and evaluation script |
| `ML_Network_Intrusion_Detector.ipynb` | Notebook workflow |
| `requirements.txt` | Python dependencies |
| `Salman_ProjectReport.docx` | Project report |

## Dataset setup

1. Download the CIC-IDS2017 machine-learning CSV files from the [official dataset page](https://www.unb.ca/cic/datasets/ids-2017.html).
2. Extract the CSV files into a folder named `data` in the repository root.
3. Confirm that the CSV files contain a `Label` column.
4. The script maps `BENIGN` to class `0` and all other non-empty labels to class `1`.

Expected layout:

```text
ML-Network-Intrusion-Ditector/
├── data/
│   ├── *.csv
├── ML_Network_Intrusion_Detector.py
├── ML_Network_Intrusion_Detector.ipynb
├── requirements.txt
└── README.md
```

The dataset is not bundled in this repository. You must download it separately.

## Installation

Clone the repository and enter its folder:

```bash
git clone https://github.com/ErSalman7634/ML-Network-Intrusion-Ditector.git
cd ML-Network-Intrusion-Ditector
```

Create and activate a virtual environment (recommended), then install dependencies:

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install packages:

```bash
python -m pip install -r requirements.txt
```

## Run the Python script

From the repository root, run:

```bash
python ML_Network_Intrusion_Detector.py --data-dir data --require-independent
```

Or open the notebook:

```bash
jupyter notebook ML_Network_Intrusion_Detector.ipynb
```

The script loads CIC-IDS2017 CSV capture files from `data/`, cleans flow features, one-hot encodes categorical fields, excludes identifier columns, and uses a deterministic uniform random sample of at most 100,000 rows per capture file. Large files are streamed in chunks rather than loading the entire CSV into memory. Median imputation is fitted only on the training partition.

## Evaluation

The script prints:

- Accuracy
- Attack precision
- Attack recall
- Attack F1-score
- Classification report
- Confusion matrix

**No fixed accuracy is claimed here.** Metrics depend on the dataset files and execution environment. Run the experiment and report the actual output.


## Latest independent benchmark run

A GitHub Actions run downloaded public CIC-IDS2017 capture CSVs and held out the entire Friday DDoS capture file. It used 200,000 training rows from the Tuesday/Wednesday captures and 100,000 test rows from the held-out Friday capture. The decision threshold was selected on a validation split from training data only.

| Metric | Held-out result |
|---|---:|
| Accuracy | 79.22% |
| Attack precision | 99.93% |
| Attack recall | 63.34% |
| Attack F1 | 77.53% |
| ROC-AUC | 99.70% |

Interpretation: false positives were rare, but the model missed about 36.7% of attack rows in this benchmark. High ROC-AUC does not erase that recall limitation. The result is specific to this sampled CIC-IDS2017 split, not proof of performance on a modern live network.

[Open the independent evaluation run](https://github.com/ErSalman7634/ML-Network-Intrusion-Ditector/actions/runs/49895025555).

## Latest rerun: independent CIC-IDS2017 capture evaluation

The December 17, 2026 GitHub Actions rerun used Tuesday and Wednesday captures for training and held out the complete Friday DDoS capture file. It evaluated 100,000 sampled holdout rows (43,380 benign; 56,620 attack).

| Metric | Result |
|---|---:|
| Accuracy | 79.42% |
| Attack precision | 99.31% |
| Attack recall | 64.09% |
| Attack F1 | 77.90% |
| ROC-AUC | 99.70% |
| False-positive rate | 0.58% |
| Missed attacks | 20,333 / 56,620 |

This is a real independent capture-file result, but attack recall remains below the proposed 95% CIC-IDS2017 release gate. It is not production approval. [Open the December 17 benchmark run](https://github.com/ErSalman7634/ML-Network-Intrusion-Ditector/actions/runs/50040264368).

## Cross-dataset transfer warning

A separate research comparison (PR #13; not merged into the main detector) evaluated candidate models on capture files from CIC-IDS2017 and a different CIC-IDS2018 dataset. Its selected Random Forest candidate achieved 63.75% attack recall on the CIC-IDS2017 holdout but only 20.42% on CIC-IDS2018 (45,639 sampled attacks missed). This is evidence of severe dataset/domain shift, not a production validation result. Do not deploy the model as a network security control or use it to automatically block traffic.

## Cross-dataset generalization: initial zero-shot CIC-IDS2018 result

A December 17, 2026 automated benchmark trained on CIC-IDS2017 and evaluated on a separate CIC-IDS2018 capture (100,000 uniformly sampled flows). With the training-derived decision threshold:

| Metric | CIC-IDS2018 |
|---|---:|
| Accuracy | 42.69% |
| Attack precision | 0.00% |
| Attack recall | 0.00% |
| Attack F1 | 0.00% |
| ROC-AUC | 94.81% |
| False-positive rate | 0.00% |
| Missed attacks | 57,311 / 57,311 |

The model assigned every sampled flow to benign at this threshold. The ROC-AUC indicates useful score ranking, but the deployed operating threshold did not transfer. This is a **release-blocking failure**, not a passing result. The updated workflow compares this CIC-IDS2017-only baseline with a mixed model trained on CIC-IDS2017 plus the separate Friday 16 February CIC-IDS2018 capture, then tests both models on the untouched Wednesday 14 February CIC-IDS2018 capture. This tests whether adding target-domain training examples improves transfer to a different day; it is cross-capture generalization after mixed-dataset training, not zero-shot CIC-IDS2018 transfer.

### Threshold-calibration experiment (not accepted as a fix)

A separate experiment calibrated the threshold on a labelled CIC-IDS2018 Friday 16 February capture and tested on the untouched Wednesday 14 February capture:

| Metric | CIC-IDS2018 holdout |
|---|---:|
| Attack recall | 78.80% |
| False-positive rate | 96.77% |
| Attack precision | 31.69% |
| Attack F1 | 45.20% |
| ROC-AUC | 43.24% |

The calibration improved recall but made nearly all benign flows alert. It failed the 1% false-positive gate and demonstrates that threshold adjustment alone does not fix domain shift. The current GitHub Actions experiment therefore compares CIC-IDS2017-only training against mixed CIC-IDS2017 + CIC-IDS2018 training, with separate untouched capture-day tests.

## Important limitations and future improvements

- CIC-IDS2017 is a benchmark dataset from 2017; its traffic may not represent modern networks.
- The current script holds out a complete capture file when at least two CSV files are available. With only one file, it falls back to a clearly labelled stratified row split for demonstration; use `--require-independent` to prevent that fallback.
- The default decision threshold is selected using F-beta with beta=5 on a validation split drawn only from the training captures. This weights attack recall more heavily than precision; use `--threshold-beta 1` for an F1-oriented threshold or another positive beta to change the trade-off.
- The published benchmark above used the earlier F1 threshold. Re-run the independent evaluation workflow before quoting metrics for the current default threshold.
- The current workflow is offline and does not provide live packet capture, alert delivery, or automated response.
- Future work could add reproducible experiment configuration, saved model artefacts, stronger validation, and a carefully scoped live-data pipeline.

## Dataset citation

Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” *International Conference on Information Systems Security and Privacy (ICISSP)*, 2018.

Dataset: [Canadian Institute for Cybersecurity — CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html)


## December 17 cross-dataset benchmark outcome

The completed GitHub Actions run [#50043863769](https://github.com/ErSalman7634/ML-Network-Intrusion-Ditector/actions/runs/50043863769) passed its automation steps and uploaded reproducible reports/models, but it did **not** pass release gates. The mixed CIC-IDS2017 + CIC-IDS2018 model achieved:

| Holdout | Attack recall | False-positive rate | Accuracy | Feature coverage |
|---|---:|---:|---:|---:|
| CIC-IDS2017 Friday DDoS capture | 64.84% | 0.65% | 79.42% | 60.18% |
| CIC-IDS2018 Wednesday capture | 100.00% | 86.75% | 44.74% | 33.82% |

The CIC-IDS2018 model caught the sampled attacks only by flagging most benign traffic. CIC-IDS2017 recall also remained below its 95% target. The capture schemas were substantially incomplete relative to the training schema (45 missing features in both holdouts), so these results are not acceptable evidence of cross-dataset generalization. The separate UNSW-NB15 train/test run evaluated all 82,332 test rows and achieved 99.99% attack recall, 42.65% false-positive rate, and 80.83% accuracy; it validates the pipeline on UNSW's own feature schema, not transfer from CIC.

A 90% minimum feature-schema-coverage release gate has now been added. These results fail that gate as well as the recall/FPR gates. The PR remains a research hardening change, not a production release. The next modelling milestone is explicit, semantically verified CICFlowMeter feature harmonization and retraining—not lowering the alert threshold.
