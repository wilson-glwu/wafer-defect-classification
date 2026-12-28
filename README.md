# Semiconductor wafer defect classification with PyTorch

## 1. Project Overview

A CNN correctly classified 96.78% of validation wafers but detected only **6 of 145 scratches**. This project separates two engineering decisions: which model ranks rare defects most reliably, and when its score should trigger a Scratch prediction.

| Validation metric | CNN Baseline | Selected Configuration |
|---|---:|---:|
| Accuracy | 96.78% | **97.63%** |
| Macro F1 | 75.88% | **87.90%** |
| Scratch Precision | 46.15% | **87.16%** |
| Scratch Recall | 4.14% | **65.52%** |
| Scratch F1 | 7.59% | **74.80%** |

**Selected configuration:** ResNet18 + data augmentation + WeightedRandomSampler (α = 0.5) + Scratch threshold 0.86. The rule favors fewer false alarms. All comparisons below use **26,116 validation wafers**, not test performance.

[Baseline experiments](docs/results/nine_model_validation_comparison.csv) · [Selected decision rule](docs/results/stage2_decisions.csv) · [Research notebook](notebooks/08_gradcam.ipynb)

## 2. Motivation

A wafer map records where dies fail, not just how many fail. A narrow scratch and scattered failures can have similar defect counts but different spatial signatures. For manufacturing review, a missed scratch and an unnecessary inspection also have different costs. Macro F1 gives each class equal weight; Scratch precision, recall and average precision (AP) expose trade-offs that aggregate accuracy hides.

## 3. Dataset and Exploratory Analysis

[WM-811K Wafer Map Dataset](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) contains 811,457 maps. The pipeline retains **172,950 labeled wafers**. Missing labels are excluded, not assigned to `none`. The fixed class order is Center, Donut, Edge-Loc, Edge-Ring, Loc, Random, Scratch, Near-full and none (IDs 0–8).

![Nine WM-811K classes: green normal dies, red defective dies and gray background](docs/figures/wafer_defect_patterns_selected.png)

[Notebook 01](notebooks/01_data_exploration.ipynb) samples one labeled wafer per class with seed 42. Green marks normal dies, red marks defective dies, and gray marks the area outside the wafer. Both green and red dies belong to the valid mask. The label `none` means no annotated failure pattern, not necessarily zero defective dies.

![Log-scale wafer counts for all nine classes](docs/figures/class_distribution.png)

There are 147,431 examples of `none`, 1,193 of Scratch and only 149 of Near-full. This imbalance motivates both class-aware training and per-class reporting.

## 4. Data Engineering and Experimental Design

Two [GroupShuffleSplit passes](src/data_loader.py) group by `lotName` with seed 42. A 30% holdout is split in half, targeting 70/15/15. Actual counts are **120,979 train / 26,116 validation / 25,855 test**. Lot sets must be disjoint. Model selection and threshold analysis use validation only.

[Lazy preprocessing](src/preprocessing.py) converts each map into a valid mask (values 1 or 2) and a defect mask (value 2). Nearest-neighbor resizing preserves binary values and aspect ratio; centered zero padding yields a 2 × 64 × 64 float32 tensor. Labels are int64.

![Input preparation and the CNN and ResNet18 paths](docs/figures/pipeline.png)

**Environment.** The recorded runs used Windows, Python 3.14.11, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132 and an RTX 5060 Laptop GPU. The [dependency list](requirements.txt) targets this CUDA build. Use a trusted dataset copy at `data/LSWMD.pkl`; the loader handles legacy pandas paths and Latin-1 pickle encoding.

**PowerShell, repository root.** Use the existing project environment or prepare a separate clean checkout. Installation is unnecessary for reading the reports.

| Command | Expected output and success criterion | If unsuccessful |
|---|---|---|
| `py -3.14 -m venv .venv` (new checkout only) | Usually silent; exit 0 and a new `.venv\Scripts\python.exe` | Check that the Python launcher can locate 3.14. Do not recreate an existing environment. |
| `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` | `Successfully installed` or `Requirement already satisfied`; exit 0 | For missing CUDA wheels, check Python architecture and access to the configured PyTorch index. |
| `.\.venv\Scripts\python.exe -m pytest -q` | Expected: `13 passed`, exit 0; the GPU check returns early without CUDA | For a missing runner, verify the interpreter and test dependency. |
| `.\.venv\Scripts\python.exe -m notebook` | A local Jupyter URL appears; open the notebooks with the project kernel | If imports fail, check the kernel and launch directory. |

## 5. Model Development

The [custom CNN](src/model.py) uses two convolution–ReLU–pool blocks (16 and 32 channels), a 128-unit hidden layer and dropout 0.3. The [ResNet18](src/resnet.py) uses a stride-one stem and four two-block residual stages. EfficientNet-B0 uses torchvision with `weights=None`, a two-channel stem and nine outputs. All three start from scratch.

The common recipe uses Adam (learning rate 0.001), batch size 64, 10 epochs and the lowest validation cross-entropy checkpoint. Cross-entropy consumes logits. The CNN study compared weighted CE, square-root weighted CE, WeightedRandomSampler, focal loss (γ = 2), data augmentation and combined methods.

![Scratch F1 across nine CNN training recipes](docs/figures/imbalance.png)

Augmentation alone reduced Scratch F1 to 5.52%. Pairing it with sampling raised F1 to 31.22%. The selected recipe samples with replacement using class count raised to −0.5. It applies quarter-turn rotations and independent horizontal and vertical flips to both masks together, excluding `none`. Validation remains sequential and unaugmented.

## 6. Model Performance

[Notebook 07](notebooks/07_resnet.ipynb) compares [11 completed experiments](docs/results/completed_validation_comparison.csv): nine CNN recipes, baseline ResNet18 and ResNet18 with augmentation and weighted sampling. The table below adds EfficientNet-B0 from Notebook 08 for a matched comparison.

**Architecture comparison — Argmax only.** Each model uses augmentation and weighted sampling. Times sum the ten recorded epoch durations, not inference latency.

| Model | Accuracy | Macro F1 | Scratch F1 | Scratch AP | Parameters | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| CNN Best | 96.80% | 80.35% | 31.22% | 0.353 | 1.05M | 7.32 |
| ResNet18 | **97.54%** | **87.37%** | **70.10%** | **0.814** | 11.17M | 53.48 |
| EfficientNet-B0 | 97.09% | 84.30% | 60.06% | 0.714 | 4.02M | 28.98 |

![Baseline, model candidates and the selected ResNet decision rule](docs/figures/progression.png)

ResNet18 led on [F1 for all nine classes](docs/results/stage1_nine_classes.csv). EfficientNet-B0 used about 64% fewer parameters but ranked scratches less effectively. The final group above changes only the decision rule, not the model weights.

[Full metrics](docs/results/stage1_overall.csv) · [Scratch precision, recall and F1](docs/figures/scratch_metrics.png) · [TP, FP and FN](docs/figures/scratch_errors.png)

## 7. Explainability and Decision Optimization

![Scratch-target Grad-CAM across models and two ResNet errors](docs/figures/cam_examples.png)

The top row compares the same Scratch logit target on one validation wafer. Below, ResNet missed a Scratch as `none` and flagged an Edge-Loc as Scratch. Each heatmap is normalized separately; brightness does not measure confidence. Of 36 missed scratches, 19 went to `none`, 14 to Loc and 3 to Edge-Loc.

**Does line geometry add information?** Median [PCA first-component variance ratios](docs/results/scratch_geometry_summary.csv) were similar for true positives (0.594), false negatives (0.598) and false positives (0.591). These selected groups do not represent all negatives. Against all validation negatives, [RANSAC](docs/results/geometry_univariate_ranking.csv) inlier count reached ROC AUC 0.818 but AP only 0.018.

The [five-fold lot-grouped hybrid experiment](docs/results/hybrid_metrics_with_references.csv) used training-fold imputation, scaling and threshold selection. Raw ResNet scores (A), score-only logistic regression (B), geometry alone (C) and the combined model (D) achieved OOF AP of 0.814, 0.802, 0.049 and 0.756. Combining the score with inlier ratio, inlier count, continuity, residual RMS and defect ratio did not improve ranking.

![Scratch PR curves and the fixed ResNet threshold trade-off](docs/figures/decision.png)

**Fixed override:** predict Scratch when its probability is at least 0.86; otherwise select the highest-scoring non-Scratch class. Compared with Argmax, false positives fell from **57 to 14** while false negatives rose from **36 to 50**. Of 57 reassigned wafers, 36 were corrected, 14 became misses and 7 remained incorrect.

![Validation confusion matrix after the fixed override](docs/figures/confusion.png)

Loc and `none` recovered 10 and 24 correct predictions respectively. Edge-Loc, Edge-Ring and Random lost some precision. [Per-class changes](docs/results/stage2_nine_classes.csv) · [Reassignment audit](docs/results/stage2_other_eight.csv)

## 8. Key Findings

1. **Model architecture.** With the same augmentation, weighted sampling and Argmax rule, ResNet18 achieved the highest F1 in all nine classes. Its validation Macro F1 was **87.37%**, compared with **84.30%** for EfficientNet-B0 and **80.35%** for CNN Best.
2. **Class imbalance.** The baseline CNN detected just 6 of 145 scratches despite 96.78% accuracy. Augmentation alone reduced Scratch F1 from 7.59% to 5.52%, but pairing it with weighted sampling raised F1 to 31.22%.
3. **Model size and training cost.** CNN Best trained fastest (7.32 minutes). EfficientNet-B0 used 64% fewer parameters than ResNet18 and trained in 28.98 rather than 53.48 minutes, but its Scratch AP was lower (0.714 vs. 0.814).
4. **Explainability and geometry.** Grad-CAM helped inspect individual errors, but PCA showed similar linearity across correct and incorrect Scratch predictions. Adding RANSAC features to the ResNet score reduced out-of-fold AP from 0.814 to 0.756.
5. **Decision threshold.** At 0.86, ResNet18 reduced Scratch false positives from 57 to 14 and raised Scratch F1 from 70.10% to 74.80%. The trade-off was 14 additional missed scratches: recall fell from 75.17% to 65.52%.

**Limitations.** Model and threshold selection used the same validation split. Hybrid cross-validation does not remove the effect of prior model selection. Near-full had only 27 validation wafers, so one case changes recall by 3.70 percentage points. Grad-CAM shows associations, not causes. Notebook 05's historical baseline Test evaluation remains part of the project history; the Task 009 Test results and their limitations are documented below.

### Conclusion

**ResNet18 was the strongest model on this validation split.** The 0.86 threshold is preferable when reducing false alarms is the priority; Argmax caught more scratches. Neither rule achieved both 80% precision and 70% recall, so the choice depends on the relative costs of missed defects and unnecessary inspections.

## 9. Task 009 Final Test Evaluation

Notebook 09 evaluates the existing checkpoints on the fixed lot-grouped Test split: **25,855 wafers**, including **177 Scratch** and **15 Near-full** samples. It does not retrain, resplit, retune a checkpoint or search the threshold. The five configurations are ordered as CNN Baseline + Argmax, CNN Best + Argmax, ResNet18 Best + Argmax, EfficientNet-B0 + Argmax and ResNet18 Best + Threshold 0.86.

| Model | Accuracy | Macro F1 | Scratch Precision | Scratch Recall | Scratch F1 | Scratch AP | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN Baseline + Argmax | 96.69% | 75.38% | 56.52% | 7.34% | 13.00% | 0.251 | 13 | 10 | 164 |
| CNN Best + Argmax | 96.91% | 80.31% | 67.82% | 33.33% | 44.70% | 0.434 | 59 | 28 | 118 |
| ResNet18 Best + Argmax | **97.73%** | **87.72%** | 74.60% | **79.66%** | **77.05%** | **0.854** | 141 | 48 | 36 |
| EfficientNet-B0 + Argmax | 97.27% | 86.33% | 58.62% | 76.84% | 66.50% | 0.766 | 136 | 96 | 41 |
| ResNet18 Best + Threshold 0.86 | 97.71% | 87.36% | **87.79%** | 64.97% | 74.68% | **0.854** | 115 | **16** | 62 |

See the [five-model Test comparison](docs/results/task009_test_model_comparison.csv), [per-class metrics](docs/results/task009_test_per_class_metrics.csv), [Validation vs Test comparison](docs/results/task009_validation_vs_test.csv), and [final report](docs/results/task009_final_test_report.md).

![Task 009 overall Test accuracy and Macro F1](docs/figures/task009_overall_accuracy_macro_f1.png)

Validation-to-Test gaps are small for accuracy and Macro F1 for the three strongest configurations: EfficientNet-B0 improved from 97.09% to 97.27% accuracy and from 84.30% to 86.33% Macro F1; ResNet18 Argmax improved from 97.54% to 97.73% accuracy and from 87.37% to 87.72% Macro F1. These changes do not by themselves establish overfitting. The Test class distribution is highly imbalanced, and the Scratch and Near-full subsets contain only 177 and 15 wafers.

![Task 009 Validation and Test performance](docs/figures/task009_validation_vs_test.png)

On Test, the fixed ResNet threshold reduced Scratch FP from **48 to 16** but increased FN from **36 to 62** relative to Argmax. Scratch precision increased from 74.60% to 87.79%, while recall decreased from 79.66% to 64.97%. The threshold was selected earlier using Validation and was not re-searched on Test.

![Task 009 ResNet18 Argmax and threshold comparison](docs/figures/task009_resnet_argmax_vs_threshold.png)

**Task 009 limitations.** Task 005 previously evaluated CNN Baseline on the Test Dataset. This task did not use Test results to adjust model weights, select a model or search the threshold, but the Test Set should not be described as never-seen completely independent data. Near-full has only 15 Test samples and Scratch has 177. Threshold 0.86 is fixed from the earlier Validation analysis. The five-model comparison is therefore a final held-out evaluation under the existing project protocol, not a new independent dataset study.

### Conclusion

ResNet18 + Argmax gives the highest Test accuracy, Macro F1, Scratch recall and Scratch AP among the five configurations. The fixed 0.86 threshold offers substantially higher Scratch precision and fewer false positives, at the cost of 26 additional missed Scratch wafers. EfficientNet-B0 is competitive and smaller, but its Test Scratch precision and F1 trail ResNet18.

## 10. Repository Structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/       # Tasks 001–008
├── src/             # Data pipeline, models and Grad-CAM
├── tests/           # Synthetic checks
└── docs/
    ├── figures/
    ├── results/
    └── REPRODUCIBILITY.md
```

| Task | Research workflow |
|---|---|
| [001](notebooks/01_data_exploration.ipynb) | Inspect wafer maps, labels and class frequencies. |
| [002](notebooks/02_dataset_dataloader.ipynb) | Split by lot and build two-channel inputs. |
| [003](notebooks/03_cnn_model.ipynb) | Define the CNN and verify its output shape. |
| [004](notebooks/04_model_training.ipynb) | Train the baseline and select a checkpoint. |
| [005](notebooks/05_model_evaluation.ipynb) | Review the historical baseline test evaluation. |
| [006](notebooks/06_class_imbalance.ipynb) | Compare loss functions, sampling and augmentation. |
| [007](notebooks/07_resnet.ipynb) | Compare completed CNN and ResNet18 experiments. |
| [008](notebooks/08_gradcam.ipynb) | Analyze Scratch errors, compare architectures and evaluate decision rules. |
| [009](notebooks/09_final_test_evaluation.ipynb) | Evaluate the selected checkpoints on the fixed Test split and compare Argmax with the fixed Scratch threshold. |

Browse the [figures](docs/figures/) and [results](docs/results/) or see the [reproducibility guide](docs/REPRODUCIBILITY.md) for execution order, checkpoints and expected outputs.
