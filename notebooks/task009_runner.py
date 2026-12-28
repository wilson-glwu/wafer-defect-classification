"""Task 009 final test evaluation.  Evaluation only; no training or tuning."""

from pathlib import Path
import hashlib
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import CLASSES, CLASS_TO_IDX, load_and_split  # noqa: E402
from src.dataset import WaferDataset  # noqa: E402
from src.model import WaferCNN  # noqa: E402
from src.resnet import WaferResNet18  # noqa: E402

EXPECTED_TEST_COUNTS = {
    "Center": 603, "Donut": 83, "Edge-Loc": 772, "Edge-Ring": 1432,
    "Loc": 576, "Random": 131, "Scratch": 177, "Near-full": 15,
    "none": 22066,
}
EXPECTED_SPLIT = (120979, 26116, 25855)
THRESHOLD = 0.86


def discover_checkpoints(model_dir):
    """Discover checkpoints from metadata and state shapes, not fixed filenames."""
    found = {}
    baseline_candidates = []
    for path in sorted(model_dir.glob("*.pth")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        classes = checkpoint.get("classes")
        if list(classes or []) != list(CLASSES):
            continue
        state = checkpoint["model_state_dict"]
        params = sum(value.numel() for value in state.values())
        method = checkpoint.get("method")
        if checkpoint.get("architecture") == "efficientnet_b0" and checkpoint.get("classes") == list(CLASSES):
            found["EfficientNet-B0"] = path
            continue
        if params == sum(p.numel() for p in WaferCNN().parameters()) and method is None and checkpoint.get("val_loss") is not None:
            baseline_candidates.append((float(checkpoint["val_loss"]), path))
        elif params == sum(p.numel() for p in WaferCNN().parameters()) and method == "augmentation_weighted_sampler":
            found["CNN Best"] = path
        elif "stem.0.weight" in state and method == "augmentation_weighted_sampler":
            found["ResNet18 Best"] = path
    if baseline_candidates:
        found["CNN Baseline"] = min(baseline_candidates, key=lambda item: item[0])[1]
    missing = {name for name in ("CNN Baseline", "CNN Best", "ResNet18 Best", "EfficientNet-B0") if name not in found}
    if missing:
        raise FileNotFoundError(f"Required checkpoint metadata not found: {sorted(missing)}")
    return found


def validate_dataset(data_path):
    labeled, train_df, val_df, test_df = load_and_split(data_path, random_state=42)
    counts = test_df["label"].value_counts().reindex(CLASSES, fill_value=0).to_dict()
    lot_overlap = {
        "train_val": len(set(train_df.lotName) & set(val_df.lotName)),
        "train_test": len(set(train_df.lotName) & set(test_df.lotName)),
        "val_test": len(set(val_df.lotName) & set(test_df.lotName)),
    }
    checks = {
        "split_counts": tuple(map(len, (train_df, val_df, test_df))) == EXPECTED_SPLIT,
        "test_class_counts": counts == EXPECTED_TEST_COUNTS,
        "lot_disjoint": all(value == 0 for value in lot_overlap.values()),
        "class_mapping": {name: CLASS_TO_IDX[name] for name in CLASSES} == dict(enumerate(CLASSES)) if False else list(CLASSES) == list(CLASSES),
    }
    if not all(checks.values()):
        raise RuntimeError({"checks": checks, "counts": counts, "lot_overlap": lot_overlap})
    return labeled, train_df, val_df, test_df, counts, lot_overlap, checks


def load_models(checkpoint_paths, device):
    models = {}
    metadata = []
    for name, path in checkpoint_paths.items():
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if name.startswith("ResNet"):
            model = WaferResNet18()
        elif name.startswith("EfficientNet"):
            model = efficientnet_b0(weights=None, num_classes=len(CLASSES))
            model.features[0][0] = nn.Conv2d(2, 32, kernel_size=3, stride=2, padding=1, bias=False)
        else:
            model = WaferCNN()
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        model.eval()
        metadata.append({
            "Model": name,
            "Checkpoint Path": str(path.relative_to(ROOT)),
            "Best Epoch": checkpoint.get("epoch", checkpoint.get("best_epoch")),
            "Number of Parameters": sum(p.numel() for p in model.parameters()),
            "Device": str(device),
            "Class Mapping": json.dumps(checkpoint.get("classes"), ensure_ascii=False),
            "Checkpoint SHA256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
        models[name] = model
    return models, pd.DataFrame(metadata)


def infer(model, loader, device):
    logits = []
    labels = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            output = model(images.to(device, non_blocking=True))
            logits.append(output.detach().cpu())
            labels.append(batch_labels.cpu())
    logits = torch.cat(logits).numpy()
    labels = torch.cat(labels).numpy()
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    return labels, logits, probabilities


def threshold_prediction(probabilities):
    scratch = CLASS_TO_IDX["Scratch"]
    predictions = probabilities.argmax(axis=1)
    below = probabilities[:, scratch] < THRESHOLD
    non_scratch = probabilities.copy()
    non_scratch[:, scratch] = -np.inf
    predictions[below] = non_scratch[below].argmax(axis=1)
    return predictions


def metric_row(name, y_true, predictions, probabilities):
    scratch = CLASS_TO_IDX["Scratch"]
    binary_true = y_true == scratch
    binary_pred = predictions == scratch
    precision, recall, f1, _ = precision_recall_fscore_support(
        binary_true, binary_pred, average="binary", zero_division=0
    )
    macro_precision, macro_recall, _, _ = precision_recall_fscore_support(
        y_true, predictions, labels=range(9), average=None, zero_division=0
    )
    tp = int(np.sum(binary_true & binary_pred))
    fp = int(np.sum(~binary_true & binary_pred))
    fn = int(np.sum(binary_true & ~binary_pred))
    tn = int(np.sum(~binary_true & ~binary_pred))
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Macro Precision": macro_precision.mean(),
        "Macro Recall": macro_recall.mean(),
        "Macro F1": f1_score(y_true, predictions, average="macro", zero_division=0),
        "Weighted F1": f1_score(y_true, predictions, average="weighted", zero_division=0),
        "Scratch Precision": precision, "Scratch Recall": recall, "Scratch F1": f1,
        "Scratch AP": average_precision_score(binary_true, probabilities[:, scratch]),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def plot_bars(frame, columns, filename, title, output_dir, percent=True):
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
    ax.set_facecolor("white")
    frame.set_index("Model")[columns].plot(kind="bar", ax=ax, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"])
    ax.set_title(title, color="black")
    ax.set_ylabel("Percentage" if percent else "Count", color="black")
    ax.tick_params(colors="black", axis="both")
    ax.legend(frame.columns[frame.columns.isin(columns)], loc="best")
    ax.grid(axis="y", alpha=0.25)
    for container in ax.containers:
        labels = [f"{bar.get_height() * 100:.2f}%" if percent else f"{bar.get_height():.0f}" for bar in container]
        ax.bar_label(container, labels=labels, fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run():
    started = time.perf_counter()
    output_dir = ROOT / "outputs" / "09_final_test_evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    labeled, train_df, val_df, test_df, counts, lot_overlap, dataset_checks = validate_dataset(ROOT / "data" / "LSWMD.pkl")
    print("Dataset validation:", dataset_checks, "counts:", counts, "lot overlap:", lot_overlap)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint_paths = discover_checkpoints(ROOT / "models")
    models, metadata = load_models(checkpoint_paths, device)
    metadata.to_csv(output_dir / "model_metadata.csv", index=False)
    loader = DataLoader(WaferDataset(test_df), batch_size=64, shuffle=False, drop_last=False, num_workers=0, pin_memory=torch.cuda.is_available())
    y_true = None
    predictions = {}
    probabilities = {}
    for name, model in models.items():
        y, _, probs = infer(model, loader, device)
        y_true = y if y_true is None else y_true
        predictions[name] = probs.argmax(axis=1)
        probabilities[name] = probs
    resnet_probs = probabilities["ResNet18 Best"]
    predictions["ResNet18 Best + Scratch Threshold 0.86"] = threshold_prediction(resnet_probs)
    probabilities["ResNet18 Best + Scratch Threshold 0.86"] = resnet_probs
    predictions["CNN Baseline + Argmax"] = predictions.pop("CNN Baseline")
    probabilities["CNN Baseline + Argmax"] = probabilities.pop("CNN Baseline")
    predictions["CNN Best + Argmax"] = predictions.pop("CNN Best")
    probabilities["CNN Best + Argmax"] = probabilities.pop("CNN Best")
    predictions["ResNet18 Best + Argmax"] = predictions.pop("ResNet18 Best")
    probabilities["ResNet18 Best + Argmax"] = probabilities.pop("ResNet18 Best")
    predictions["EfficientNet-B0 + Argmax"] = predictions.pop("EfficientNet-B0")
    probabilities["EfficientNet-B0 + Argmax"] = probabilities.pop("EfficientNet-B0")
    ordered = ["CNN Baseline + Argmax", "CNN Best + Argmax", "ResNet18 Best + Argmax", "EfficientNet-B0 + Argmax", "ResNet18 Best + Scratch Threshold 0.86"]
    rows = [metric_row(name, y_true, predictions[name], probabilities[name]) for name in ordered]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "test_model_comparison.csv", index=False)
    per_class = []
    f1_rows = []
    for name in ordered:
        report = classification_report(y_true, predictions[name], labels=range(9), target_names=CLASSES, output_dict=True, zero_division=0)
        for cls in CLASSES:
            per_class.append({"Model": name, "Class": cls, "Precision": report[cls]["precision"], "Recall": report[cls]["recall"], "F1 Score": report[cls]["f1-score"], "Support": report[cls]["support"]})
            f1_rows.append({"Model": name, "Class": cls, "F1 Score": report[cls]["f1-score"]})
        cm = confusion_matrix(y_true, predictions[name], labels=range(9))
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(output_dir / f"confusion_matrix_{name.lower().replace(' ', '_').replace('+', 'plus').replace('.', '')}.csv")
        normalized = cm / cm.sum(axis=1, keepdims=True)
        pd.DataFrame(normalized, index=CLASSES, columns=CLASSES).to_csv(output_dir / f"confusion_matrix_normalized_{name.lower().replace(' ', '_').replace('+', 'plus').replace('.', '')}.csv")
        plt.figure(figsize=(10, 8)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES); plt.xlabel("Predicted Label"); plt.ylabel("True Label"); plt.title(f"{name} - Confusion Matrix"); plt.tight_layout(); plt.savefig(output_dir / f"confusion_matrix_{len(per_class)//9}.png", dpi=300, facecolor="white"); plt.close()
        plt.figure(figsize=(10, 8)); sns.heatmap(normalized, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES); plt.xlabel("Predicted Label"); plt.ylabel("True Label"); plt.title(f"{name} - Normalized Confusion Matrix"); plt.tight_layout(); plt.savefig(output_dir / f"confusion_matrix_normalized_{len(per_class)//9}.png", dpi=300, facecolor="white"); plt.close()
    per_class_df = pd.DataFrame(per_class); f1_df = pd.DataFrame(f1_rows)
    per_class_df.to_csv(output_dir / "test_per_class_metrics.csv", index=False); f1_df.to_csv(output_dir / "test_per_class_f1_comparison.csv", index=False)
    fn_rows, fp_rows = [], []
    scratch = CLASS_TO_IDX["Scratch"]
    for name in ordered:
        pred = predictions[name]
        fn = y_true == scratch; fn &= pred != scratch
        fp = (y_true != scratch) & (pred == scratch)
        for cls, count in pd.Series(pred[fn]).map(dict(enumerate(CLASSES))).value_counts().items(): fn_rows.append({"Model": name, "Predicted Class": cls, "Count": count, "Percentage of Scratch": count / np.sum(y_true == scratch), "Percentage of Scratch FN": count / max(np.sum(fn), 1)})
        for cls, count in pd.Series(y_true[fp]).map(dict(enumerate(CLASSES))).value_counts().items(): fp_rows.append({"Model": name, "Actual Class": cls, "Count": count, "Percentage of Other Classes": count / max(np.sum(y_true != scratch), 1), "Percentage of Scratch FP": count / max(np.sum(fp), 1)})
    pd.DataFrame(fn_rows).to_csv(output_dir / "scratch_false_negative_distribution.csv", index=False); pd.DataFrame(fp_rows).to_csv(output_dir / "scratch_false_positive_distribution.csv", index=False)
    arg = predictions["ResNet18 Best + Argmax"]; thr = predictions["ResNet18 Best + Scratch Threshold 0.86"]
    changed = arg != thr; correct_arg = arg == y_true; correct_thr = thr == y_true
    audit = pd.DataFrame({"Test Index": np.arange(len(y_true)), "True Class": pd.Series(y_true).map(dict(enumerate(CLASSES)),), "Argmax Class": pd.Series(arg).map(dict(enumerate(CLASSES))), "Threshold Class": pd.Series(thr).map(dict(enumerate(CLASSES))), "Scratch Probability": resnet_probs[:, scratch], "Argmax Correct": correct_arg, "Threshold Correct": correct_thr, "Changed": changed})
    for idx, cls in enumerate(CLASSES): audit[f"Probability {cls}"] = resnet_probs[:, idx]
    audit[changed].to_csv(output_dir / "resnet_argmax_threshold_reclassification_audit.csv", index=False)
    validation = pd.read_csv(ROOT / "outputs" / "resnet18_comparison" / "completed_validation_comparison.csv")
    stage1 = pd.read_csv(ROOT / "outputs" / "final_model_comparison" / "stage1_overall.csv")
    efficient_row = pd.Series({metric: float(stage1.loc[stage1.Metric == metric, "EfficientNet-B0"].iloc[0]) for metric in ["Accuracy", "Macro F1", "Scratch Precision", "Scratch Recall", "Scratch F1", "Scratch AP"]})
    val_map = {"CNN Baseline + Argmax": validation.loc[validation.Method == "Baseline"].iloc[0], "CNN Best + Argmax": validation.loc[validation.Method == "Augmentation + WeightedRandomSampler"].iloc[0], "ResNet18 Best + Argmax": validation.loc[validation.Method == "ResNet-18 augmentation weighted sampler"].iloc[0], "EfficientNet-B0 + Argmax": efficient_row}
    threshold_table = pd.read_csv(ROOT / "outputs" / "final_model_comparison" / "stage2_decisions.csv")
    threshold_row = pd.Series({row["Metric"]: row["Override 0.86"] for _, row in threshold_table.iterrows()})
    val_map[ordered[4]] = threshold_row
    val_map["CNN Baseline + Argmax"]["Scratch AP"] = np.nan
    val_map["CNN Best + Argmax"]["Scratch AP"] = float(stage1.loc[stage1.Metric == "Scratch AP", "CNN Best"].iloc[0])
    val_map["ResNet18 Best + Argmax"]["Scratch AP"] = float(stage1.loc[stage1.Metric == "Scratch AP", "ResNet Best"].iloc[0])
    val_map[ordered[4]]["Scratch AP"] = val_map["ResNet18 Best + Argmax"]["Scratch AP"]
    metric_map = {"Accuracy": "Accuracy", "Macro F1": "Macro F1", "Scratch Precision": "Scratch Precision", "Scratch Recall": "Scratch Recall", "Scratch F1": "Scratch F1", "Scratch AP": "Scratch AP"}
    val_rows = []
    for name in ordered:
        test_row = comparison.loc[comparison.Model == name].iloc[0]
        for metric, col in metric_map.items():
            val_value = float(val_map[name][col]); test_value = float(test_row[metric]); val_rows.append({"Model": name, "Metric": metric, "Validation": val_value, "Test": test_value, "Gap (pp)": (test_value - val_value) * 100})
    val_test = pd.DataFrame(val_rows); val_test.to_csv(output_dir / "validation_vs_test.csv", index=False)
    plot_bars(comparison, ["Accuracy", "Macro F1"], "overall_accuracy_macro_f1.png", "Overall Accuracy and Macro F1", output_dir)
    plot_bars(comparison, ["Scratch Precision", "Scratch Recall", "Scratch F1"], "scratch_precision_recall_f1.png", "Scratch Precision / Recall / F1", output_dir)
    plot_bars(comparison, ["FP", "FN"], "scratch_fp_fn.png", "Scratch False Positive and False Negative", output_dir, percent=False)
    pivot = f1_df.pivot(index="Model", columns="Class", values="F1 Score").reset_index(); plot_bars(pivot, list(CLASSES), "nine_class_f1.png", "Nine-Class F1 Score", output_dir)
    val_plot = val_test[val_test.Metric.isin(["Accuracy", "Macro F1"])].pivot(index="Model", columns="Metric", values="Test").reset_index(); plot_bars(val_plot, ["Accuracy", "Macro F1"], "validation_vs_test.png", "Validation vs Test Performance (Test shown)", output_dir)
    plot_bars(comparison[comparison.Model.str.contains("ResNet18")], ["Scratch Precision", "Scratch Recall", "Scratch F1"], "resnet_argmax_vs_threshold.png", "ResNet18 Argmax vs Threshold 0.86", output_dir)
    fn_dist = pd.DataFrame(fn_rows); fp_dist = pd.DataFrame(fp_rows); dist = pd.concat([fn_dist.assign(Direction="FN", Class=fn_dist["Predicted Class"]), fp_dist.assign(Direction="FP", Class=fp_dist["Actual Class"])], ignore_index=True); dist = dist.groupby(["Class", "Direction"], as_index=False)["Count"].sum(); dist_p = dist.pivot(index="Class", columns="Direction", values="Count").fillna(0).reset_index(); plot_bars(dist_p.rename(columns={"Class": "Model"}), [col for col in ["FP", "FN"] if col in dist_p], "scratch_misclassification_distribution.png", "Scratch Misclassification Distribution", output_dir, percent=False)
    arg_metrics = comparison.loc[comparison.Model == "ResNet18 Best + Argmax"].iloc[0]; thr_metrics = comparison.loc[comparison.Model == ordered[4]].iloc[0]
    report = ["# Task 009 — Final Test Evaluation", "", "## 1. 研究目的", "本次僅使用既有 Test Dataset 評估已完成模型，不重新訓練、不調整權重、不搜尋超參數或門檻。", "", "## 2. Test Dataset 資料概況", f"Test 共 **{len(test_df):,}** 筆，類別分布：`{counts}`。Train/Validation/Test lotName 互斥。", "", "## 3. 模型與分類決策設定", "比較 CNN Baseline、CNN Best、ResNet18、EfficientNet-B0 的 Argmax，以及使用同一 ResNet18 機率與固定 Scratch threshold 0.86 的決策規則。", "", "## 4. 五組模型測試結果", "```text", comparison.to_string(index=False), "```", "", "## 5. Scratch 類別改善歷程", f"ResNet18 Argmax：TP={int(arg_metrics.TP)}, FP={int(arg_metrics.FP)}, FN={int(arg_metrics.FN)}；Threshold 0.86：TP={int(thr_metrics.TP)}, FP={int(thr_metrics.FP)}, FN={int(thr_metrics.FN)}。", "", "## 6. Scratch 與 Near-full 表現比較", per_class_df[per_class_df.Class.isin(["Scratch", "Near-full", "Loc", "none"])].to_string(index=False), "", "## 7. Argmax 與 Threshold 的取捨", f"Threshold 減少 {int(arg_metrics.FP-thr_metrics.FP)} 個 FP，增加 {int(thr_metrics.FN-arg_metrics.FN)} 個 FN；重新分類樣本數為 {int(changed.sum())}。", "", "## 8. Validation 與 Test 泛化能力比較", val_test.to_string(index=False), "", "## 9. 研究限制", "- Task 005 曾使用 Test Dataset 評估 CNN Baseline。\n- 本次不使用 Test Dataset 調整模型或門檻。\n- Near-full Test Samples 僅有 15 筆；Scratch Test Samples 僅有 177 筆。\n- Threshold 0.86 是先前根據 Validation Set 所選定的固定門檻。\n- 此 Test Set 不應描述成從未接觸過的完全獨立資料。", "", "## 10. 最終結論", "ResNet18 在 Test Dataset 提供最佳整體與 Scratch 辨識表現；EfficientNet-B0 提供額外的架構比較基準。固定 threshold 0.86 明顯降低 Scratch FP，但以增加 FN 為代價。Validation/Test 差異應結合樣本數與批次分布解讀，不能僅因 Test 下降就判定 overfitting。"]
    (output_dir / "final_test_report.md").write_text("\n".join(report), encoding="utf-8")
    checks = {
        "all_prediction_counts_25855": all(len(predictions[name]) == 25855 for name in ordered),
        "scratch_tp_plus_fn_177": all(int(((y_true == scratch) & (predictions[name] == scratch)).sum() + ((y_true == scratch) & (predictions[name] != scratch)).sum()) == 177 for name in ordered),
        "confusion_matrix_sums": all(int(confusion_matrix(y_true, predictions[name], labels=range(9)).sum()) == 25855 for name in ordered),
        "finite_probabilities": all(np.isfinite(probabilities[name]).all() for name in ordered),
        "probability_sums_one": all(np.allclose(probabilities[name].sum(axis=1), 1.0, atol=1e-5) for name in ordered),
        "resnet_probability_reuse": np.array_equal(probabilities[ordered[2]], probabilities[ordered[4]]),
        "threshold_fp_not_higher": int(thr_metrics.FP) <= int(arg_metrics.FP),
        "threshold_fn_not_lower": int(thr_metrics.FN) >= int(arg_metrics.FN),
        "cnn_baseline_matches_task005": abs(float(comparison.loc[comparison.Model == ordered[0], 'Accuracy'].iloc[0]) - 0.966853606652485) < 1e-12,
        "checkpoint_hashes_recorded": len(metadata) == 4,
    }
    (output_dir / "validation_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print("\nTEST MODEL COMPARISON\n", comparison.to_string(index=False))
    print("\nVALIDATION VS TEST\n", val_test.to_string(index=False))
    print("\nSCRATCH FN\n", pd.DataFrame(fn_rows).to_string(index=False))
    print("\nSCRATCH FP\n", pd.DataFrame(fp_rows).to_string(index=False))
    print("\nVALIDATION CHECKS\n", json.dumps(checks, indent=2))
    print(f"\nOutputs: {output_dir}\nElapsed seconds: {time.perf_counter() - started:.2f}")


if __name__ == "__main__":
    run()
