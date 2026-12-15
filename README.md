# Semiconductor Wafer Defect Classification with PyTorch

以 **PyTorch 與 WM-811K** 建立半導體晶圓瑕疵分類流程，從資料探索、GPU 訓練到少數類別改善。專案同時關注瑕疵分類表現與產線判定取捨：把缺陷判成正常的漏判，和把正常晶圓判成缺陷的誤報。

**研究紀錄：2026/12/15｜Git 里程碑：`f049911`｜Task 000–006 已完成**

## 開發流程與進度

| Task | 進度 | 內容 |
| --- | --- | --- |
| 000 | 完成 | 建置 Windows、VS Code、專案 `.venv`、PyTorch/CUDA 與 Git 開發環境。 |
| [001](./notebooks/01_data_exploration.ipynb) | 完成 | 探索晶圓圖、標籤、尺寸與類別分布，確認類別不平衡。 |
| [002](./notebooks/02_dataset_dataloader.ipynb) | 完成 | 清理與編碼標籤，以 Lot 分割資料，建立 Dataset 與 DataLoader。 |
| [003](./notebooks/03_cnn_model.ipynb) | 完成 | 建立雙通道 WaferCNN，輸出九類 logits。 |
| [004](./notebooks/04_model_training.ipynb) | 完成 | 在 CUDA 上訓練未加權 Baseline，記錄 Learning Curve 並保存最佳 checkpoint。 |
| [005](./notebooks/05_model_evaluation.ipynb) | 完成 | 使用 Accuracy、Precision、Recall、Macro／Weighted F1、Classification Report 與 Confusion Matrix 分析表現。 |
| [006](./notebooks/06_class_imbalance.ipynb) | 完成 | 實驗損失加權、加權採樣、Focal Loss、資料增強與組合方法；006.6 彙整九組 Validation 結果。 |
| 007–009 | 待執行 | ResNet／Transfer Learning、Grad-CAM 可解釋性、模型推論與部署。 |

## 資料與模型

- **[WM-811K Wafer Map Dataset](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)**：811,457 筆原始晶圓圖，其中 172,950 筆有標籤。固定類別順序為 Center、Donut、Edge-Loc、Edge-Ring、Loc、Random、Scratch、Near-full、none。未標記資料排除，不視為 `none`。
- **前處理**：原始值 0 為無效區域、1 為正常 Die、2 為瑕疵 Die。轉成 Valid Mask（值為 1 或 2）與 Defect Mask（值為 2），以最近鄰縮放保留長寬比，再補零至 64 × 64。
- **Lot-based Split**：以 `lotName` 分組，Train／Validation／Test 目標約 70%／15%／15%，Seed=42。相同 Lot 不跨集合，Test 不用於調參或模型選擇。
- **Dataset／DataLoader**：按索引延遲前處理，回傳 `float32` 雙通道影像與 `long` 標籤；Batch Size=64、`num_workers=0`。原始訓練 Loader 打亂順序，Validation／Test 不打亂。
- **WaferCNN**：兩組 Conv2d（2→16→32）、ReLU 與 2×2 MaxPool；展平後接 128 單元全連接層、ReLU、Dropout=0.3，再輸出九類 logits。CrossEntropyLoss 直接接 logits，不先套 Softmax。
- **GPU 訓練**：NVIDIA GeForce RTX 5060（8 GB）搭配 CUDA；Adam、LR=0.001、10 epochs。每組記錄 Loss、Accuracy、Validation Macro F1 與耗時，以最低未加權 Validation CE 選出最佳 checkpoint，再重新載入評估。

**技術棧**：Python、PyTorch、CUDA、NumPy、Pandas、Scikit-learn、Matplotlib、Jupyter Notebook。

## 類別不平衡實驗

| 方法 | 作用 |
| --- | --- |
| Weighted CE | 以逆類別頻率權重放大少數類別的損失，用原始抽樣；本比較對應 Alpha=1。 |
| Sqrt Weighted CE | 對 Weighted CE 權重開平方（Alpha=0.5），減弱權重差距。 |
| WeightedRandomSampler | 依類別頻數的負次方設定逐樣本權重，有放回抽樣；維持每個 epoch 抽樣總數，使用一般 CE。 |
| Focal Loss | 以 `(1 - p_t)^gamma` 降低容易分類樣本的貢獻；Gamma=2，不加類別權重，Gamma=0 回到一般 CE。 |
| Data Augmentation | 僅在訓練時對八種缺陷類別即時隨機旋轉 0°／90°／180°／270°、水平與垂直翻轉；雙 Mask 同步，`none` 不變，抽樣分布不變。 |
| 006.5.1 Augmentation + Sqrt Weighted CE | 疊加增強與 Alpha=0.5 的 CE 權重，不改抽樣分布。 |
| 006.5.2 Augmentation + Focal Loss | 疊加增強與 Gamma=2 的 Focal Loss，不加權也不改抽樣。 |
| 006.5.3 Augmentation + WeightedRandomSampler | 疊加增強與 Sampling Alpha=0.5 的加權抽樣；使用一般 CE，維持每個 epoch 抽樣總數。 |

Validation／Test 不增強、不加權抽樣。下列比較使用同一份 Validation split；不是 Test 成績。

## 006.6｜九組模型 Validation 比較

來源：`outputs/combined_methods/nine_model_validation_comparison.csv`。表格比率以 0–1 表示並四捨五入至四位小數，計數與 epoch 保留整數。Defect 指任一非 `none` 類別；即使預測的缺陷類型錯誤，仍計為檢出缺陷。

| Method | Validation Loss | Accuracy | Macro F1 | Scratch Recall | Scratch Precision | Scratch F1 | none Recall | Best Epoch | Scratch TP | Scratch FP | Scratch FN | Defect Recall | Defect Precision | Defect Miss Rate | False Positive Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.1162 | 0.9678 | 0.7588 | 0.0414 | 0.4615 | 0.0759 | 0.9923 | 6 | 6 | 7 | 139 | 0.8936 | 0.9524 | 0.1064 | 0.0077 |
| Weighted CE | 0.2389 | 0.9309 | 0.7658 | 0.4897 | 0.1207 | 0.1937 | 0.9435 | 9 | 71 | 517 | 74 | 0.9465 | 0.7433 | 0.0535 | 0.0565 |
| Sqrt Weighted CE | 0.1283 | 0.9628 | 0.7783 | 0.2138 | 0.2199 | 0.2168 | 0.9864 | 5 | 31 | 110 | 114 | 0.9039 | 0.9199 | 0.0961 | 0.0136 |
| WeightedRandomSampler | 0.2121 | 0.9532 | 0.7729 | 0.2759 | 0.1471 | 0.1918 | 0.9743 | 5 | 40 | 232 | 105 | 0.9058 | 0.8591 | 0.0942 | 0.0257 |
| Focal Loss | 0.1208 | 0.9657 | 0.7707 | 0.0414 | 0.3158 | 0.0732 | 0.9956 | 9 | 6 | 13 | 139 | 0.8562 | 0.9709 | 0.1438 | 0.0044 |
| Augmentation | 0.1296 | 0.9637 | 0.7396 | 0.0552 | 0.5333 | 0.1000 | 0.9976 | 9 | 8 | 7 | 137 | 0.8352 | 0.9835 | 0.1648 | 0.0024 |
| Augmentation + Sqrt Weighted CE | 0.1134 | 0.9662 | 0.7819 | 0.1172 | 0.6296 | 0.1977 | 0.9925 | 10 | 17 | 10 | 128 | 0.8762 | 0.9531 | 0.1238 | 0.0075 |
| Augmentation + Focal Loss | 0.1333 | 0.9622 | 0.7593 | 0.0483 | 0.5000 | 0.0881 | 0.9981 | 10 | 7 | 7 | 138 | 0.8165 | 0.9865 | 0.1835 | 0.0019 |
| Augmentation + WeightedRandomSampler | 0.1131 | 0.9680 | 0.8035 | 0.2207 | 0.5333 | 0.3122 | 0.9941 | 7 | 32 | 28 | 113 | 0.8754 | 0.9623 | 0.1246 | 0.0059 |

## 視覺化比較

![Validation Macro F1](./docs/figures/macro_f1.png)

![Scratch validation scores](./docs/figures/scratch_scores.png)

![Scratch validation counts](./docs/figures/scratch_counts.png)

![Defect detection trade-off on validation](./docs/figures/defect_recall_fpr.png)

## 研究結論與下一步

**目前最佳綜合模型：006.5.3 Augmentation + WeightedRandomSampler（Sampling Alpha=0.5，Best Epoch=7）。** 在九組 Validation 模型中，它的 Macro F1 與 Scratch F1 最高，且 Validation Loss 最低；「最佳」指這組比較下的綜合表現，不代表所有指標都領先。

- **相較 Baseline**：Macro F1 由 **75.88% → 80.35%**（+4.48 個百分點），Scratch F1 由 **7.59% → 31.22%**，Scratch Recall 由 **4.14% → 22.07%**；Scratch TP 從 6 增至 32，FP 也從 7 增至 28。
- **產線取捨**：整體 FPR 由 **0.77% 降至 0.59%**，但整體缺陷漏判率由 **10.64% 升至 12.46%**（+1.82 個百分點）。Scratch 改善不等於整體漏判減少；若漏判成本較高，應把最低 Defect Recall 或最高可容忍漏判率納入模型選擇。
- **Task 007｜ResNet 與 Transfer Learning**：沿用 Lot split 與 Validation 評估口徑，以最佳 CNN 作對照，檢驗 ResNet 的雙通道輸入適配、預訓練與隨機初始化的差異。比較 Macro F1、Scratch Precision／Recall、整體漏判率與 FPR，並用多 seed 或按 Lot 重抽樣評估少數類別指標的變異。待方案選定後再做獨立 Test 評估。
