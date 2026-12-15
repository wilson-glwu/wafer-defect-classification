# AGENTS.md

## 1. Project Overview

本專案為基於 PyTorch 的半導體晶圓瑕疵分類專案（Semiconductor Wafer Defect Classification）。

使用 WM-811K Wafer Map Dataset，建立完整的深度學習開發流程，包含資料探索、資料前處理、CNN、GPU 訓練、模型評估、類別不平衡改善、Transfer Learning、Explainable AI 及模型部署。

本專案同時作為 AI 工程師的學習紀錄與 GitHub 作品集。

## 2. Development Environment

- OS：Windows
- IDE：VS Code
- Terminal：PowerShell
- Python Environment：專案根目錄下的 `.venv`
- Deep Learning Framework：PyTorch
- GPU：NVIDIA GeForce RTX 5060，8 GB VRAM
- GPU Acceleration：CUDA
- Version Control：Git
- Dataset：WM-811K
- Dataset Path：`data/LSWMD.pkl`

所有套件安裝、程式執行及測試應優先使用專案內的 `.venv`。

不得未經使用者同意任意升級 Python、PyTorch、CUDA 或其他套件。

## 3. Project Structure

- `data/`：原始資料及本地資料集。
- `notebooks/`：學習紀錄、探索性分析及模型實驗。
- `src/`：可重複使用的 Python 模組。
- `models/`：模型權重及 Checkpoint。
- `tests/`：單元測試與整合測試。
- `outputs/`：訓練紀錄、評估結果及視覺化圖片。
- `docs/`：技術文件及實驗說明。
- `README.md`：專案介紹。
- `requirements.txt`：套件依賴。
- `AGENTS.md`：AI Agent 開發規範。

以上為預期架構，執行任務前應先確認實際檔案結構。

## 4. Development Roadmap

| Task | Description |
|---|---|
| Task 000 | Environment Setup & Git |
| Task 001 | Exploratory Data Analysis |
| Task 002 | Dataset & DataLoader |
| Task 003 | Baseline CNN Architecture |
| Task 004 | GPU Model Training |
| Task 005 | Model Evaluation |
| Task 006 | Class Imbalance Improvement |
| Task 007 | ResNet & Transfer Learning |
| Task 008 | Grad-CAM & Explainable AI |
| Task 009 | Model Deployment |

每次只處理使用者指定的 Task，不得擅自進入下一個階段。

實際完成狀態應以程式碼、測試及使用者確認結果為準。

## 5. Dataset Specifications

WM-811K Dataset 預期包含：

- 原始資料：811,457 筆。
- 有標籤資料：172,950 筆。
- 分類數量：9 類。
- 原始資料存在嚴重類別不平衡。

原始 Wafer Map 數值定義：

- 0：晶圓外部或無效區域。
- 1：正常 Die。
- 2：異常 Die。

固定 Label Encoding：

| Label ID | Failure Type |
|---:|---|
| 0 | Center |
| 1 | Donut |
| 2 | Edge-Loc |
| 3 | Edge-Ring |
| 4 | Loc |
| 5 | Random |
| 6 | Scratch |
| 7 | Near-full |
| 8 | none |

不得任意調整 Label Encoding 順序。

## 6. Data Processing Rules

- 保留 CompatibleUnpickler 及 latin1 encoding 的相容性處理。
- 僅讀取可信任來源的 Pickle 資料。
- 排除未標記的資料，不得將未標記資料視為 none。
- 使用 lotName 進行 Group Split，避免 Data Leakage。
- Train / Validation / Test 目標比例約為 70% / 15% / 15%。
- Random Seed 預設為 42。
- 不得在 Train、Validation、Test 之間出現相同 Lot。
- 不得使用 Test Dataset 進行模型選擇或超參數調整。
- 重構時應維持原有資料切割及類別分布。

Baseline 前處理設定：

- Input Size：64 × 64。
- Input Channels：2。
- Channel 0：Valid Die Mask。
- Channel 1：Defect Die Mask。
- Resize：Nearest Neighbor。
- 保留原始長寬比例。
- 使用 Zero Padding。
- Image dtype：torch.float32。
- Label dtype：torch.long。
- 使用 Lazy Preprocessing。
- Batch Size：64。
- num_workers：0，作為 Windows 初始設定。
- Training DataLoader 使用 shuffle。
- Validation 及 Test DataLoader 不使用 shuffle。

## 7. Model Training Rules

Baseline Model：WaferCNN。

初始實驗設定：

- Optimizer：Adam。
- Learning Rate：0.001。
- Epochs：10。
- Loss Function：CrossEntropyLoss。
- Dropout：0.3。
- Number of Classes：9。
- Random Seed：42。

以上為 Baseline 預設值，不代表最佳超參數。

- CrossEntropyLoss 必須直接接收 Logits，不得預先使用 Softmax。
- 訓練時使用 model.train()。
- 驗證及推論時使用 model.eval()。
- 驗證時不得更新模型權重。
- 第一版 Baseline 不使用 Class Weight、Oversampling 或其他類別平衡方法。
- 後續改善方法應與 Baseline 進行公平比較。
- 每個 Epoch 應保留 Loss、Accuracy、Validation Macro F1 及訓練時間。
- 儲存模型時應包含必要的模型設定、Label Encoding 及實驗資訊。
- 模型選擇預設依據 Validation Loss，並記錄 Macro F1。
- 未經使用者同意不得啟動耗時的正式模型訓練。

## 8. Evaluation Rules

不得只使用 Accuracy 判斷模型品質。

模型評估應包含：

- Accuracy。
- Precision。
- Recall。
- F1-score。
- Macro F1。
- Weighted F1。
- Confusion Matrix。
- Per-class Performance。
- Learning Curve。

應特別注意少數類別的辨識能力，以及類別樣本數不足造成的統計不確定性。

## 9. Coding Standards

- 優先使用清楚、容易理解及維護的 Python 程式碼。
- 遵循 PEP 8 命名及排版規範。
- 函式應具備明確且單一的責任。
- 避免不必要的複雜架構及過度工程化。
- 可重複使用的程式碼應逐步封裝至 src。
- Notebook 主要用於教學、實驗及結果分析。
- 不得任意覆蓋使用者已完成的程式碼。
- 重構前先閱讀相關檔案，確認現有實作。
- 保留既有學習 Notebook。
- 重要函式應提供適當的 Docstring。
- 避免在模組 Import 時直接讀取大型資料或啟動訓練。
- 不得在可重複使用的模組中寫死本機絕對路徑。

## 10. Testing Requirements

使用 pytest 進行測試。

依照任務範圍驗證：

- Label Cleaning。
- Label Encoding。
- Preprocessing Shape。
- Tensor dtype。
- Mask Logic。
- Dataset Indexing。
- DataLoader Batch Shape。
- Group Split Data Leakage。
- Model Forward Propagation。
- GPU Compatibility。
- Loss Calculation。
- Backpropagation。
- Model Weight Update。
- Checkpoint Save & Load。

一般單元測試應優先使用小型模擬資料，避免每次執行 pytest 都載入完整 WM-811K。

完整資料集及 GPU 測試應與一般單元測試適當區分。

不得將未執行的測試標示為通過。

## 11. Git & Data Security

不得將以下內容加入 Git：

- `.venv/`
- 大型原始資料集。
- `.pkl` 資料檔。
- 模型權重及大型 Checkpoint。
- 暫存檔案及 Cache。
- API Key、Token 或其他機密資訊。
- 不必要的大型實驗輸出。

執行 Git Commit、Push、Reset、刪除檔案或其他可能造成資料遺失的操作前，必須取得使用者同意。

不得擅自修改既有 Git 歷史。

## 12. AI Agent Collaboration Rules

使用者具備統計學碩士背景，正在學習 PyTorch 並培養 AI 工程實作能力。

AI Agent 的角色為軟體工程協作者，而非單純代寫所有程式。

可以協助：

- 程式碼模組化。
- 重構。
- 單元測試。
- Debugging。
- 環境問題排查。
- 重複性程式碼。
- 技術文件整理。

針對核心深度學習概念，應保留使用者理解與實作的機會，包括：

- CNN Architecture。
- Loss Function。
- Gradient Descent。
- Backpropagation。
- Optimizer。
- Training Loop。
- Model Evaluation。
- Statistical Analysis。
- Experiment Design。

不得未經同意一次完成所有後續 Task。

## 13. Task Execution Workflow

每次執行任務時：

1. 閱讀 AGENTS.md 及相關程式碼。
2. 確認目前專案狀態。
3. 確認任務範圍。
4. 進行必要的最小修改。
5. 執行相關測試。
6. 驗證實際輸出。
7. 回報新增及修改的檔案。
8. 說明設計原因、問題及限制。
9. 提供使用者可自行執行的驗證方式。
10. 提供下一階段的操作入口。

不得將推測結果描述為實際執行結果。

## 14. Communication Requirements

- 使用繁體中文回覆。
- 保留必要的英文技術術語。
- 說明程式碼背後的設計原因。
- 提供安裝、啟動、環境設定或測試指令時，必須同時提供預期成功輸出及明確成功判定標準。
- 遇到錯誤時，應說明可能原因、排查方式及修正步驟。
- 完成任務後，應明確區分已完成、尚未完成及未驗證項目。
- 對於未經使用者指定的設計決策，應說明採用原因及可能限制。