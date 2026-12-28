# Task 009 — Final Test Evaluation

## 1. 研究目的
本次僅使用既有 Test Dataset 評估已完成模型，不重新訓練、不調整權重、不搜尋超參數或門檻。

## 2. Test Dataset 資料概況
Test 共 **25,855** 筆，類別分布：`{'Center': 603, 'Donut': 83, 'Edge-Loc': 772, 'Edge-Ring': 1432, 'Loc': 576, 'Random': 131, 'Scratch': 177, 'Near-full': 15, 'none': 22066}`。Train/Validation/Test lotName 互斥。

## 3. 模型與分類決策設定
比較 CNN Baseline、CNN Best、ResNet18、EfficientNet-B0 的 Argmax，以及使用同一 ResNet18 機率與固定 Scratch threshold 0.86 的決策規則。

## 4. 五組模型測試結果
```text
                                 Model  Accuracy  Macro Precision  Macro Recall  Macro F1  Weighted F1  Scratch Precision  Scratch Recall  Scratch F1  Scratch AP  TP  FP  FN    TN
                 CNN Baseline + Argmax  0.966854         0.834893      0.731441  0.753823     0.964070           0.565217        0.073446    0.130000    0.251048  13  10 164 25668
                     CNN Best + Argmax  0.969136         0.823021      0.805116  0.803101     0.967330           0.678161        0.333333    0.446970    0.433853  59  28 118 25650
                ResNet18 Best + Argmax  0.977296         0.876968      0.879768  0.877199     0.976981           0.746032        0.796610    0.770492    0.853716 141  48  36 25630
              EfficientNet-B0 + Argmax  0.972733         0.858307      0.877504  0.863340     0.972223           0.586207        0.768362    0.665037    0.765606 136  96  41 25582
ResNet18 Best + Scratch Threshold 0.86  0.977064         0.888110      0.864577  0.873585     0.976560           0.877863        0.649718    0.746753    0.853716 115  16  62 25662
```

## 5. Scratch 類別改善歷程
ResNet18 Argmax：TP=141, FP=48, FN=36；Threshold 0.86：TP=115, FP=16, FN=62。

## 6. Scratch 與 Near-full 表現比較
                                 Model     Class  Precision   Recall  F1 Score  Support
                 CNN Baseline + Argmax       Loc   0.712621 0.637153  0.672777    576.0
                 CNN Baseline + Argmax   Scratch   0.565217 0.073446  0.130000    177.0
                 CNN Baseline + Argmax Near-full   1.000000 0.533333  0.695652     15.0
                 CNN Baseline + Argmax      none   0.982996 0.990302  0.986635  22066.0
                     CNN Best + Argmax       Loc   0.775599 0.618056  0.687923    576.0
                     CNN Best + Argmax   Scratch   0.678161 0.333333  0.446970    177.0
                     CNN Best + Argmax Near-full   0.590909 0.866667  0.702703     15.0
                     CNN Best + Argmax      none   0.981141 0.992568  0.986821  22066.0
                ResNet18 Best + Argmax       Loc   0.852000 0.739583  0.791822    576.0
                ResNet18 Best + Argmax   Scratch   0.746032 0.796610  0.770492    177.0
                ResNet18 Best + Argmax Near-full   0.866667 0.866667  0.866667     15.0
                ResNet18 Best + Argmax      none   0.989329 0.991616  0.990471  22066.0
              EfficientNet-B0 + Argmax       Loc   0.875878 0.649306  0.745763    576.0
              EfficientNet-B0 + Argmax   Scratch   0.586207 0.768362  0.665037    177.0
              EfficientNet-B0 + Argmax Near-full   0.833333 1.000000  0.909091     15.0
              EfficientNet-B0 + Argmax      none   0.984393 0.991843  0.988104  22066.0
ResNet18 Best + Scratch Threshold 0.86       Loc   0.828516 0.746528  0.785388    576.0
ResNet18 Best + Scratch Threshold 0.86   Scratch   0.877863 0.649718  0.746753    177.0
ResNet18 Best + Scratch Threshold 0.86 Near-full   0.866667 0.866667  0.866667     15.0
ResNet18 Best + Scratch Threshold 0.86      none   0.988800 0.992251  0.990522  22066.0

## 7. Argmax 與 Threshold 的取捨
Threshold 減少 32 個 FP，增加 26 個 FN；重新分類樣本數為 58。

## 8. Validation 與 Test 泛化能力比較
                                 Model            Metric  Validation     Test  Gap (pp)
                 CNN Baseline + Argmax          Accuracy    0.967798 0.966854 -0.094391
                 CNN Baseline + Argmax          Macro F1    0.758789 0.753823 -0.496599
                 CNN Baseline + Argmax Scratch Precision    0.461538 0.565217 10.367893
                 CNN Baseline + Argmax    Scratch Recall    0.041379 0.073446  3.206702
                 CNN Baseline + Argmax        Scratch F1    0.075949 0.130000  5.405063
                 CNN Baseline + Argmax        Scratch AP         NaN 0.251048       NaN
                     CNN Best + Argmax          Accuracy    0.967989 0.969136  0.114659
                     CNN Best + Argmax          Macro F1    0.803545 0.803101 -0.044373
                     CNN Best + Argmax Scratch Precision    0.533333 0.678161 14.482759
                     CNN Best + Argmax    Scratch Recall    0.220690 0.333333 11.264368
                     CNN Best + Argmax        Scratch F1    0.312195 0.446970 13.477458
                     CNN Best + Argmax        Scratch AP    0.352691 0.433853  8.116252
                ResNet18 Best + Argmax          Accuracy    0.975417 0.977296  0.187909
                ResNet18 Best + Argmax          Macro F1    0.873720 0.877199  0.347942
                ResNet18 Best + Argmax Scratch Precision    0.656627 0.746032  8.940524
                ResNet18 Best + Argmax    Scratch Recall    0.751724 0.796610  4.488603
                ResNet18 Best + Argmax        Scratch F1    0.700965 0.770492  6.952717
                ResNet18 Best + Argmax        Scratch AP    0.814329 0.853716  3.938746
              EfficientNet-B0 + Argmax          Accuracy    0.970899 0.972733  0.183348
              EfficientNet-B0 + Argmax          Macro F1    0.842987 0.863340  2.035328
              EfficientNet-B0 + Argmax Scratch Precision    0.520202 0.586207  6.600488
              EfficientNet-B0 + Argmax    Scratch Recall    0.710345 0.768362  5.801675
              EfficientNet-B0 + Argmax        Scratch F1    0.600583 0.665037  6.445358
              EfficientNet-B0 + Argmax        Scratch AP    0.714293 0.765606  5.131334
ResNet18 Best + Scratch Threshold 0.86          Accuracy    0.976260 0.977064  0.080463
ResNet18 Best + Scratch Threshold 0.86          Macro F1    0.879027 0.873585 -0.544258
ResNet18 Best + Scratch Threshold 0.86 Scratch Precision    0.871560 0.877863  0.630296
ResNet18 Best + Scratch Threshold 0.86    Scratch Recall    0.655172 0.649718 -0.545490
ResNet18 Best + Scratch Threshold 0.86        Scratch F1    0.748031 0.746753 -0.127825
ResNet18 Best + Scratch Threshold 0.86        Scratch AP    0.814329 0.853716  3.938746

## 9. 研究限制
- Task 005 曾使用 Test Dataset 評估 CNN Baseline。
- 本次不使用 Test Dataset 調整模型或門檻。
- Near-full Test Samples 僅有 15 筆；Scratch Test Samples 僅有 177 筆。
- Threshold 0.86 是先前根據 Validation Set 所選定的固定門檻。
- 此 Test Set 不應描述成從未接觸過的完全獨立資料。

## 10. 最終結論
ResNet18 在 Test Dataset 提供最佳整體與 Scratch 辨識表現；EfficientNet-B0 提供額外的架構比較基準。固定 threshold 0.86 明顯降低 Scratch FP，但以增加 FN 為代價。Validation/Test 差異應結合樣本數與批次分布解讀，不能僅因 Test 下降就判定 overfitting。