# 植物病蟲害辨識

Android 離線植物葉片分類與野外觀測紀錄 App。使用 CameraX 取得影像，透過 LiteRT 執行自訓練模型，提供植物健康狀態與病蟲害分類候選。

## 功能

- **首頁** 查看功能說明，開啟相機或照片辨識。
- **植物辨識** 即時分析相機中央綠框內的影像，約每 600 毫秒更新一次結果。也可選取照片，查看前三個分類候選與分數。
- **野外紀錄** 手動新增、編輯及搜尋觀測紀錄，加入照片並匯出 CSV。CSV 不包含照片檔案。

相機綠框代表模型實際分析的範圍。模型輸出整張分析影像的類別分數，無法標出個別病斑或昆蟲的位置。辨識結果需由使用者確認。

## 模型與資料

資料集來源為 Kaggle 的 [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset/data)，由 vipoooool 分享。下載與使用前請查看資料集頁面的授權及使用條件。

GitHub 儲存庫不包含大型原始 `archive.zip`。若要重新訓練，請從 Kaggle 下載資料集，放到 `plant-diseases-and-pests-main/archive.zip`，或用 `--archive` 指定位置。App 已包含可離線推論的模型，執行辨識時不需下載資料集。

模型使用 `plant-diseases-and-pests-main/archive.zip` 中的植物影像。資料包含 38 個影像類別，涵蓋健康葉片及多種病蟲害。

| 項目 | 已植入版本 |
| --- | --- |
| 訓練影像 | 4,560 張 |
| 驗證影像 | 1,140 張 |
| 訓練輪數 | 24 |
| 資料集內 TFLite 驗證準確率 | 91.58% |
| 模型架構 | ImageNet 預訓練 MobileNetV2（alpha 0.75），固定骨幹並訓練分類層 |
| 模型輸入 | 96 × 96 RGB |
| 訓練權重 | `training-output/plant_transfer/plant.keras` |
| App 模型 | `app/src/main/assets/plant_classifier.tflite` |
| 類別順序 | `app/src/main/assets/plant_labels.txt` |
| 驗證指標 | `app/src/main/assets/metrics.json` |

新版在與舊版相同的抽樣驗證集上，TFLite 準確率為 91.58%，舊版 Keras 模型為 56.32%。新版使用 float16 權重。這些數字僅代表資料集內結果。

訓練程式從壓縮檔的 train 與 valid 資料夾抽樣，依檔名來源識別碼在各分割內去除重複增強影像。驗證資料仍可能與訓練資料有相似來源。實地照片的光線、背景與拍攝角度也可能影響結果。分數不可直接當成診斷可靠度，建議使用獨立拍攝的照片評估各類別表現。

## 重新訓練與植入

在專案根目錄使用 Python 3.10 建立環境。以下為 Windows PowerShell 範例。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r tools/model_pipeline/requirements.txt
.\.venv\Scripts\python.exe tools/model_pipeline/train_plant_transfer.py --samples 120 --epochs 40 --install
```

`--samples` 設定每類最多使用的訓練影像數。若資料集放在其他位置，可加上 `--archive "資料集路徑/archive.zip"`。

首次訓練需連線下載 MobileNetV2 的 ImageNet 權重。程式先訓練並儲存 Keras 模型，再轉為 TFLite，逐張驗證轉檔後的模型。`--install` 僅在驗證準確率高於設定的基準時更新 App assets。預設基準為舊版 56.32%，變更資料分割或抽樣數時請重新建立可比較的基準。移除此參數可先檢查輸出。更新後請重新執行 App。
