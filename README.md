# 用單眼深度估計填補攝影測量破洞

NYCU GenAI 期末專題（小組 4）。用 Metashape 有值的像素替 Marigold 的相對深度定出尺度，再用 Marigold 補上 Metashape 算不出深度的破洞，最後以 ETH3D 的雷射真值評估。

## 資料

ETH3D High-res multi-view, Training set：<https://www.eth3d.net/datasets>
場景：`kicker`（31 張）、`pipes`（14 張）、`delivery_area`（44 張），皆為室內。

每個場景下載：

- `<scene>_dslr_jpg.7z`：**原始（distorted）照片**，6048 × 4032
- `<scene>_dslr_depth.7z`：雷射深度

> ⚠ 雷射深度 `ground_truth_depth/dslr_images/*.JPG` 不是圖片，是 raw float32（6048 × 4032，單位公尺，`inf` = 沒有值），對應的是**原始照片**，不是 undistorted 照片（6220 × 4141，尺寸對不上）。所以 Metashape 與各模型都用原始照片。
>
> 雷射深度是點雲投影，原尺寸只有約 10% 的像素有值；用 4 × 4 區塊取有效值中位數縮小到 1512 × 1008 後約 74%。不要用最近鄰縮小雷射深度。

資料不放進 GitHub（見 `.gitignore`），放在共用雲端硬碟的 `final_data/`：

```
final_data/
  images/<scene>/<name>.jpg              1512×1008 原始照片（畫圖用）
  laser/<scene>/<name>.npy               雷射真值，公尺
  metashape/<scene>/<name>.npy           Metashape MVS 深度圖，公尺（主實驗的破洞來源）
  mesh/<scene>/<name>.npy                Metashape mesh 渲染深度，公尺（baseline：Metashape 自己補洞）
  pred/<method>/<scene>/<name>.npy       模型原始輸出（marigold / dpt / midas / marigold_s10_e1 …）
  timing.csv                             scene,name,method,setting,ms,gpu
```

所有 `.npy`：float32、1512 × 1008、檔名與 ETH3D 照片同名（不含副檔名）、沒有值一律 NaN（不要用 0）。DPT、MiDaS 保留原始視差輸出，對齊時會自動轉換。

## 程式

| 檔案 | 用途 | 負責 |
|---|---|---|
| `metashape_export_depth.py` | 在 Metashape Pro 裡執行，匯出 MVS 深度圖 TIFF 與 scale.txt | 陳耀慶 |
| `convert_metashape.py` | Metashape TIFF → `metashape/`（MVS，主實驗）或 `mesh/`（mesh 深度，baseline） | 陳冠竹 |
| `prepare_laser.py` | ETH3D 雷射深度 → `laser/*.npy`；加 `--images` 一起輸出縮小的照片 | 陳耀慶 |
| `align.py` | 全域對齊、填補；局部對齊待補（`align_` 開頭的函式會自動被評估） | 李奕蓂 |
| `check_deliverables.py` | 檢查交付檔：檔名對應、尺寸、NaN、單位 | 陳冠竹 |
| `interp_baseline.py` | 傳統內插 baseline（最近鄰、線性） | 陳冠竹 |
| `metrics.py` | AbsRel、δ₁、RMSE | 陳冠竹 |
| `run_eval.py` | 重現檢查 + 主實驗，輸出 `results/*.csv` | 陳冠竹 |
| `visualize.py` | E5 並排圖、E4 長條圖、E1 表格 | 陳冠竹 |
| `make_fake_data.py` | 產生假資料測試流程（不進報告） | — |

## 執行

```bash
pip install -r requirements.txt

# 雷射真值
python prepare_laser.py --eth3d <ETH3D 解壓資料夾> --out final_data --scenes pipes kicker delivery_area --images

# 評估
python check_deliverables.py --root final_data
python run_eval.py --root final_data --out results
python visualize.py table --out results
python visualize.py bars  --out results
python visualize.py panel --root final_data --scene pipes --name DSC_0634 --out results
```

先用假資料試跑：

```bash
python make_fake_data.py --out fake_data
python check_deliverables.py --root fake_data
python run_eval.py --root fake_data --out fake_results
```

## 評估方式

- **評估區域**：Metashape 沒有值、雷射有值的像素。
- **主實驗**：模型輸出只用 Metashape 有值的像素對齊（最小平方求 s、t），填進破洞，再和雷射比。
- **Baseline**：最近鄰、線性內插，以及 Metashape mesh 補洞（mesh 也沒有值的地方再用最近鄰，讓所有方法在同一批像素上計分）。
- **重現檢查**：Marigold 直接用雷射對齊、在所有雷射像素上算分（原論文協定），確認程式正確。
- **破洞比例分組**（E4）：<10%、10–30%、>30%。
