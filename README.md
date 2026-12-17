# DeepKAN Equalizer（IM/DD PAM4，≤50 RMpS）

線性 DFE 主幹 + 兩層 KAN 非線性部分的等化器。這份程式從研究用的實驗腳本整理出來，只保留 DeepKAN，
可以單獨跑：選主幹 → 訓練 → test → 用「部署形式」重算一次並逐項數乘法。

```
y[n] = Σ_{t∈主幹} w_t·x[n+t] + c + Σ_{j=1..FB} b_j·d[n−j]   ← 線性主幹 + 判決回授（T 個乘法）
     + DeepKAN( x[n+a], …, x[n+b] )                          ← KANLayer(n→H) → KANLayer(H→1)
```

`d[n−j]` 是過去符號的**判決**。訓練時用真值（teacher forcing），val / test 一律用自己的判決。

## 檔案

| 檔案 | 內容 |
|---|---|
| `run_deepkan.py` | 命令列入口：選主幹、訓練、test、部署驗證、存結果 |
| `deepkan_eq/data.py` | 讀檔、b30 切分、z-score、判決回授解碼 `dd_decode`、Gray 位元錯誤 `bit_errors` |
| `deepkan_eq/trunk.py` | 線性主幹的前向逐步 tap 選擇、KAN 輸入窗的生長順序 |
| `deepkan_eq/model.py` | `DeepKAN`：兩層 KANLayer、剪枝到 RMpS 預算、成本計算 |
| `deepkan_eq/equalizer.py` | 兩階段訓練、挑點、test |
| `deepkan_eq/deploy.py` | 匯出固定參數，用純 numpy 逐符號推論並計數乘法 |
| `deepkan_eq/pykan_layer/` | pykan 的 `KANLayer` 與 B-spline 函式原樣複製（MIT，見 `LICENSE_pykan`） |

## 安裝與資料

```
pip install -r requirements.txt
```

量測資料**不在這個 repo 裡**。需要兩個文字檔，一行一個數值，長度相同：

- `--rx`：接收端取樣，1 sample/symbol，已和 tx 對齊（lag 0）。沒對齊會安靜地得到 BER ≈ 0.4。
- `--tx`：傳送端 PAM4 電平，值為 {−3, −1, 1, 3}。

## 執行

```
# 選主幹（T=24）+ 訓練 3 個 seed
python run_deepkan.py --rx ROPm2.txt --tx target.txt --T 24 --pool -3 2 --H 2 --k 1 --G 8 --seeds 42 43 44

# 主幹已經選好，直接指定（其他 ROP 用同一組 tap）
python run_deepkan.py --rx ROPm5.txt --tx target.txt --fb 1 \
    --trunk-taps 0 1 -3 2 -7 -1 -2 -4 -15 -12 3 -10 -5 -6 -28 -19 -33 -8 -74 -25 -22 -61 -38 \
    --pool -3 2 --H 2 --k 1 --G 8
```

每個 seed 在 CPU 上約 3 分鐘（2 threads）。結果寫到 `outputs/summary_<rx 檔名>.json`，模型存成 `outputs/deepkan_s<seed>.pt`。

## 資料切分（b30）

照時間順序切，不洗牌。每個符號取以它為中心的 301 點窗，模型要用的 tap 再從窗裡挑。

| 段 | 範圍 | 用途 |
|---|---|---|
| train | 0 ~ 30% | 訓練；z-score 只用這段的統計量 |
| val | 30% + 301 ~ 37.5% | 挑 step、挑架構（val MSE） |
| test | 37.5% + 301 ~ 結尾（約 62%） | 只拿來報 BER，不參與任何選擇 |

段和段之間空 301 個符號，窗不會重疊。

## 訓練流程（`equalizer.train`）

1. **主幹**：權重先用 ridge 閉式解初始化，之後跟 KAN 一起用梯度訓練。
2. **優化**：Adam，batch 1024，MSE。KAN lr 1e-2、主幹 lr 1e-3，ExpLR 在整段訓練衰減到 1/200。
3. **階段 A（3000 步）**：KAN 是稠密的，loss 加 λ·L1（各邊輸出 |φ| 平均的總和）。每 200 步做一次 `update_grid`（依樣本分位數重排 grid）。
4. **剪枝**（第 3000 步）：依各邊平均 |φ| 由大到小貪婪挑邊，直到 KAN 的 RMpS 預算（50 − T）用完。清掉死節點後補位，然後固定遮罩。
5. **階段 B（7000 步）**：固定遮罩微調。`update_grid` 持續到第 6500 步。
6. **挑點**：每 100 步在 val 上跑一次（判決回授），只在階段 B 裡挑 val MSE 最低的那一步。

## Test 與乘法數

Test 就是把挑出來的參數固定住，在 test 段做一次前向運算（判決回授逐符號跑），然後數位元錯誤。
做 test 時不更新 grid，也不用 test 資料調任何東西。

**RMpS（每符號實數乘法數）只數「和學習參數相乘」的乘法：**

| 部分 | RMpS |
|---|---|
| 主幹 | 每個線性 tap 1 + 每個回授 tap 1 = T |
| KAN 每條邊 | (k+1) 個 spline 係數 + 1 個 `scale_base` = k+2 |

B-spline 在任一點只有 k+1 個基底不是 0；`scale_sp` 是常數，推論前先乘進係數；被剪掉的邊不存在。

**這跟 torch 實際算的不一樣。** pykan `KANLayer.forward` 每條邊都會算全部 G+k 個基底、和 G+k 個係數做 einsum，
再乘 `scale_sp`、`scale_base`、`mask`，被剪掉的邊也照算。torch 那個運算量是訓練用的寫法，不是部署成本。

`deploy.py` 把模型匯出成部署形式，用純 numpy 逐符號重算一次：

- 每個存活的輸入：一次區段查找（和 grid 點比大小）、算 k+1 個非零基底、一次 SiLU（1 個 exp）。這些只跟輸入有關，同一個輸入的所有出邊共用（pykan 的 grid 是每個輸入一組）。
- 每條邊：k+1 個係數乘法 + 1 個 `scale_base` 乘法。
- 隱藏節點的輸出就是進邊相加，沒有額外乘法（不用 MultKAN，因為它每個節點還有 scale/bias affine）。

`run_deepkan.py` 會印出部署計數（RMpS、基底乘法、exp、查找次數），並比對部署形式和 torch 輸出的最大差。
基底乘法和 exp 另外列，不折進 RMpS。

## 參考結果：56G 4.2 km（0625_tia12，C-band）

定案設定（在 ROP −2 用 3 seed 平均 val MSE 選；val MSE ≤ 最低 × 1.02 視為打平，打平取最簡）：

- 主幹 T = 24：FB 1 + 23 個線性 tap，照選入順序為 `[0 1 -3 2 -7 -1 -2 -4 -15 -12 3 -10 -5 -6 -28 -19 -33 -8 -74 -25 -22 -61 -38]`
- DeepKAN 輸入 x[n−3]..x[n+2]，[6, 2, 1]，k = 1，G = 8，λ = 1e-2；剪完剩 8 條邊 × 3 = 24 RMpS
- 總計 48 RMpS

Test BER（3 seed，Σ錯誤 / Σ位元；每個 ROP 各自訓練，主幹 tap 共用）：

| ROP (dBm) | 0 | −1 | −2 | −3 | −4 | −5 | −6 | −7 |
|---|---|---|---|---|---|---|---|---|
| DeepKAN 48 RMpS | 1.93e-2 | 2.85e-3 | 1.59e-3 | 3.40e-3 | 6.36e-3 | 2.15e-2 | 4.89e-2 | 8.46e-2 |
| Vol-DFE 50 RMpS（閉式解） | 1.55e-2 | 1.71e-3 | 7.25e-4 | 2.97e-3 | 6.55e-3 | 2.09e-2 | 4.71e-2 | 7.91e-2 |

HD-FEC 門檻 3.8e-3：兩者都在 −1 ~ −3 過門檻（3/8）。ROP −2 時 DeepKAN 仍比 Vol-DFE 差約 2 倍。

**這份程式的重現檢查**（ROP −2、seed 42，和原始實驗腳本比對）：

| 項目 | 原始腳本 | 本程式 |
|---|---|---|
| 主幹選擇（T=24） | FB1，上列 23 tap，純線性 DFE test 4.52e-3 | 完全相同 |
| 剪枝後遮罩 | 8 條邊 | 完全相同 |
| 挑點步數 | 3700 | 3700 |
| test 錯誤數 | 236 / 149,024 bits（1.58e-3） | 236 / 149,024 bits |
| val MSE | 0.0741 | 0.0745（差 0.5%，浮點細節） |
| 部署形式 vs torch | | 輸出最大差 2e-7；計數 48 RMpS、基底 24 乘、6 exp、6 次查找 |

主幹 tap 要照選入順序傳入。順序不影響解，但會改變浮點加總順序，訓練軌跡因此會分岔
（排序後的 tap 跑同一個 seed 得到 221 個錯誤，仍在 seed 雜訊範圍內）。

## 注意事項

- 每個 ROP 各訓一個模型，這是上限情境，不是共用模型的部署情境。
- 主幹 tap 和 KAN 窗在決策 ROP 上選一次。換資料集要重新選，不能沿用上面的 tap。
- test 段約 7.4 萬符號（約 15 萬位元）。錯誤數少於約 100 的點，BER 不可靠。
