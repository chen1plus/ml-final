# Exactly N? — 物件數量控制失效的調查

I2ML 2026 Term Project（Investigation Track）。
題目：**Text-to-image 模型無法生成「指定數量」的物件 —— 錯誤結構、量測可信度、與有限算力下的修正策略。**

## 目前進度

| 文件 | 內容 |
|---|---|
| [`docs/proposal.md`](docs/proposal.md) | 可直接提交的 proposal 草稿（動機、方法、預期結果、時程、分工） |
| [`docs/literature_review.md`](docs/literature_review.md) | 文獻整理：已知的失敗率、機制、現有解法、以及我們要補的洞 |
| [`docs/pilot_study.md`](docs/pilot_study.md) | 可行性評估：科學可行性、實測到的技術限制、5060 上的預估成本、go/no-go 檢查表 |
| [`docs/presentation_3min.md`](docs/presentation_3min.md) | 11/03 三分鐘 proposal 講稿 + 預期提問 |

### 已完成 / 待完成

- [x] 課程規定與時程確認（proposal 11/03、final presentation 12/17–12/24）
- [x] 文獻盤點，確認失敗率與研究缺口
- [x] 生成 → 計數 judge → 統計 → 圖表 pipeline（已用 2 張圖 smoke test 跑通）
- [ ] 在 RTX 5060 上跑 144 張 pilot（`scripts/pilot.ps1`）
- [ ] 144 張 pilot 的人工抽查，確認 YOLO judge 可信度
- [ ] 填寫 proposal 的組員名單
- [ ] 11/03 前把 proposal 交給 eeclass（格式以 eeclass 公告為準）

> 注意：這台 M3 機器下載 Hugging Face checkpoint 只有 ~36 KB/s（SD1.5 要 ~30 小時），
> 免費的 hosted endpoint 也已回 402。**正式生成請在 5060 上跑**，詳見 `docs/pilot_study.md`。

## 研究一句話

> 在 N = 1–12、消費級 GPU 可跑的模型上，數量錯誤的分布長什麼樣、自動 judge 有多不可信、
> 以及「每張圖的預算」下哪個策略最划算。

不是提出新的生成方法，而是 Investigation Track 要求的：找出限制、分析原因、
評估便宜解法、給出實務準則。

## 為什麼不是重複 NumBench

- NumBench（2026/08）：64 萬 prompt、1–100 個、detector 為主、研究 layout guidance。
- T2ICountBench（2026/01）：1–15 個、人工標註、但每個 prompt 只報單一結果，且沒比較干預。
- CountLoop（TMLR 2026）：強方法，但需要 white-box diffusion，目標是高數量。
- GenEval 2（2025/12）：證明 judge 會 drift 17.7 pp，但沒有做計數干預比較。

我們補的是：**低數量（1–12）、人工驗證、judge 誤差、以及 inference budget 的策略比較**。

## 程式

```
countprobe/
  prompts.py    # CountProbe prompt suite（12 categories × 10 counts × 3 phrasings × 2 scenes）
  generate.py   # SD1.5 / SDXL 生成，固定 seed，可續跑
  judges.py     # YOLO（COCO）計數 judge，多個 confidence threshold
  analyze.py    # exact-match、bias、p(k̂|N) 熱圖
```

安裝與跑 pilot：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 在 5060 上：一行跑完 pilot（生成 → judge → 圖表）
bash scripts/pilot.sh          # macOS / Linux
# Windows: .\scripts\pilot.ps1

# 或分開跑
.venv/bin/python -m countprobe.generate --model sd15 --size 512 --steps 24 \
  --counts 2,3,4,5,6,8 --categories apple,cup,chair,dog,book,umbrella \
  --seeds 4 --out results/pilot

.venv/bin/python -m countprobe.judges --manifest results/pilot/manifest.jsonl \
  --out results/pilot/yolo_counts.jsonl --device auto

.venv/bin/python -m countprobe.analyze --run results/pilot --conf 0.25
```

正式實驗：720 prompts × 4 seeds × 2 models ≈ 5,800 張；SD1.5 約 1 h、SDXL 約 4 h（RTX 5060）。
`results/pilot_smoke/` 是 pipeline 的 smoke test（2 張圖），不是正式數據。

完整 720-prompt 設計（兩個場景都要）：

```bash
.venv/bin/python -m countprobe.generate --model sd15 --size 512 --steps 24 \
  --scenes plain,cluttered --seeds 4 --out results/main_sd15
```
