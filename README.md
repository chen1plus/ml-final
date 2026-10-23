# Prompt or Dice Roll? — 物件數量失效的診斷

I2ML 2026 Term Project（Investigation Track）。
題目：**Text-to-image 模型的數量錯誤，是 prompt 的穩定屬性，還是 seed 的樂透？**

不是再做一個 counting benchmark，而是問一個現有 benchmark 的取樣設計回答不了的問題。

## 研究一句話

> 同一個 prompt 跑 16 個 seed：模型到底有沒有在讀那個數字（E[k̂|N] 的斜率）？
> 錯誤是集中在某些 prompt（結構性、重試也沒用），還是分散在 seed（樂透、重試有用）？
> 哪些 prompt 在 16 個 seed 內一次都沒對（成功率上限約 19%，不是「證明不可能」）？

三個量：**response curve**、**ICC（prompt vs seed 變異）**、**reachability / success@k**。
最後給一個決策規則：什麼時候該重抽，什麼時候該改結構。

## 目前進度

| 文件 | 內容 |
|---|---|
| [`docs/proposal.md`](docs/proposal.md) | 可提交的 proposal（新方向：response curve / 變異分解 / reachability） |
| [`docs/literature_review.md`](docs/literature_review.md) | 文獻與缺口；含 NumBench 完整比較 |
| [`docs/pilot_study.md`](docs/pilot_study.md) | 可行性：科學證據、實測技術限制、5060 成本、go/no-go |
| [`docs/presentation_3min.md`](docs/presentation_3min.md) | 11/03 三分鐘講稿（**不提 NumBench**） |
| `countprobe/` | 生成 → judge → response curve / ICC / reachability 分析 |

- [x] 課程規定與時程（proposal 11/03、final 12/17–12/24）
- [x] 文獻盤點與方向修正
- [x] Pipeline smoke test（2 張圖跑通）
- [ ] 5060 上的 diagnostic pilot：3 prompts × 16 seeds
- [ ] 400 張人工標註（judge 校準）
- [ ] proposal 組員名單
- [ ] 11/03 前交 eeclass（格式依 eeclass 公告）

> 這台 M3 下載 HF checkpoint 只有 ~36 KB/s（SD1.5 要 ~30 小時），免費 hosted endpoint
> 也已回 402。**生成請在 5060 上跑**，詳見 `docs/pilot_study.md`。

---

## 我們和 NumBench 的差異（隊友看這段）

### NumBench 是什麼

arXiv:2608.28206（2026/08），目前最大規模的 T2I 計數 benchmark：

- **640,000** prompts、**1,600** 類別、數量 **1–100**
- 因子設計：單/雙類別 × 自由/引導 layout（grid、scene、random）× 外觀乾淨/修改
- 9 個系統：5 商用（OpenAI、Gemini、Sora、Midjourney、Grok）、2 開源（SDXL、FLUX.2 dev）、2 專門方法（CountGen、Bounded Attention）
- 指標 cw-NPS：3 個 detector 集成 + confidence 加權
- 人類驗證 14,400 張（9 系統 × 1,600），count ≤ 50 可信
- 結論：要求數量是最大因子，其次 layout、composition；grid 最有效；>50 個幾乎全弱
- 設計是廣度優先：每個 prompt 一個分數，報的是準確率；沒有 seed 層級的重複取樣或變異分析

### 它結構上回答不了的三件事

| 問題 | 為什麼 NumBench 答不了 | 我們怎麼答 |
|---|---|---|
| 模型有沒有在讀數字？ | 只報 P(correct \| N)，不報 E[k̂ \| N] | 每個 prompt 16 seeds，估 E[k̂\|N] 的斜率與飽和點 |
| 錯誤是 prompt 的還是 seed 的？ | 每個 prompt 只報一個分數，變異來源混在一起 | ICC = between-prompt variance / total |
| 這個 prompt 有可能對嗎？ | 沒有同 prompt 重複取樣 | reachability（16 seeds 內是否曾成功）、success@k |
| 該重抽還是該改結構？ | 沒有成本軸，也沒有可達性 | images-per-success、決策規則 |

### 一句話版本

> NumBench 量的是「**多常**錯」；我們量的是「**為什麼同一個 prompt 有時對、有時錯**，以及這能不能靠重抽解決」。

### 我們**不**主張的事

- 不是更大的 benchmark（我們只有 ~3,500 張，NumBench 有 64 萬 prompt）
- 不是新方法、不是 SOTA、不是模型改進
- 不取代 NumBench；我們用它沒有回答的問題當動機

### 什麼情況下我們的立論會變弱（要誠實）

如果 pilot 顯示：E[k̂|N] 的斜率接近 1、ICC 接近 0（錯誤幾乎全是 seed 雜訊）、而且幾乎所有
prompt 在 16 seeds 內都成功過——那「prompt vs seed」這個切法就沒有東西可講。屆時我們
改成報 negative result，並把重點移到 judge 偏差與 reachability 的成本分析。這是 W1 pilot
要先驗的，不要等 W6 才發現。

### 被問到時怎麼答（背這句）

> NumBench measures *how often* models fail at 640k prompts, one score per prompt. We
> measure *why the same prompt sometimes succeeds*, and whether that failure is repairable
> by resampling. Different question, different sampling design: 16 seeds per prompt.

### 提不提？在哪提？

| 場合 | 做法 |
|---|---|
| 書面 proposal | **只提一次**，放在 motivation 的轉折：描述性問題已被 640k-prompt benchmark 回答，所以我們問診斷性問題 |
| 3 分鐘口頭 | **完全不提名字**，只說「現有 benchmark 只報準確率，無法分解誤差」 |
| `literature_review.md` | 完整比較表、逐條差異、限制 |
| Q&A | 上面那句 |

---

## 程式

```
countprobe/
  prompts.py             # CountProbe prompt suite（12 類別 × 10 數量 × 3 講法 × 2 場景）
  generate.py            # SD1.5 / SDXL，固定 seed，可續跑
  judges.py              # YOLO（COCO）計數，多個 confidence threshold
  analyze.py             # 基本的 exact-match / bias / p(k̂|N)
  analyze_reliability.py # 新方向：response curve、ICC、reachability、success@k
  contact_sheet.py       # 人工計數 / 圖檔整理
scripts/
  pilot.sh / pilot.ps1   # 診斷 pilot：3 prompts × 16 seeds，約 1 分鐘
```

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 5060 上：診斷 pilot（3 prompts × 16 seeds）
bash scripts/pilot.sh
# Windows: .\scripts\pilot.ps1

# 主實驗（單一模型、主 grid 70 prompts × 16 seeds）
.venv/bin/python -m countprobe.generate --model sd15 --size 512 --steps 24 \
  --counts 2,3,4,5,6,8,10 --categories apple,banana,cup,bottle,book,chair,car,dog,cat,umbrella \
  --phrasings numeral --seeds 16 --out results/main_sd15
```

主實驗：70 prompts × 16 seeds × 2 models + minimal pairs + layout ≈ 3,500 張；
SD1.5 約 1 h、SDXL 約 2.5 h（RTX 5060）。
`results/pilot_smoke/` 只是 2 張圖的 pipeline smoke test，不是數據。
