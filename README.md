# NeuroCortex-LLM (大脳新皮質-LLM)

[English](#english-overview) | [日本語](#プロジェクトの目的)

## English Overview

**NeuroCortex-LLM is a research project exploring a brain-inspired alternative to Transformer-based language models.**

The project starts from the structure and organization of the human brain—neurons, synapses, cortical columns, the hippocampus, basal ganglia, cerebellum, and their connectivity—and investigates how these principles can be integrated into language-model architectures.

We combine a spiking cortical backbone with specialized modules for memory, action selection, and motor-like learning, connected through sparse "hub latent representations." This is not merely a performance-oriented Transformer variant: the design is guided by neural biological validity and the goal of discovering novel computation.

### Repository guide

- [`docs/brain-structure-research.md`](docs/brain-structure-research.md) — Quantitative neuroscience research, related "brain-inspired" LLM studies, and the proposed architecture
- [`docs/step0-spiking-foundation.md`](docs/step0-spiking-foundation.md) — Implementation record and experiments for the spiking foundation
- `src/neurocortex/` — Spiking-neuron implementations, discrimination tests, and small language-model experiments
- `tests/` — Persistent pytest checks, including route-audit controls and tests preventing spiking implementations from degenerating into quantized models
- `results/` — Experiment results in JSON and log formats

### Current progress

**Step 0: Spiking foundation — completed.** An adaptive-threshold LIF configuration passed all four conditions of the delay-recall discrimination test across five seeds. When the membrane-potential pathway was removed or replaced with a step-function control, the model lost the delay-recall capability as predicted. Jetson Nano energy measurements are also documented.

**Steps 44.x: Hippocampal replay for continual learning — active.** We are testing replay strategies for catastrophic forgetting under replay-free, replay-content, and compute-matched controls. The current `CX4` candidate combines excerpt replay with a replay-count limit and is designed to reduce context overfitting. Full-scale revalidation on WikiText-103 (768d, 12 layers, GPT-2 BPE) is the next planned experiment.

For detailed methods, experiments, numerical results, and references, see the Japanese technical documentation in [`docs/brain-structure-research.md`](docs/brain-structure-research.md) and [`docs/step0-spiking-foundation.md`](docs/step0-spiking-foundation.md).

## プロジェクトの目的

人間の脳と同じように、脳を模擬した環境で、ニューロン＆シナプス結合し、人間の脳と同じ構造を持つLLMを作ってみたい。

現行のTransformerベースのLLMとは異なるアプローチとして、実際の人間の脳の構造（ニューロン・シナプス・皮質コラム・海馬・大脳基底核・小脳などの専門化された領域とその結合様式）を出発点に、脳型（brain-inspired）のアーキテクチャを持つ言語モデルの設計を検討する。

## リポジトリの構成

- [`docs/brain-structure-research.md`](docs/brain-structure-research.md) — 基礎調査メモ。人間の脳の構造・スケール・学習則に関する定量データと、既存の脳型言語モデル研究の整理
- [`docs/step0-spiking-foundation.md`](docs/step0-spiking-foundation.md) — **ステップ0（スパイキング基盤）の実装記録と実験結果**
- `src/neurocortex/` — スパイキングニューロン・識別テスト・小規模言語モデルの実装
- `tests/` — pytest。特に12.6.1節 統制5「経路の監査」と、スパイキング実装が量子化に退化していないことの常設検証
- `results/` — 実験結果（JSON / ログ）

## 調査済みトピック

1. 脳全体のスケール（ニューロン数・シナプス数・領域ごとの実効パラメータ試算）
2. 大脳皮質の構造（層構造・皮質コラム・機能分化）
3. 細胞タイプ（ニューロン・グリア細胞）
4. シナプスと可塑性の基本原理
5. 既存の「脳型」大規模言語モデル研究（SpikingBrain等）
6. 海馬・大脳基底核・小脳の情報処理アルゴリズム（記憶形成・強化学習・運動制御）
7. コネクトーム（脳の配線図）の実測データとネットワーク構造（リッチクラブ、スモールワールド性）
8. STDP・BCM則の数式的定式化と既存SNNフレームワーク（Brian2, NEST, snnTorch等）
9. Numenta HTM（Hierarchical Temporal Memory）— 皮質コラム理論に基づくアーキテクチャ
10. ニューロモーフィックハードウェア（Loihi 2, NorthPole等）
11. 次の調査候補（未着手項目の整理）
12. 「脳型LLM」独自アーキテクチャ設計案（統合フェーズ） — 皮質バックボーン／海馬モジュール／基底核モジュール／小脳モジュールをスパースな「ハブ潜在表現」で結合するハイブリッド構成案、モジュールごとの学習則、3段階の実装戦略、実装ロードマップ

各トピックの詳細な内容と出典は [`docs/brain-structure-research.md`](docs/brain-structure-research.md) を参照。

## 独自アーキテクチャ設計案（12章）の要点

- 単一の密なTransformerパイプラインではなく、機能分化した4モジュール（皮質バックボーン・海馬モジュール・基底核モジュール・小脳モジュール）をスパースな「ハブ潜在表現」経由で結合する構成
- スパイクベースの計算をオプションではなく設計の基礎に据える
- モジュールごとに異なる学習則を採用（皮質: 誤差逆伝播、海馬: 局所連想学習＋リプレイ、基底核: 方策勾配／TD学習、小脳: Widrow-Hoff局所誤差則）
- 実装は3段階（snnTorch/GPUでのプロトタイピング → Brian2/NESTによる局所学習則の検証 → ニューロモーフィックハードウェアへの移植）
- 実装ロードマップは6ステップ（0. スパイキング基盤、1. 海馬モジュール、2. 基底核デュアル経路、3. 皮質ハブのスパース化、4. 小脳モジュール、5. STDP/BCM局所則の導入）

## 実装の進捗

### ステップ0: スパイキング基盤 — **完了（識別テスト合格）**

12.6節ステップ0の主指標である識別テスト（12.6.1節 テストA）の4条件すべてが5シードで成立した。

| 条件 | 結果 |
|---|---|
| 遅延N=16でスパイキング版が90%以上（5シード） | **100%**（全シード） |
| 対照群（12.9節の階段関数）がチャンス+2σ以内 | 11.8〜13.5%（チャンス12.5%、閾値13.96%） |
| 統制1: 対照群がN=0を解ける | 100%（全シード） |
| 統制2: 膜電位の持ち越しをゼロ化するとチャンスまで低下 | 11.3〜13.1% |

膜電位だけが位置間の経路である構成で、適応閾値LIFニューロンが遅延想起を解き、
同段数の階段関数（＝SpikingBrain型相当）に置き換えると原理通り解けない。
詳細・βの掃引・言語モデル部分の結果・実装中に判明した設計上の問題は
[`docs/step0-spiking-foundation.md`](docs/step0-spiking-foundation.md) を参照。

副指標の Jetson Nano での J/token 実測も完了している（12.11節。2026-09-22 に統一条件で再測定済み。当初の測定には NaN の混入があったため訂正されている）。

### ステップ44系: 継続学習と海馬リプレイの検証 — **進行中（最新の完了は 44.15、次は 44.16）**

現在の主戦場は、海馬リプレイを継続学習の破局的忘却対策として検証する一連の実験（ステップ44系）である。事前登録した仮説を、対照条件（再生なし・再生内容の統制・計算量の統制）を揃えて検証する形式で進めている。

- **44.12（圧縮リプレイ、2026-10-22）**: 単語IDを保存して現在のネットワークで表現を作り直す再生が、隠れ状態を圧縮して保存する再生を大きく上回った。敗因は圧縮誤差ではなく、保存した表現が現在のネットワークから見て古くなることだった。
- **44.13〜44.15（少数保存での文脈過適合対策）**: 44.14で逐語反復回数が過適合の主因を再現し、44.15では切り出し再生と回数制限の併用 `CX4` が文脈への過適合を防ぐ実用候補として確定した。保護の記述的割合は0.900、縮小規模の合計30 runは修正なしで完了した。
- **44.16（フル規模での概念的再検証、設計確定済み）**: WikiText-103・768d・12層・GPT-2 BPEで `CX4` を再検証する設計と事前登録済み判定基準を確定した。パイロットと評価本実行は未完了である。

詳細は [`docs/brain-structure-research.md`](docs/brain-structure-research.md) のステップ44.12〜44.16節を参照。

## 今後の調査候補

- 海馬リプレイ／経験再生をLLMの継続学習・破局的忘却対策にどう応用できるか
- コネクトームのリッチクラブ／モジュール構造を模したTransformer結線トポロジーの具体的設計案
- より生物学的に妥当な可塑性則（スパイク三つ組STDP等）の詳細と実装例
- HTM/サウザンド・ブレインズ理論の実装と実タスクでの性能評価
- スパイキングLLMとニューロモーフィックチップの共設計（co-design）
- 12章の独自アーキテクチャ設計案のプロトタイプ実装（ステップ0: スパイキング基盤の構築）
