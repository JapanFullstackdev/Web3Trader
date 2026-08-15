# Web3 AIトレーディングエージェント ― 実践チュートリアル

🇯🇵 [日本語](README.md) | 🇺🇸 [英語](README.en.md)

## 概要

このプロジェクトでは、Uniswap V4 を使用した BASE ブロックチェーン上の ETH-USDC ペアで動作する Web3 AI トレーディングエージェントを構築します。チュートリアルでは、手動取引から、カスタム調整されたモデルを用いた完全自律型 AI エージェントへと段階的に進めていきます。

これは、Web3 AI トレーディングエージェントのパイプライン全体を深く理解することを目的とした、いわば「実践的な」プロジェクトです。



### 主なポイント：
- **ローカルファーストのアプローチ**：可能な限りローカルマシン上で動作します
- **Web3ネイティブ**：ブロックチェーンとの直接的なやり取り、抽象化なし
- **カスタムAIモデル**：実データまたは合成データに基づいて独自のトレーディングモデルを微調整できます
- **高度な技術**：GAN、教師・生徒型蒸留、強化学習
- **透明性とセキュリティ**：すべてのコンポーネントを制御できます
---

## 目次

1. [**スタック**](#chapter-the-stack) - テクノロジースタックの概要とセットアップ
2. [**パイプライン**](#chapter-the-pipeline) - 開発パイプラインアーキテクチャの概要
3. [**実装**](#chapter-the-implementation) - 環境セットアップと手動/自動スワップ
4. [**ステートレスエージェント**](#chapter-stateless-agent) - メモリを持たない基本的なAIトレーディングエージェント
5. [**ステートフル**] [**エージェント**](#chapter-stateful-agent) - メモリ対応の学習機能付きエージェント
6. [**間奏と独自のモデル**](#chapter-interlude--your-own-model) - ファインチューニング手法の概要
7. [**敵対的生成ネットワーク (GAN) と合成データ**](#chapter-generative-adversarial-networks--synthetic-data) - GAN ベースの合成データ生成
8. [**教師から生徒への蒸留**](#chapter-teacher-to-student-distillation) - 大規模モデルから小規模モデルへの知識転送
9. [**LoRa デルタの融合と Ollama への変換**](#chapter-fuse-the-lora-delta--convert-to-ollama) - モデルのデプロイオプション
10. [**強化学習**](#chapter-reinforcement-learning) -強化学習を活用したトレーディング戦略

### 参考資料
- [**プロジェクト構造**](#project-structure) - コードベースの完全な構成
- [**リソース**](#resources) - ドキュメント、API、研究論文

---

## 章：スタック

この章では、Web3 AIトレーディングエージェントを構築するための完全なテクノロジースタックについて概説します。ローカルファースト開発を優先し、Web3開発者が求めるセキュリティと透明性を維持しながら、インフラストラクチャを完全に制御できるようにします。

### ハードウェア要件

推奨構成は、機械学習ワークフローをローカルで実行しながら、最適なパフォーマンスを実現します。

- **MacBook Pro M3 Pro、18GB RAM搭載** — Apple MLX-LMのトレーニングと推論に最適です。これは私のマシンなので、自由に試してみてください。

- **代替ハードウェア** — 十分なGPUサポートと16GB以上のRAMを搭載したマシン。Mac以外のハードウェアを使用する場合は、MLX-LMをUnslothに切り替えることを検討してください。



MacBook M3構成は、このプロジェクトにとっていくつかの利点があります。統合メモリアーキテクチャは大規模な言語モデルを効率的に処理し、Metal Performance Shaders（MPS）アクセラレーションはGANとLoRaのファインチューニングのトレーニング時間を短縮します。

Apple以外のハードウェアを使用する場合は、ローカルでのモデル推論とトレーニングに十分なVRAM（最低8GB）がシステムにあることを確認してください。MLX-LMの代わりに[Unsloth](https://unsloth.ai/)などの代替ツールを使用することもできます。

### テクノロジースタックの概要

このスタックは、Web3の原則であるローカル実行と制御に基づいています。可能な限り多くのコンポーネントをマシン上で実行し、外部依存関係を最小限に抑えています。

#### ブロックチェーンインフラストラクチャ

**BASEブロックチェーン** [BASE](https://base.org/)は、レイヤー2実行環境として機能します。Coinbaseによってデプロイおよび保守されているBASEは、低いトランザクションコストと高いスループットを提供し、頻繁な取引操作に最適です。ネットワークのEVM互換性により、既存のEthereumツールとのシームレスな統合が保証されます。


**Uniswap V4** [Uniswap V4](https://docs.uniswap.org/contracts/v4/)は、自動マーケットメーカー（AMM）と[シングルトンコントラクトアーキテクチャ](https://docs.uniswap.org/contracts/v4/concepts/v4-vs-v3)の最新進化版です。

Web3ユーザーまたは開発者でV3に精通している方であれば、シングルトン設計とは、従来のV3のように個別のプールコントラクトではなく、トークンペアにプールIDを使用することを意味します。

**Foundry開発フレームワーク** [Foundry](https://book.getfoundry.sh/)は、ローカルブロックチェーン開発環境を提供します。Foundryを使用してBASEメインネットをフォークし、実際の市場データを用いたローカルテスト環境を構築します。必要に応じて、ペーパーETHでアドレスを補充することも可能です。このアプローチにより、以下のことが可能になります。

- 実際の資金を使わずに戦略をテストできます（いわゆるペーパートレード）
- オンチェーンの条件を完全に再現できます
- 必要に応じて、詳細なトレースでトランザクションをデバッグできます

**Chainstackノード**
[Chainstack](https://chainstack.com/)は、エンタープライズグレードの[BASE RPCエンドポイント](https://chainstack.com/build-better-with-base/)を提供します。

- リアルタイム取引のための1秒未満の応答時間
- 重要なオペレーションのための99.99%の稼働率
- 安定したパフォーマンスを実現する専用ノード
- グローバルなエッジロケーション
- レイテンシを最小限に抑えるグローバルエッジロケーション

#### AI/LLMスタック

**Apple MLX-LM**
[MLX-LM](https://github.com/ml-explore/mlx-lm)は、Apple Silicon向けに最適化されたAppleの機械学習フレームワークです。MLX-LMは、統一メモリアーキテクチャ向けに設計されたメモリ効率の高い実装により、LoRAのファインチューニングを処理します。

主な利点：
- Apple Siliconネイティブ最適化
- メモリ効率の高いトレーニングアルゴリズム
- Hugging Faceモデルとのシームレスな統合
- 量子化モデル推論のサポート

**Ollamaローカル推論**
[Ollama](https://ollama.com/)は、ローカルでの大規模言語モデルの推論を管理します。Ollamaは、外部依存関係なしでモデルをローカルで実行するためのシンプルなAPIを提供します。これにより、以下の点が保証されます。

- 完全なデータプライバシー
- 推論のためのAPIコストゼロ
- オフライン操作機能
- 一貫した応答時間

**Gymnasiumによる強化学習**
[Gymnasium](https://gymnasium.farama.org/)（旧OpenAI Gym）は、当社の強化学習環境を提供します。Gymnasiumを使用して、市場状況をシミュレートし、収益性の高い戦略に報酬を与えるカスタム取引環境を構築します。

**PyTorchによるニューラルネットワーク**
[PyTorch](https://pytorch.org/)は、合成データ生成のための敵対的生成ネットワーク（GAN）を支えています。PyTorchの動的な計算グラフは、GANアーキテクチャやトレーニング手順の実験に最適です。

#### モデル

当社のモデルパイプラインは、段階的に規模が小さく、より特化したモデルを用いる教師・生徒アプローチを採用しています。

**Fin-R1**
Fin-R1は、DeepSeek-R1アーキテクチャに基づいた金融ドメイン特化型モデルです。金融データで事前学習済みのFin-R1は、市場状況と取引戦略に関する高度な推論を提供します。

**QwQ 32B（蒸留教師）**
QwQはOpenRouterを介して蒸留教師として機能します。320億個のパラメータを持つQwQは、詳細な推論を提供し、それをより小さく効率的なモデルに圧縮します。←私のMacBook Pro M3 Pro（18GB RAM）ではこれを実行できないため、[OpenRouter](https://openrouter.ai/)を使用してQwQ 32Bモデルを実行しています。

**Qwen 2.5 3B（学生モデル）**
Qwen 2.5 3Bは、学習可能な学生モデルとして機能します。この30億個のパラメータを持つモデルは、ファインチューニング後も高いパフォーマンスを維持しながら、一般消費者向けハードウェアで効率的に動作します。

[Hugging Face](https://huggingface.co/models)には約200万個のモデルがあり、毎日新しいモデルが公開されていますので、いろいろと試してみてはいかがでしょうか。 ### インストールとセットアップ

開発環境を準備するには、以下の手順に従ってください。各手順は前の手順に基づいているため、順番に実行してください。

#### 1. リポジトリのセットアップ

プロジェクトリポジトリをクローンし、プロジェクトディレクトリに移動します。

```bash
git clone https://github.com/chainstacklabs/web3-ai-trading-agent.git
cd ai_trading_agent_publish_repo
```

#### 2. Python環境

必要なPython依存関係をインストールします。要件には、ブロックチェーンとの連携、機械学習、データ処理に必要なすべてのパッケージが含まれています。

```bash
pip install -r requirements.txt
```

requirements.txt には以下が含まれます。
- **Web3 ライブラリ** — ブロックチェーンとの連携に必要な [web3.py](https://pypi.org/project/web3/)、[eth-abi](https://pypi.org/project/eth-abi/)、[eth-account](https://pypi.org/project/eth-account/)、[uniswap-universal-router-decoder](https://pypi.org/project/uniswap-universal-router-decoder/)
- **機械学習フレームワーク** — モデル学習に必要な [torch](https://pypi.org/project/torch/)、[mlx](https://pypi.org/project/mlx/)、[mlx-lm](https://pypi.org/project/mlx-lm/)
- **データ処理** — pandas、numpyデータ操作用
- **強化学習** — Gymnasium、stable-baselines3（強化学習トレーニング用）

#### 3. Foundryのインストール

ブロックチェーンの開発とテストのためにFoundryをインストールします。

```bash
curl -L https://foundry.paradigm.xyz | bash
foundryup
```

Foundryのインストールには以下が含まれます。
- **anvil** — テスト用のローカルEthereumノード
- **forge** — スマートコントラクトのコンパイルとテスト
- **cast** — ブロックチェーンとのやり取りのためのコマンドラインツール

Chainstack開発者ポータルの[BASEツール](https://docs.chainstack.com/docs/base-tooling#foundry)も参照してください。Chainstackノードを使用したFoundryに関する項目があります。

#### 4. Ollamaのセットアップ

ローカルでのモデル推論のために[Ollamaをダウンロードしてインストール](https://ollama.com/download)してください。


Ollamaのヘルプを確認するには、以下を実行してください。

```bash
ollama help
```

ローカルモデルカード（llmの詳細）を確認する例：

```bash
% ollama list
NAME ID SIZE MODIFIED
hf.co/Mungert/Fin-R1-GGUF:latest 5050b9253527 4.7 GB 22 seconds ago
% ollama show hf.co/Mungert/Fin-R1-GGUF:latest

Model
architecture qwen2

parameters 7.6B

context length 32768

embedding length 3584

quantization unknown

Capabilities
completion

tools

insert
```

#### 5. OpenRouterの設定（オプション - Grok-4、Kimi-K2の場合）

ローカルモデルの代わりにOpenRouterのGrok-4またはKimi-K2を使用する場合は、以下の手順に従ってください。

**OpenRouterへの登録**
1. [https://openrouter.ai/](https://openrouter.ai/)にアクセスし、アカウントを作成します。
2. API利用のためにアカウントにクレジットを追加します。
3. [https://openrouter.ai/keys](https://openrouter.ai/keys)にアクセスし、APIキーを取得します。

**トレーディングエージェントの設定**
1. `config.py`を編集し、以下の変更を行います。

```python

MODEL_KEY = "grok4" # "qwen3b"を"grok4"または"kimi-k2"に変更します。

OPENROUTER_API_KEY = "your_actual_api_key_here" # 実際のAPIキーに置き換えます。

```

**コストに関する考慮事項**
- OpenRouterはAPI利用に対してトークン単位で課金します。
- Grok-4はより小さなモデルよりも高価ですが、優れたパフォーマンスを提供します。
- 使用状況は[https://openrouter.ai/activity](https://openrouter.ai/activity)で確認できます。

トレーディングエージェントは、`MODEL_KEY = "grok4"`の場合、設定を自動的に検出し、OpenRouterを使用します。

#### 6. モデルのダウンロード

Ollama経由でエージェントに提供したい言語モデルをダウンロードしてください。

例：[Fin-R1モデル](https://huggingface.co/Mungert/Fin-R1-GGUF)：

```bash
ollama pull hf.co/Mungert/Fin-R1-GGUF
```

すぐに使用できるモデルについては、[Ollamaライブラリ](https://ollama.com/library)もご確認ください。


例えば、[Qwen 2.5:3B モデル](https://ollama.com/library/qwen2.5:3b)

```bash
ollama pull qwen2.5:3b
```

一般的に、Hugging FaceとOllamaで色々と試してみて、比較検討することをお勧めします。同じモデルでも、異なる[量子化](https://www.youtube.com/watch?v=K75j8MkwgJ0)やコミュニティフォーマットへの変換版が存在します。

例（この分野ではすぐに古くなってしまうもの）：

- **Fin-R1** — 金融分析と取引判断に特化したモデル
- **Qwen 2.5 3B** — 微調整に適した軽量モデル
- **Phi4 14B** — パフォーマンスとリソース要件のバランスが良いモデル <- 私のMacBook Pro M3 Pro 18 GB RAMをかなり消費します。数十億個のパラメータ数に関する参考情報

#### 7. 環境検証

各コンポーネントをチェックしてインストールを確認してください。

Pythonの依存関係を確認します。

```bash
python -c "import web3, torch, mlx, mlx_lm, uniswap_universal_router_decoder; print('Dependencies installed successfully')"
```

Foundryのインストールを確認します。

```bash
anvil --version
```

Ollamaが実行されていることを確認します。

```bash
curl http://localhost:11434/api/version
```

利用可能なモデルを一覧表示します。

```bash
ollama list
```

すべてのコマンドがエラーなく実行され、期待どおりの出力が得られたら、環境は準備完了です。

#### 8. 設定の概要

このプロジェクトでは、`config.py` に一元化された設定システムを使用しています。主な設定項目は以下のとおりです。

- **RPCエンドポイント** — Chainstack BASEノード接続
- **モデル設定** — OllamaおよびMLXモデルの仕様
- **取引パラメータ** — リバランスのしきい値と間隔
- **セキュリティ設定** — 秘密鍵とAPI認証情報 <- これは本番環境向けではないチュートリアルです。本番環境では、秘密鍵をconfig.pyファイルに保存しないでください。

これらの設定については、実装の章で詳しく説明します。

---

## 章：パイプライン
*この章はパイプラインの概要説明であり、実践的な内容はほとんどありません。まずは基本的な操作を体験したい場合は、この章をスキップしてください。*

この章では、手動取引から自律型AIエージェントへの進化をたどりながら、開発パイプライン全体を概説します。Web3業界の発展の流れに沿ったアプローチを採用しつつ、各技術革新を実践的に体験できる機会を提供します。


### 3段階の進化

このチュートリアルでは、Web3トレーディングの自然な流れに沿って、手動操作からスクリプト化されたボット、そしてLLMエージェントへと業界がどのように進化してきたかを体験していただけます。

#### ステージ1：手動取引時代
**MetaMaskとの直接操作**

このセクションは、ブロックチェーン上でスワップを行ったことがない方のみにご興味があるかもしれません。そうでない場合は、このセクションをスキップしていただいて構いません。

Web3トレーディングの基盤は、手動取引から始まります。ユーザーはウォレットを分散型取引所に直接接続し、取引ペア、金額を手動で選択して取引を実行します。

このチュートリアルでボットスクリプトとトレーディングエージェントで使用するUniswap V4プールで、ETH-USDCの手動スワップを行うには、以下の手順を実行してください。

1. [MetaMask](https://metamask.io/)をインストールします。

2. BASEメインネットに接続します。 [Chainstackツール](https://docs.chainstack.com/docs/base-tooling#metamask)を参照するか、[Chainlist](https://chainlist.org/)を使用してください。

3. BASEアカウントにETHを入金してください。

4. [ETH-USDCプール](https://app.uniswap.org/explore/pools/base/0x96d4b53a38337a5733179751781178a2613306063c511b78cd02684739288c0a)でスワップを行ってください。


#### ステージ2：ボット自動化時代
**プログラムによるETH-USDCスワップ**

2020年のDeFiブームは、トレーディングボットの普及を加速させました。開発者たちは反復的なタスクの自動化に着手し、MEV（最大抽出可能価値）革命へと繋がりました。

まず、`config.py`ファイルに秘密鍵とRPCノードエンドポイントが正しく設定されていることを確認してください。次に、`usdc_to_eth_swap.py`と`eth_to_usdc_swap.py`をそれぞれ実行することで、Uniswap V4のプログラムによるスワップを体験できます。

ボットスクリプトは、事前に定義された戦略の実行には優れていますが、変化する市場状況への適応性に欠けています。

#### ステージ3：AIエージェント時代
**インテリジェントな意思決定システム**

現在の最先端技術は、従来のWeb3インフラストラクチャと人工知能を組み合わせたものです。AIエージェントは市場データを分析し、変化する状況に適応し、複雑な戦略を自律的に実行します。


### 開発パイプラインアーキテクチャ

当社のパイプラインは、段階的に高度化する実装を経て発展し、各段階は前の段階の基盤の上に構築されます。

```mermaid
グラフTD

A[手動スワップ] --> B[ボットスクリプト]

B --> C[ステートレスエージェント]

C --> D[ステートフルエージェント]

D --> E[ETH-USDC Uniswap v4によるチェーンからのスワップデータ収集]

E --> F[GANによる合成データ生成]

F --> G[教師・生徒型蒸留]

G --> H[カスタムファインチューニングモデル]

H --> I[強化学習]

I --> J[最終トレーディングエージェント]
```

### パイプラインの詳細

パイプラインの各段階は、最終的な自律型トレーディングシステムの構築に向けて、それぞれ特定の学習目標を達成します。


#### 基礎：手動スワップの実装
**学習目標：** Uniswap V4の基本的な仕組みを理解する

まず、MetaMaskを使ってETHとUSDCのスワップを手動で実行し、次に同じ操作をプログラムで再現します。

#### レベル1：ボットスクリプトの自動化
**学習目標：** 単発のETHとUSDCのスワップを実行するボットをスクリプト化する

手動操作を、定義済みのルールに基づいてスワップを実行する自動化スクリプトに変換します。

#### レベル2：ステートレスAIエージェント
**学習目標：** AIによる意思決定を統合する

静的なルールを、ローカル言語モデルを用いた動的なAI駆動型意思決定に置き換えます。ステートレスエージェント：

- 取引判断のためにOllamaモデルにクエリを実行する
- リアルタイムの市場データを処理する
- AIの推奨に基づいて取引を実行する
- 判断の間はメモリを保持せずに動作する

#### レベル3：ステートフルAIエージェント
**学習目標：** メモリとコンテキスト管理を追加する

エージェントに永続メモリと戦略追跡機能を追加する。ステートフルエージェント：

- 取引履歴とパフォーマンス指標を維持します
- 長期的な戦略の有効性を追跡します
- コンテキストウィンドウの制限を管理します
- メモリがいっぱいになったときにパフォーマンスを要約します

#### レベル4：データ収集と処理
**学習目標：** Uniswap V4の生データを収集し、合成データ生成の準備を行います

BASEメインネットから実際のオンチェーンデータを収集し、カスタムモデルを微調整します：

- 過去のスワップイベントの抽出
- 合成データ生成のためのデータ前処理

#### レベル5：合成データ生成
**学習目標：** 強化されたトレーニングデータセットを作成します

敵対的生成ネットワーク（GAN）を使用して合成取引データを作成します：

- [Generative Adversarial Neural Networks for Realistic Stock Market Simulations](https://thesai.org/Downloads/Volume15No3/Paper_5-Generative_Adversarial_Neural_Networks.pdf) を参考にしています
- 時系列データのためのGANアーキテクチャ
- WGAN-GPによる安定収束のためのトレーニング
- データ品質の検証と妥当性確認

#### レベル6：モデル蒸留パイプライン
**学習目標：** カスタムトレーディングモデルの作成

大規模な教師モデルから効率的な生徒モデルへの知識蒸留：

- 効率化のための[Chain of Draft](https://arxiv.org/abs/2502.18600)プロンプト
- [OpenRouter](https://openrouter.ai/)によるQwQ 32B教師モデル
- Qwen 2.5 3B生徒モデルのファインチューニング
- パラメータ効率化のためのLoRA適応

#### レベル7：強化学習の強化
**学習目標：** 試行錯誤による戦略の最適化

教師ありファインチューニングの上に強化学習を重ねる：

- カスタムGymnasiumトレーディング環境
- DQN（Deep Q-Network）による戦略最適化
- 安定学習のための経験再生
- 多層ファインチューニング

#### 最終システム：自律型トレーディングエージェント
**学習目標:** トレーディングシステムの導入

すべてのコンポーネントを自律型トレーディングシステムに統合します。

- ドメイン専門知識に基づいた、カスタマイズ可能な高精度モデル
- リアルタイム市場データ処理
- リスク管理とポジションサイジング
- パフォーマンス監視と戦略適応

---
## 章：実装

この章では、Uniswap V4上で最初の自律型取引システムを実装する手順を解説します。アーキテクチャの基本を学び、環境を設定し、Chainstackインフラストラクチャを使用してBASEブロックチェーン上で最初のプログラムによるスワップを実行します。

### Uniswap V4アーキテクチャの理解

Uniswap V4は、以前のバージョンから大きく進化しており、より効率的で柔軟な取引操作を可能にするアーキテクチャの変更が導入されています。

#### シングルトン設計パターン

Uniswap V4は、プールの管理方法を根本的に変える**シングルトンコンセプト**を採用しています。

**単一のPoolManagerコントラクト**
Uniswap V3では、各取引ペアごとに個別のコントラクトをデプロイする必要がありましたが、V4ではすべてのプール管理が単一のコントラクトに統合されています。


**プールID生成システム** 各プールは、以下の要素から生成される固有の識別子を受け取ります。

- **トークンアドレス** — 取引ペアを構成する2つのトークン
- **手数料率** — スワップ取引に適用される手数料率
- **ティック間隔** — 流動性を確保するための価格帯の粒度
- **フックアドレス** — カスタムロジックコントラクト（存在する場合。Odosや1inchルーターなど、一部のカスタムデプロイメントは`fetch_pool_stats.py`ファイルで除外されます）

ETH-USDCプールの場合、IDは以下のようになります。 [0x96d4b53a38337a5733179751781178a2613306063c511b78cd02684739288c0a](https://app.uniswap.org/explore/pools/base/0x96d4b53a38337a5733179751781178a2613306063c511b78cd02684739288c0a) は、この特定のプール構成を一意に識別します。

**Universal Routerとの連携** Universal Router（[0x6ff5693b99212da76ad316178a184ab56d299b43](https://basescan.org/address/0x6ff5693b99212da76ad316178a184ab56d299b43#code)）は、Uniswap V4の取引機能を集約します。

当社の実装では、カスタムフックを使用しないプールを採用しています。

#### コントラクトのインタラクションフロー

インタラクションフローを理解することで、問題のデバッグに役立ちます（ただし、本来問題は発生しないはずです）。

1. **ユーザーがスワップを開始** — スワップパラメータを指定してUniversal Routerを呼び出します。
2. **Routerが入力値を検証** — スリッページ、期限、権限を確認します。
3. **PoolManagerがスワップを処理** — プールの状態を更新し、出力を計算します。
4. **トークン転送を実行** — ユーザーとプール間でトークンを移動します。
5. **イベントを出力** — 追跡と分析のためにオンチェーンログを出力します。

### 環境設定

適切な設定を行うことで、トレーディングシステムの安全かつ信頼性の高い運用が保証されます。


#### コア設定

`config.py` ファイルを以下の必須設定で編集してください。

ベースノードエンドポイント：

```python
BASE_RPC_URLS = "YOUR_CHAINSTACK_NODE_ENDPOINT"
```

ここに指定できるエンドポイントは2つ（またはそれ以上）あります。これは、`collect_raw_data.py` スクリプトを使用してUniswap V4スワップデータの収集をマルチスレッドで可能な限り高速に実行したい場合にのみ必要です。その場合は、冗長性を確保するために、[グローバルノードエンドポイント](https://docs.chainstack.com/docs/global-elastic-node)と[トレーダーノードエンドポイント](https://docs.chainstack.com/docs/trader-node)をそれぞれ1つずつ指定することをお勧めします。

それ以外の場合、大量のデータ収集を行わない場合は、任意のタイプのノードエンドポイントを1つだけ指定すれば問題ありません。


取引口座の秘密鍵:

```python
PRIVATE_KEY = "YOUR_PRIVATE_KEY"
```

モデル設定

```python
MODEL_KEY = "fin-r1" # 利用可能なモデルから選択
USE_MLX_MODEL = False # Ollamaから開始
```

#### Chainstack RPC設定

Chainstack BASEノードは、すべての操作に必要なブロックチェーン接続を提供します。

**エンドポイントの取得**
1. Chainstackアカウントにログインします。(https://console.chainstack.com/)
2. BASEネットワークノードに移動します。
3. HTTPSエンドポイントURLをコピーします。
4. `YOUR_CHAINSTACK_NODE_ENDPOINT`を実際のエンドポイントに置き換えます。

**テストウォレットの準備**
このチュートリアルでは、以下の内容を含む専用のテストウォレットを使用します。

- ガス料金用の少額のETH (最低0.01 ETH)
- 少額の取引に必要なUSDCの金額（100 USDCを推奨）
- 多額の資金が入ったウォレットは絶対に使用しないでください。

Foundryを使用し、AnvilでBASEメインネットをフォークしてペーパートレードを行う場合、チートコマンドを使ってアカウントに任意のETH金額を簡単に入金できます。

```bash
cast send YOUR_BASE_ADDRESS --value 10ether --private-key PRIVATE_KEY --rpc-url http://localhost:8545
```

残高を確認するには、以下のコマンドを実行してください。

```bash
cast balance YOUR_BASE_ADDRESS --rpc-url http://localhost:8545
```

### ローカル開発環境のセットアップ

Foundryは、実際の資金を使わずにBASEメインネットの状況を再現できるローカルブロックチェーン環境を提供します。



#### Foundryフォークの開始

anvilを使用してローカルBASEメインネットフォークを起動します。

```bash
# BASEメインネットのフォーク
anvil --fork-url https://base-mainnet.core.chainstack.com/AUTH_KEY --chain-id 8453
```

**このコマンドの機能:**

- **BASEメインネットのフォーク** — 現在のブロックチェーン状態のローカルコピーを作成します
- **実際のコントラクトデータ** — デプロイ済みのすべてのUniswap V4コントラクトが含まれます
- **即時トランザクション** — ブロック承認を待つ必要はありません

**検証手順:**

```bash
# 新しいターミナルで、フォークが実行されていることを確認します
cast block-number --rpc-url http://localhost:8545

# テストアカウントのETH残高を確認します
cast balance YOUR_BASE_ADDRESS --rpc-url http://localhost:8545
```

### 手動スワップの実装
(以下の場合はスキップしてください) （Web3ネイティブ/経験者向け）

自動化システムを構築する前に、まずは手動スワップ操作から始めて、基本的な仕組みを理解しましょう。

手順をもう一度説明します。

このチュートリアルで後述するボットスクリプトとトレーディングエージェントで使用するUniswap V4プールで、ETH-USDCの手動スワップを行うには、以下の手順に従ってください。

1. [MetaMask](https://metamask.io/)をインストールします。

2. BASEメインネットに接続します。[Chainstackツール](https://docs.chainstack.com/docs/base-tooling#metamask)を参照するか、[Chainlist](https://chainlist.org/)を使用してください。

3. BASEアカウントにETHを入金します。

4. [ETH-USDCプール](https://app.uniswap.org/explore/pools/base/0x96d4b53a38337a5733179751781178a2613306063c511b78cd02684739288c0a)でスワップを実行してください。

メインネットでスワップを実行する必要はありません。MetaMaskインスタンスをローカルのFoundry Anvilフォーク（BASEメインネット）に接続できます。

1. MetaMaskで、BASEメインネットのエントリの横にある「編集」を選択します。

2. 「デフォルトRPC URL」に「http://localhost:8545」を追加して保存します。

これでFoundry Anvilフォークインスタンスに接続され、手動でペーパースワップを実行できます。

### 自動取引スクリプト

手動スワップ取引をベースに、人間の介入なしに実行できる自動取引スクリプトを構築しましょう。



環境設定を確認するために、基本的なスワップスクリプトを実行してください。

```bash
python on-chain/usdc_to_eth_swap.py
python on-chain/eth_to_usdc_swap.py
```

トランザクションハッシュが出力されるので、[BASEメインネットエクスプローラー](https://basescan.org/)でメインネット上でスワップを行ったかどうか、またはローカルのFoundry Anvilフォークでペーパースワップを行ったかどうかを確認できます。

ハッシュによるトランザクションの確認例：

```bash
cast tx TRANSACTION_HASH --rpc-url http://localhost:8545
```

USDC残高の確認例：

```bash
cast call 0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913 "balanceOf(address)" YOUR_BASE_ADDRESS --rpc-url http://localhost:8545
```

#### スワップの仕組みについて

各スワップスクリプトは以下の操作を実行します。

1. **残高確認** — 現在のETHとUSDCの保有量を確認します。
2. **承認トランザクション** — Universal Routerがトークンを使用することを許可します。
3. **スワップ構築** — 適切なパラメータを使用してスワップトランザクションを構築します。
4. **トランザクション送信** — BASEメインネットまたはローカルフォークにブロードキャストします。
5. **結果確認** — トランザクションが正常に実行され、新しい残高が確定したことを確認します。

#### マーケットデータの収集

取引判断のためにリアルタイムのプール情報を収集します。

BASEメインネットから：

```bash
python on-chain/fetch_pool_data.py
python on-chain/fetch_pool_stats.py
```

ローカルのFoundry BASEメインネットフォークから：

```bash
python on-chain/fetch_pool_stats_form_fork.py
```

**収集データ項目:**

- **現在のプール価格** — ETH-USDC為替レート
- **流動性深度** — 各価格水準における利用可能な流動性
- **最近のスワップ活動** — 取引量と頻度

---

