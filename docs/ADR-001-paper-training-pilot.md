# ADR-001 論文条件を照合した Find the Fruit 試験学習

**状態** — 採用。2026-11-28 JST。実機で20分の試験学習を完了した。設定・観測値・継続判断の根拠を本 ADR に記録する。

## 背景と根拠

論文 v3 §II-D は skrl/PPO で約5,000万 simulation steps、評価では2万エピソードと記載する。付録 p.1 は rollout 32、5 epochs、32 mini-batches、学習率 3e-4、γ 0.99、λ 0.95、KL 閾値 0.008。手元の既定値は 50 並列、seed 42、400,000 vector steps、8 mini-batches。他の列挙した PPO 値は一致する。現行コードの 1 vector step は全環境を1回進めるため、400,000 vector steps × 50 環境 = 20,000,000 transitions。論文の simulation steps の数え方は別途確認する。付録 Fig. 6 の64環境は低忠実度版の学習曲線の注記。今回の50環境は公開実装の既定値。 [論文 v3](https://arxiv.org/html/2505.16547v3#S2.SS4) · [付録](https://drive.google.com/file/d/1AIowX6JTGccliKXr55fBmcsXxST3Bwd2/view) · [PPO 設定](../src/find_the_fruit/agents/skrl_ppo_cfg.yaml) · [学習入口](../src/find_the_fruit/training.py)

[上流 Issue #2](https://github.com/nitesh-subedi/Find_the_Fruit/issues/2) は照明・見た目・センサーランダム化の実装と設定を照会しており、確認時点で回答なし。現行コードの光源は固定。深度ノイズを加える関数は定義されているが、学習時の呼び出しは確認できない。背景 USD の参照テクスチャ `bushes.jpg` は欠落している。 [シーン設定](../src/find_the_fruit/scene_builder.py) · [観測とリセット](../src/find_the_fruit/find_the_fruit_env.py) · [ノイズ関数](../src/find_the_fruit/utils.py) · [README](../Readme.md)

## 実装と論文の条件差

| 項目 | 確認した条件 |
| --- | --- |
| 初期化 | 実装は初期関節の一部、果実の選択と位置をリセット時に変える。植物材質のヤング率、アクチュエーターのトルク上限、照明は固定。 |
| 報酬と可視性 | 論文は 40×40 画素の参照領域に対して遮蔽 160 画素以下を閾値にする。実装は `MASK_SIZE=30` と同じ 160 画素を使用し、端点を含む矩形（画像中央なら 31×31）を画像境界で切り詰める。ログ上の成功率はこの実装の条件で読む。合成入力では投影マスクが0画素のときにも可視 streak が1進んだ。実ランでの発生頻度は未測定（`mask-audit.json`）。 |
| エピソード | 実装は物理 60 Hz、decimation 2、エピソード 5 秒で最大150制御ステップ。論文 v3 のシミュレーション評価は約200〜600制御ステップの例を報告する。 |
| 学習時と評価時の入力 | 学習方策は投影した果実マスク付き。論文のマスクなし評価は今回の学習の対象外。公開入口にはその評価手順が記載されていない。 |
| 方策・価値ネットワーク | 方策側の主要層は付録の例に対応する。価値側の CNN の初段や MLP 幅は手元の YAML と付録の共通記述で異なる。今回の入口は手元の定義で学習する。 |

実装の参照先は [環境設定](../src/find_the_fruit/env_cfg.py)、[報酬](../src/find_the_fruit/rewards.py)、[観測の生成](../src/find_the_fruit/vision_utils.py)、[エピソード終了・リセット](../src/find_the_fruit/find_the_fruit_env.py)。

## 決定

既存の RTX 5090 と uv の固定環境を使う。50 環境、seed 42 でゼロから始め、ミニバッチ数を付録の32に変更する。残りの設定は公開コードの `train` プロファイルを使用する。監視用に TensorBoard の書き出しを64 vector steps、チェックポイントを256 vector steps 間隔に指定する。最初の vector step を観測してから約1,200秒で終了を要求する。

| 選択肢 | 判断 |
| --- | --- |
| 既定の8ミニバッチで試す | 公開コードの既定動作は測れるが、付録と値が異なる。 |
| 付録に記載されたミニバッチ数で試す | 既存の学習入口で実行でき、公開条件との差を明示できるため今回採用する。 |
| 外観・センサー条件を推定して加え、論文と同じ予算で学習する | 分布・頻度・著者評価の具体値に未解決事項がある。比較用の別実験として条件を書き出してから試す。 |

## 実行条件

- 閲覧した付録 PDF の SHA-256 は `049840b127d2f6e41268ed1b552ec594f741eb5642f0db4d4e39af2db6f4b1d8`。
- 基準コミット `a0baf9e9a14459fc66f748e014b4008623d2163a`。uv.lock SHA-256 `82c93d535bae58046a6aa934f298567ab59bd620e6ae3f4e4419b675c14ab3dd`。
- 実機の成果物は `.run-results/paper-pilot.BEZmedRb/`。先に `just doctor` を実行し、`result/` に実効設定とチェックポイントを保存する。TensorBoard から終了エピソード、成功、接触終了、可視率、損失を確認する。
- 再実行時は同じ checkout で新規の空ディレクトリを作り、以下を実行する。20分で止める監視とログは当該ランの `supervisor.py` および `status.json` に残す。

```bash
mkdir -p .run-results
OUT=$(mktemp -d .run-results/paper-train.XXXXXXXX)
just train --profile train --num-envs 50 --seed 42 \
  --set ppo.mini_batches=32 --set logging.write_interval=64 \
  --set logging.checkpoint_interval=256 --output "$OUT"
```

## 実行結果

最初の `just doctor` はローカル開発パッケージの同期状態で失敗した。`just install` でロックに従いローカルパッケージ1件を再構築し、再診断は通過した。初回の記録は `preflight-before-sync/` に保存した。

2026-11-28 21:49:02 JST に最初の vector step を観測。学習を 1200.01 秒実行し、22:09:02 JST に SIGINT を送信、22:09:04 JST に終了した。停止理由は `training_budget_reached`。学習プロセスの終了コードは 130。進捗ログの最終値は 4,650 vector steps、50環境で 232,500 transitions。平均 3.87 vector steps/秒、194 transitions/秒。

TensorBoard の64ステップ間隔を 72 区間集計した。成功率・接触終了率の分母は各範囲の全終了件数。最終の未集計部分は進捗ログと最終スカラーの差 42 ステップ。前後半には同じ数の書き出し区間を用いた。区間数が奇数の場合は中央の1区間を前後半の比較から外す。

| 区間 | 書き出しステップ | 終了数 | 成功 | 接触終了 | 平均可視環境率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全体 | 64–4,608 | 1,988 | 807 (40.6%) | 165 (8.3%) | 26.7% |
| 前半 | 64–2,304 | 1,039 | 456 (43.9%) | 127 (12.2%) | 24.5% |
| 後半 | 2,368–4,608 | 949 | 351 (37.0%) | 38 (4.0%) | 29.0% |

記録した PPO 損失と学習率は有限。最後の学習率は 1.87e-06。途中チェックポイントは 18 件。最後の `result/skrl/checkpoints/agent_4608.pt` は CPU で読み直し、方策と価値モデルの全テンソルが有限であること、Adam の更新回数が 23,040 であることを確認した。照合ファイルは `checkpoint-verification.json`。保存先には TensorBoard イベント、`metrics.csv`、`metrics.json`、実効設定、起動・停止ログがある。

今回のスループットの単純換算では公開既定の 400,000 vector steps に約 28.7 時間。論文の5,000万 steps を環境遷移数と仮定した場合は約 72 時間。初期化、独立評価、実験間の速度差は見積もりに含めない。

21:53 JST の途中確認では 1,024 vector steps まで16区間のスカラーと途中チェックポイントを確認した。記録されたスカラーは有限。実効値は `result/agent.yaml` と `result/experiment.yaml` で照合した。

## 再検討条件

1. 可視性判定を空マスク・画面外・部分遮蔽の合成ケースで照合し、学習中にも無効な投影の件数を記録する。評価用シードを固定し、マスク付き／なしの独立評価を同じ打ち切り条件と可視判定で測る。
2. 著者の照明、材質、剛性、センサーノイズの条件が確認できた項目から、今回と同じ初期重み・シード・環境遷移数で一項目ずつ比較する。未公開の設定を試す場合は範囲・分布・適用頻度を新しい実験設定に明記する。
3. 評価が安定してから、複数シードに必要な演算時間を見積もり、達成ステップ数と保存したチェックポイントを実験計画に入れる。
