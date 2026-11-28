# Find the Fruit オンボーディング

Linux x86-64 の NVIDIA RTX GPU 環境で、果実の遮蔽を解くロボットの PPO 学習を再現する。依存関係の正本は [uv.lock](../uv.lock)。導入、診断、短時間の学習、テストは [justfile](../justfile) から実行する。ガイドの構成は [isaaclab-pixi-sandbox](https://github.com/yuki-inaho/isaaclab-pixi-sandbox/blob/e3194780c8599ee174f91ea60d1d4bd2264774db/docs/ONBOARDING.md) を参考にした。

## 構成

| 場所 | 役割 |
| --- | --- |
| [src/find_the_fruit/](../src/find_the_fruit/) | Gym 登録、独立してインストールできる学習パッケージ |
| [env_cfg.py](../src/find_the_fruit/env_cfg.py)、[find_the_fruit_env.py](../src/find_the_fruit/find_the_fruit_env.py) | ロボットとカメラの設定、Isaac Lab の reset・step フック |
| [scene_builder.py](../src/find_the_fruit/scene_builder.py)、[assets/](../src/find_the_fruit/assets/) | USD、植物の変形とアタッチメント、背景と果実の生成 |
| [vision_utils.py](../src/find_the_fruit/vision_utils.py)、[rewards.py](../src/find_the_fruit/rewards.py) | PyTorch の射影・画像・報酬計算。主要なテンソル境界を jaxtyping で実行時に検証 |
| [configs/](../src/find_the_fruit/configs/)、[experiment.py](../src/find_the_fruit/experiment.py) | Hydra プロファイルと設定の型、範囲検証 |
| [skrl_ppo_cfg.yaml](../src/find_the_fruit/agents/skrl_ppo_cfg.yaml) | 既定の PPO とモデル定義 |
| [cli.py](../src/find_the_fruit/cli.py)、[training.py](../src/find_the_fruit/training.py) | 引数の解決、Kit の起動と終了、学習、設定と学習結果の保存 |
| [scripts/](../scripts/) | Just から呼ぶヘッドレス起動と型検査 |
| [tests/unit/](../tests/unit/)、[tests/e2e/](../tests/e2e/) | CPU 回帰テストと、Kit・PhysX・RTX カメラを実行する GPU テスト |

## セットアップ

1. リポジトリ直下で `git status --short --branch` と `git log -1 --oneline` を確認する。実験を比較する場合はコミットとロックファイルの版を揃える。
2. `nvidia-smi` と `getconf GNU_LIBC_VERSION` で、CUDA 12.8 対応ドライバーと glibc 2.35 以上を確認する。NVIDIA Vulkan ICD、uv、Just、Bash、GNU Coreutils が必要。実機確認は RTX 5090、ドライバー 580.178.04、Ubuntu 24.04 で行った。
3. `just install` を実行する。Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.2、PyTorch 2.7.0 + cu128、skrl 1.4.3 がロックから入る。PyPI・NVIDIA・PyTorch の配布元と、Isaac Sim の地面 USD 配布先に接続できることを確認する。インストールとキャッシュには数十 GB の空き容量を用意する。
4. `just doctor` を実行する。ロックとインストール内容が一致し、`Isaac-FindTheFruit-Direct-v0` の登録と CUDA 上の演算に成功することを確認する。

ヘッドレス起動スクリプトは `OMNI_KIT_ACCEPT_EULA=YES` を設定する。Isaac Sim 5.1 は植物が使う旧 PhysX 変形 API に合わせた選択。GPU の認識や互換性は [Isaac Lab の公式インストールガイド](https://docs.nvidia.com/isaaclab/2.3/isaac-lab/local-installation) を参照する。

## 動作と成果物の確認

| コマンド | 合格条件 |
| --- | --- |
| `just typecheck` | ty がパッケージとテストを検査し、警告・エラーが 0 件 |
| `just test` | Hydra の合成・入力検証、射影と観測の形状、報酬を CPU で確認 |
| `just smoke` | 2 環境 × 32 ステップ。各環境の RGB-D と植物のノード座標が有限で、PPO の重みが変化し、終了コード 0 |
| `just test-e2e` | 実際の公開コマンドで学習。保存した重み・Adam の状態・TensorBoard の指標を読み直し、設定の反映と入力エラー時の終了コードを確認 |
| `just train --profile short` | 4 環境を128ステップ進め、TensorBoard とチェックポイントを生成 |

`just smoke` は `.run-results/smoke.*` に `train.log`、`smoke.json`、`policy.pt` を保存する。通常の学習は `.run-results/train.*` に出力する。両方に `experiment.yaml`（採用したプロファイル・上書き・シード・デバイス・ステップ数）、`env.yaml`（環境設定）、`agent.yaml`（PPO 設定）、`skrl/`（TensorBoard と途中チェックポイント）が残る。GPU テストのスモーク出力も同じ場所で確認できる。

## トラブルシューティング

| 症状 | 確認と対処 |
| --- | --- |
| ロックとの不一致や CLI が見つからない | 作業ツリーを確認して `just install`。続けて `just doctor` |
| CUDA は通るが、カメラ初期化で止まる | Kit のログに Vulkan と NVIDIA GPU の両方が出ているか確認。初回の RTX シェーダーコンパイルは数分かかることがある |
| 地面 USD の生成エラー | Isaac Sim のアセット配布先への接続と、Kit ログに出た USD の取得結果を確認 |
| `just smoke` がタイムアウト | `train.log` と Kit ログで、起動・シーン構築・ロールアウトのどこまで到達したか確認 |
| TensorBoard にグラフが出ない | `logging.write_interval` を確認。イベントファイル生成後、TensorBoard がそのランを含むディレクトリを見ているか確認 |
| 背景テクスチャが表示されない | 元の USD が参照する `src/find_the_fruit/assets/textures/bushes.jpg` は未同梱。この状態で GPU テストを実行できる |

## 変更時に確認する境界

- 観測・行動・報酬を変更する場合は、Gym ID とテンソルの軸・dtype、報酬のタイミング、環境ごとの reset を確認する。センサーの読み出しと PhysX の更新は環境クラスで行い、計算は CPU テストから直接呼べる。
- PhysX の植物データはすべての茎を reset 対象とする。可視継続ステップ数は環境ごとに保持し、その環境の reset 時に消去する。報酬は Isaac Lab の `dones → rewards → reset → observations` の順序に沿って前回取得した深度で算出する。
- 学習設定を追加する場合は、PPO の既定値と Hydra の上書きをそれぞれ既存の設定に配置し、保存された設定と実際のステップ・ロガーへの反映をテストで確認する。

実験の実行順、比較条件、進捗の見方は [実験計画](EXPERIMENTS.md) を参照する。

エージェントによる操作・軌跡の再生・模倣学習用データの書き出しは [エージェント用スキル](../skills/find-the-fruit-robot-bench/SKILL.md) と [軌跡形式 v1](TRAJECTORY_FORMAT.md) を参照する。
