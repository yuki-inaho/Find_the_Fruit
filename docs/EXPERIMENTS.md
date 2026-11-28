# 学習実験の計画と監視

論文の訓練条件との照合と20分の実機試験は [ADR-001](ADR-001-paper-training-pilot.md) を参照。

## 設定を解決する順序

`just train` は既定の [環境設定](../src/find_the_fruit/env_cfg.py) と [PPO 設定](../src/find_the_fruit/agents/skrl_ppo_cfg.yaml) を読み込む。Hydra の `--profile` が実験ごとの差分を選び、`--set KEY=VALUE` が差分を上書きする。従来の `--num-envs`、`--iterations`、`--seed` は同じキーの最終値になる。1 iteration は PPO の1ロールアウトと更新を意味し、実行ステップ数は `iterations × ppo.rollouts`。 [Hydra Compose API](https://hydra.cc/docs/1.3/advanced/compose_api/)

| プロファイル | 用途 | 既定の規模 |
| --- | --- | --- |
| `train` | ベースライン学習 | 50 環境、400,000 ステップ、シード 42 |
| `short` | GPU・設定・ログを短時間で確認 | 4 環境、4 iterations × 32 ステップ、32ステップごとにスカラーを書き出す |

```bash
just train --profile short --set seed=17 --set ppo.learning_rate=0.0001
just train --profile short --set optimizer=amuse
```

上書きできるキーは `num_envs`、`iterations`、`seed`、`optimizer`、`amuse.{muon_lr,warmup_steps}`、`ppo.{rollouts,learning_epochs,mini_batches,learning_rate,discount_factor}`、`logging.{write_interval,checkpoint_interval}`。`just smoke` では2環境・1 iterationを使用し、最後にスカラーを書き出す。実際に適用された値はランの `experiment.yaml`、`agent.yaml`、`env.yaml` から読み直す。

`optimizer=adam` が既定。`optimizer=amuse` は AMUSE 内部の warmup を使い、`ppo.learning_rate` は AdamW 系の補助グループに適用する。TensorBoard は Muon と補助グループの学習率をそれぞれ記録する。

設定を再利用する場合は [configs/](../src/find_the_fruit/configs/) に YAML を置き、`short.yaml` と同じように `train` を継承する。実行時は拡張子を外した名前を `--profile` に渡す。

## 実行と比較

1. `just doctor`、`just smoke`、`just test-e2e` を通す。短時間で記録が出ることを `just train --profile short` で確認してから比較を開始する。
2. 比較したい変更を1項目に絞る。以下は PPO の初期学習率 (3×10⁻⁴ と 1×10⁻⁴) を比較する例。コミット、依存ロック、GPU、環境数、ロールアウト長、更新数、ログ間隔を揃え、シードは 17、42、73 を両条件で共通にする。
3. 各ランに新しいディレクトリを割り当てる。予備比較の予算は1ランあたり4環境・1,024ステップ。必要な実行時間が見えた時点で本比較のステップ数を事前に決め、両条件に同じ予算を使う。

```bash
set -e
mkdir -p .run-results
for seed in 17 42 73; do
    for lr in 0.0003 0.0001; do
        output="$(mktemp -d ".run-results/lr-${lr}-seed-${seed}.XXXXXX")"
        just train --profile short --seed "$seed" --iterations 32 \
            --set "ppo.learning_rate=$lr" --output "$output"
    done
done
```

比較表にはコミット、ロックファイルの SHA-256、GPU／ドライバー、ランのパス、シード、完了したステップ数、採用した設定、終了コードを記す。中断したランは、その状態と理由を残す。成績はシードごとの結果とばらつきを報告する。GPU 物理と描画では、同じシードでも数値が完全に一致するとは限らない。スモークや予備比較は学習の改善を判定する試験とは区別する。

## TensorBoard で進捗を見る

別の端末で `just tensorboard` を起動し、同じホストのブラウザで `http://127.0.0.1:6006` を開く。複数の実行があるときは Scalars で比較するランを選ぶ。`just tensorboard <ログの親ディレクトリ> <ポート>` で対象を絞れる。リモートの GPU ホストでは、そのホストへの SSH ポート転送で localhost を使う。 [TensorBoard ガイド](https://www.tensorflow.org/tensorboard/get_started)

| スカラー | 読み方 |
| --- | --- |
| `Info / Visible target fraction` | 遮蔽閾値を下回った環境の割合を、書き出し間隔内で平均した値 |
| `Info / Completed episodes per step` | 1ステップあたりの終了エピソード数の平均。タイムアウトも含む |
| `Info / Successful episodes per step` | 可視状態が規定長続き、接触せずに終了した数の平均 |
| `Info / Contact terminations per step` | 接触で終了した数の平均 |
| `Reward / Total reward (mean)` と `Episode / Total timesteps (mean)` | 終了エピソードの報酬と長さの推移 |
| `Loss / Policy loss`、`Loss / Value loss`、`Learning / Learning rate` | 更新時の損失と学習率。値が非有限・停滞していないか確認する |

成功率と接触終了率は、それぞれ同じ書き出し区間の平均件数を `Completed episodes per step` で割る。分母が 0 の区間では率を算出しない。複数区間の率をまとめる場合は終了件数で重み付けする。比較では同じステップ範囲を使い、報酬だけで改善を判断せず、成功率と接触終了率も併記する。
