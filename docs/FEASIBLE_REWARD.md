# 操作軌跡から報酬を推定する

[Kim et al. の論文](https://arxiv.org/html/2605.30903v1) の式 (12) と (18) を、同一シード・同一タスク・同一シーンの記録済みロールアウトに適用する。各デモの割引特徴量と比較集合の全軌跡との差から、デモごとの許容ギャップを線形制約にする。制約を満たす重みの中から、デモ平均と基準軌跡のリターン差を最大にする重みを選ぶ。

比較集合は指定したデモと基準軌跡。全方策にわたる最適リターンや Bellman 制約は推定しないため、論文の回復保証は適用されない。各エピソードの最終 tick 以降は特徴量ゼロとして扱う。重みは非負で合計が1。特徴量は指定果実の可視率、連続可視が保持条件に達したか、関節指令の負の RMS、接触の負の指標。投影が無効な tick の可視率はゼロ。重みが一意になる保証はない。

## 入力と実行

同じ緑の果実を対象に、同じ初期シードで記録された OpenCode＋GPT-6.2 Sol の操作エピソードと、比較用の低成績エピソードを用意する。エピソードは [操作ベンチの形式](TRAJECTORY_FORMAT.md) の `episode.json` と `trajectory.h5` を含む完了済みディレクトリ。アクションは実際に適用した正規化指令を使う。可視・接触の対応を復元できるよう、操作ログと軌跡を一緒に保持する。

フィット用 JSON の例を次に示す。パスは JSON ファイルからの相対指定。数値は入力形式の例。実験では許容ギャップの根拠を記録する。

```json
{
  "discount": 0.99,
  "hold_steps": 10,
  "minimum_baseline_gap": 0.01,
  "demonstrators": [
    {"episode": "demo-a", "source": "OpenCode / GPT-6.2 Sol", "epsilon": 0.05},
    {"episode": "demo-b", "source": "OpenCode / GPT-6.2 Sol", "epsilon": 0.08}
  ],
  "baseline": {"episode": "baseline", "source": "no-op"}
}
```

```bash
uv run --no-sync python -m find_the_fruit.feasible_reward fit.json fitted-reward.json
just train --profile short --fitted-reward fitted-reward.json
```

フィットは CPU 上で実行できる。出力には重み、各デモの観測ギャップ、基準との差、元軌跡の SHA-256 が入る。比較に使う軌跡が同一条件で、描画方式が一致することを検証する。基準を選んだ理由と成功・失敗は個別に記録する。`minimum_baseline_gap` を省略すると、基準との差は目的関数だけに使う。フィットが実行不能なら入力の許容ギャップと基準との差を確認する。

物理形状から描画したエピソードで推定した場合、学習コマンドにも `--physics-camera` を指定する。

学習では、観測された可視率・保持・接触と適用前に正規化した関節指令から報酬を計算する。環境の既存の終了判定は維持し、フィット結果を学習出力に保存する。評価では保持を含む `goal_reached` を別途確認する。RTX カメラが起動する環境が必要。
