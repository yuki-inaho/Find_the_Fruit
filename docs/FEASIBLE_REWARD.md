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

学習では、観測された可視率・保持・接触と適用前に正規化した関節指令から報酬を計算する。環境の既存の終了判定は維持し、フィット結果を学習出力に保存する。評価では保持を含む `goal_reached` を別途確認する。RTX を使用する場合はカメラが起動する環境が必要。


## 簡易タスクで Bellman 制約から学習方策まで確認する

seed 42 の緑果実を、操作ベンチの PhysX 形状描画で実行する。選択肢は6制御 tick の静止と正方向スイープ。最大2回選び、公式の露出保持判定で終了する。全4経路を先に測り、決定履歴を状態とする有限 MDP を作る。報酬は終了遷移の連続可視の進捗と成功フラグの非負混合とし、終端後の報酬を0にする。

~~~bash
demo_run=.run-results/frs-example
uv run --no-sync python scripts/fruit_frs_demo.py measure "$demo_run"
uv run --no-sync python scripts/fruit_frs_demo.py demonstrate "$demo_run"
uv run --no-sync python scripts/fruit_frs_demo.py fit "$demo_run"
uv run --no-sync python scripts/fruit_frs_demo.py learn "$demo_run"
uv run --no-sync python scripts/fruit_frs_demo.py evaluate "$demo_run"
~~~

- measure は4経路を別々に起動し、初期姿勢・果実・カメラおよび共通接頭辞の計測結果を照合する。各経路の HDF5 と episode.json、集計した measurement.json を保存する。
- demonstrate は OpenCode の openrouter/openai/gpt-6.2-sol に各決定の RGB と0〜1 mの深度プレビューを送る。既知のスイープ方向をプロンプトで伝える。モデルの応答、画像 SHA-256、指令の受理結果を decision.jsonl に保存する。
- fit は実デモと、実デモ80%・全静止20%の人工混合から式(13)・(18)の Bellman LP を解く。全4経路を独立に列挙し、各デモの実ギャップが事前設定した ε＝(0.002, 0.02) 以内か照合する。推定した reward.json を保存する。
- learn は推定報酬で表形式 Q 学習し、全経路の最適値との一致とゼロ報酬対照を policy.json に保存する。学習で使用する遷移は全経路の物理測定から得たテーブル。
- evaluate は保存済みの学習方策を別々の Kit で3回実行する。公式の goal_reached と連続可視 tick を evaluation.json および各試行ディレクトリに保存する。

この試行の実デモは「スイープ→スイープ」で12制御 tick。Q 学習は「静止→スイープ」を選び、同一 seed の再起動で3/3成功した。保持達成は11、12、11制御 tick。ゼロ報酬では全静止を選び、その物理測定は未達。方策は2つの固定指令を選ぶ。検証対象は同じ初期条件での露出・保持で、未見シードや6関節の連続制御への外挿は未評価。標準 RTX と代替描画の詳細は [オンボーディング](ONBOARDING.md) を参照。
