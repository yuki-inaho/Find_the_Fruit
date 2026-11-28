# ロボット操作・軌跡形式 v1

[設計と評価条件](ADR-002-robot-benchmark.md) を参照。以下は単一環境を操作するツールの実際のインターフェースと保存形式。

## 操作

リポジトリのルートで `just install` を実行する。別の端末またはバックグラウンドでサービスを起動し、ソケットの生成を待つ。短い新規ディレクトリ名を使う。

```bash
just robot-bench serve .run-results/robot-trial --seed 42 --record-observations
```

```bash
sock=.run-results/robot-trial/control.sock
just robot-bench request "$sock" '{"op":"describe"}'
just robot-bench request "$sock" '{"op":"observe"}'
just robot-bench request "$sock" '{"op":"step","expected_tick":0,"request_id":"move-01","mode":"normalized_delta","values":[0.3,0,0,0,0,0],"ticks":3}'
just robot-bench request "$sock" '{"op":"observe"}'
just robot-bench request "$sock" '{"op":"finish"}'
```

| 操作 | 呼出し側が扱う情報 |
| --- | --- |
| `describe` | 課題文、6関節の実際の順序と可動域、物理刻み、制御周期、座標規約 |
| `observe` | 同じ tick の RGB PNG、深度 NPY と PNG プレビュー、各関節の角度と角速度、手先とカメラの姿勢、内部パラメーター、監視リンクの力 |
| `step` | 現在の観測 tick に対し、6個の正規化指令または rad の関節目標を最大15制御 tick 実行。receipt に実際の終点と終了理由を返す |
| `finish` | そのエピソードを確定し、サービスを終了 |

JSON を1行ずつローカルの Unix ソケットに送り、`{"ok":true,"result":{...}}` または `{"ok":false,"error":"..."}` を受け取る。画像パスはシミュレータ側のローカルファイル。外部のクライアントが画像を必要とする場合は、返された SHA-256 と照合してそのバイトを添付する。タイムアウト後は同じ `request_id` と同一内容で問い合わせる。同じ指令の再適用を防ぐため、セッション内で記録済みの receipt を返す。

`observe`、`step`、`finish` の結果に真偽値 `goal_reached` がある。指定果実が採点条件を満たして `outcome` が `visible` になったときだけ `true`。実行中と、接触・時間切れ・手動停止などで終わった場合は `false`。停止理由は `outcome` で区別し、実行中の `outcome` は `null`。終了後も `episode.json` の `goal_reached`、HDF5 の各遷移・エクスポート先のエピソード属性から確認できる。外側の `ok` はツール呼び出しの成否。

## エピソードの中身

| ファイル | 記録内容 |
| --- | --- |
| `episode.json` | 形式版、課題、シード、実行時の版、場面のコード・USD・テクスチャの SHA-256、時刻規約、関節名順と可動域、結果、tick 数 |
| `env.yaml` | 解決済み Isaac Lab 設定 |
| `trajectory.h5` | 初期状態と各 tick の物理状態、状態間の実際の行動、報酬、停止と採点情報 |
| `commands.jsonl` | 観測の返却結果と画像ハッシュ、指令の受理前後の記録、要求 ID と適用区間、開始からの壁時計秒 |
| `inputs/` | `observe` で返した PNG と深度 NPY。全フレームの動画は保存しない |

状態は `states/000000` から `states/{N:06d}`、行動は `transitions/000000` から `transitions/{N-1:06d}`。行動 `t` は状態 `t` から `t+1` へ適用される。物理は 60 Hz、制御は 30 Hz。時刻は整数 tick と `control_dt_s` から復元できる。終了 tick は Isaac Lab の自動リセットに入る直前の状態で保存する。

- `states/*/scene/` は Isaac Lab `InteractiveScene.get_state(is_relative=False)` の階層を保持する。関節・根元・果実の姿勢と速度に加え、植物の変形ノードの位置と速度を記録する。姿勢は `[x,y,z,qw,qx,qy,qz]`、m と rad 系。ワールド座標。
- `states/*/{world_from_base,world_from_camera,world_from_ee,intrinsics}` はワールドへの変換とカメラ行列。カメラ光学軸は右 x、下 y、前 z。深度は距離画像の光学 z［m］で、プレビューの輝度値は定量深度の代用にしない。
- tick 0 はリセット直後で、完了した物理ステップの接触サンプルがない。観測はこのとき `contact_n: null` を返す。HDF5 の状態属性 `contact_valid` で接触値の有効性を確認する。
- `transitions/*/{action_normalized,target_rad}` はリミットと速度制約を反映した実際のコマンド。属性にはネイティブ報酬と終了フラグ、ツール側の可視判定と接触を置く。無効な投影では可視率を保存せず、連続可視をリセットする。
- `--record-observations` を選んだ場合だけ、全状態に `rgb`（uint8 HWC）と `depth_m`（float32 HW）を追加する。視覚データを使わない再生や、手動観察の少ない検証ではこのオプションを省ける。

## 再生と学習データ

次のコマンドは記録済み状態を読み直し、PNG 連番を出力する。既定は元のカメラ。位置や向きを変更する場合は、`observe` の `world_from_camera` と同じ JSON 配列を `--camera-pose '[x,y,z,qw,qx,qy,qz]'` に渡す。

```bash
just robot-bench replay .run-results/robot-trial .run-results/robot-replay
ffmpeg -framerate 30 -i .run-results/robot-replay/%06d.png -pix_fmt yuv420p .run-results/robot-replay.mp4
```

`--stride` を変えた場合は `frames.json` の FPS を動画作成に使う。再描画はカメラを変更できるが、元の入力画素の証拠には `inputs/` を使う。

```bash
just robot-bench export .run-results/demonstrations.h5 .run-results/robot-trial
```

エクスポートは `data/demo_N/{obs,next_obs,actions,rewards,dones}` の HDF5 配列を作る。入力は `--record-observations` で記録した完了エピソード。複数ディレクトリを渡せる。成功デモだけを使う場合は `--success-only` を指定する。報酬とネイティブの終了、打ち切りフラグは個別に保存する。`dones` は収録区間の末尾を示すので、オフライン RL のブートストラップを決める場合はネイティブフラグとエピソードの終了理由を併用する。形式の参照先は [robomimic のデータセット仕様](https://robomimic.github.io/docs/v0.4/datasets/overview.html)。
