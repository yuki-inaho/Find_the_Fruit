# 植物・外観・深度の無作為化

`domain_demo` は、既存の Find_the_Fruit 環境を使って無作為化の適用を検証するプロファイルです。既定の `train` と `short` では無効です。論文 v3 の無作為化の対象と、上流が確認を求めている外観・ノイズの設定を公開版で実行できる形にしました。以下の数値と頻度は実証用に選んだ値です。 [論文 v3](https://arxiv.org/html/2505.16547v3) · [上流 Issue #2](https://github.com/nitesh-subedi/Find_the_Fruit/issues/2)

| 対象 | 設定／分布 | 適用 |
| --- | --- | --- |
| 照明 | USD intensity の一様分布 2200〜3800。白色と光源位置は既定値 | 環境生成時、環境別 |
| 背景テクスチャ | 同梱の苔と樹皮の base-color 画像を等確率で選ぶ | 環境生成時、環境別 |
| 葉色 | RGB (0.21, 0.42, 0.12) または (0.32, 0.37, 0.11) を等確率で選ぶ | 環境生成時、環境別の USD シェーダ |
| 植物の向き | z 軸周り −12〜+12 ° の一様分布 | 変形体の作成前、環境別 |
| 物性 | ヤング率 500〜800 MPa の一様分布 | 環境生成時、同一環境の全7部位に同値を適用 |
| 駆動 | トルク上限 700〜1000 N·m の一様分布 | アクチュエーター初期化後、環境別の6制御関節 |
| 果実 | 同梱場面の2候補から等確率でターゲットを選び、各 x に 0〜0.15 m の一様な変位を加える | 試行開始時、環境別 |
| 方策深度 | 光軸深度の有効画素に標準偏差 0.008 m の独立ガウス雑音 | 各制御観測、環境別。無雑音深度は従来の採点経路に保持 |

生成条件は master seed と環境 ID、果実は試行番号、深度はさらに制御更新番号で決まります。部分リセットで他環境の果実乱数は進みません。学習成果物は `domain_conditions.json` に生成条件と雑音の標準偏差を保存します。環境生成時の値はその環境の生存期間中に維持します。

## 再実行

ロック済み Linux/CUDA 環境の準備はオンボーディングを参照してください。以下は接触面から描く `physx_surface` の実証です。背景画像は平面への貼り付け、照明は RGB ゲインで近似します。 [オンボーディング](ONBOARDING.md)

```bash
(
set -euo pipefail
mkdir -p .run-results
result="$(mktemp -d .run-results/issue2-domain.XXXXXXXX)"
record() {
    local name=$1 status
    shift
    if "$@" > "$result/$name.log" 2>&1; then status=0; else status=$?; fi
    printf '%d\n' "$status" > "$result/$name.exit"
    return "$status"
}
for run in a:42 b:42 c:43; do
    name="probe-${run%:*}"
    seed="${run#*:}"
    record "$name" timeout --kill-after=10s 240s bash scripts/headless.sh --domain-probe \
        --physics-camera --seed "$seed" --output "$result/$name"
done
mkdir "$result/smoke" "$result/baseline-smoke"
record smoke timeout --kill-after=10s 600s just train --profile domain_demo \
    --physics-camera --smoke --seed 42 --output "$result/smoke"
record baseline-smoke timeout --kill-after=10s 600s just train --profile short \
    --physics-camera --smoke --seed 42 --output "$result/baseline-smoke"
uv run --no-sync python scripts/domain_report.py --results "$result"
printf '%s\n' "$result"
)
```

各 `probe.json` は抽選値、USD の実値、PhysX のヤング率・トルク上限を記録します。 `frames.npz` には RGB、光軸深度、方策深度、採点用深度、カメラ校正、全7部位の状態、果実のリセット前後を保存します。外観の対照は同じ物理状態を光、背景、葉色のいずれか一つを変えて再描画します。 `comparison.json` と `index.html` は記録から差分を再計算します。終了コードが非ゼロの場合は該当ログで段階を確認し、新しい結果フォルダーで再試行してください。

この短い試験で確認できる範囲は、外観が RGB に現れること、物理条件の適用、雑音の入力経路、同シード時の設定再現、PPO の重み更新です。ネイティブ RTX の画像は別の実行が必要です。論文の学習条件と実機成績の照合には、著者の実験ソース・設定・資産・重みが必要です。

## 方策入力の拡張を一つずつ比較する

場面の無作為化は `domain_randomization`、方策入力は Hydra の `augmentation` グループで指定する。場面条件を固定しても後者だけを切り替えられる。指定を省いた場合、既存の `domain_demo` は独立深度雑音、通常の `train` と `short` は拡張なしになる。各モードの設定値を `experiment.yaml` に保存する。

| 選択 | 変わる方策入力 | 検証用の既定値 |
| --- | --- | --- |
| `none` | すべてのチャネルを保持 | 対照 |
| `depth_iid` | 有効な光軸深度に独立ガウス雑音 | `augmentation.depth_std_m=0.008` |
| `depth_field` | 粗いガウス乱数の格子を双線形補間し、画像全体のRMSを指定値に合わせて有効深度に加算 | `augmentation.grid_spacing_px=8`、`augmentation.depth_std_m=0.008` |
| `rgb_contrast` | 中心化済みRGBに1枚あたり共通の一様な倍率を掛け、各値を[-1,1]に制限 | `augmentation.contrast_radius=0.2` で倍率0.8〜1.2 |

例として `just train --profile domain_demo --physics-camera --set augmentation=depth_field --set augmentation.grid_spacing_px=16 --seed 42`。環境・試行・制御更新が同じなら変換の乱数も同じ。採点用深度・マスク・関節値・物理条件はこの選択の影響を受けない。同じセル内で複数画素の誤差を相関させる方法は Dex-Net 2.0 の加算成分を参考にした。RGBの操作は視覚RLで比較された測光変換を1要因に限定したもの。どちらも本VM用の強度で、RealSense の較正値は別途必要。[Dex-Net 2.0 §IV](https://goldberg.berkeley.edu/pubs/dex-net-2.0-Camera-Ready-RSS-2017.pdf) · [RAD](https://proceedings.neurips.cc/paper_files/paper/2020/file/e615c82aba461681ade82da2da38004a-Paper.pdf)

### 固定フレームと閉ループの再実行

リポジトリルートから Bash で実行する。上の再実行手順で生成した3つの probe と `comparison.json` を含むディレクトリを第1引数で指定する。評価は同じ GPU PhysX の固定俯瞰から得た256×256の `physx_surface` 画像を使う。8チェックポイントの保存に約4.1 GiB、Kit・評価記録にも追加の空きが必要。

```bash
probe_result=.run-results/issue2-domain.EXAMPLE  # 上の手順が表示したパス
bash scripts/augmentation_ablation.sh "$probe_result"
```

`replay.json` は固定入力での照明・背景・葉色の対照および4方式の観測効果。`training.json` は学習seed 42/43 各4方式の初期重み、保存重みと更新量。`ablation.json` は評価seed 101/102 各2環境における全8方策・ゼロ行動対照の初期値と終了理由で、同一場面を各方式が共有する。各評価の `depth.npz` と `trials.json` から `uv run --no-sync python scripts/augmentation_report.py "$result"` で再集計できる（`result` は実行開始時に表示されるディレクトリ）。短い学習1更新に対するパイロット比較である。

評価はチェックポイントの標準化状態を復元し、RGB-D に拡張を加えず、入力マスクをゼロにしてから標準化、平均行動を[-1,1]へ制限する。対象を単独描画した輪郭の各画素で、全面描画と光軸深度が10 µm以内なら可視と数える。輪郭の画面端接触・投影なし・輪郭内の欠測は無効。接触なしに90%以上を10制御更新保持したときに達成とする。初期画像は持続回数に含めず、最初の試行の自動初期化直前までを記録する。訓練の正方形領域による既存報酬、論文の単一果実の実機試験とは指標が異なる。モデルが達成しても同じ初期条件でゼロ行動が達成する場合はそちらの結果も参照する。[Find the Fruit v3](https://arxiv.org/html/2505.16547v3)

補助対照では `train-42-none` の同じ重みと標準化で4場面を再実行し、ゼロマスク反復と、推論時にのみ正解マスクを渡した場合（`--provide-mask`）を比較する。集計の `fixed_weight_controls` に各場面の初回6軸指令のRMSE、終了理由と更新数が入る。正解マスク条件では同じ初回観測も二度推論し、マスクだけを変えた指令差を記録する。主比較の36試行とは別の8試行である。


### 短時間の機能検収

同じ光軸深度を保った18組の対照で、照明・背景・葉色がRGBに反映された。6枚の保存画像に適用した独立深度雑音と空間相関深度雑音の実測RMSはどちらも約8 mmで、隣接画素の誤差相関はそれぞれほぼ0、約0.98だった。RGBコントラストは深度を保ったまま中心化RGBを変えた。4条件×2 seedの短いPPOは8本とも方策を更新・保存した。

`audit_sim` では現時刻の無雑音深度と40×40の対象領域を使い、欠測や空領域による誤成功を防ぐ。報酬と終了が同じ制御更新の採点を共有する。部分リセットでは対象環境の全7部位の状態と初期描画を戻す。次の物理更新には再実行間でばらつきが観測された。短い動作確認は次のコマンドで行える。

```bash
mkdir -p .run-results
result="$(mktemp -d .run-results/issue2-audit.XXXXXXXX)"
just train --profile audit_sim --physics-camera --smoke --seed 42 --output "$result"
```

修正後の輪郭評価で、保存済み8方策とゼロ行動を同じ4場面で再評価した。36試行は19件が保持、17件が32更新の時間上限に達した。初期可視率90%未満の2場面に限ると、9条件で延べ2/18件が露出・保持に達した。追加の48場面を用いる性能比較は学習を1/10本完了した時点で終了し、評価は未実施。RGB拡張による成功率向上は未判定。学習中は正解マスクを供給し、輪郭評価では標準化前にゼロを入れた。固定俯瞰256×256と6軸の観測・制御は公開実装の仕様に沿う。ここで使った `physx_surface` 描画、短い学習、同梱植物の結果で、論文の学習規模や実機成績との同等性は評価していない。

OpenCode経由のGPT-6.2 Solによる実演では、同じseedで成功した12遷移と未達の13遷移を収録した。成功回では先行試行で有効だった操作方向をモデルに伝えた。25遷移で送信したRGB・深度プレビュー、モデル応答、実際に適用した6軸指令、次状態を照合し、模倣学習用HDF5への出力も確認した。実演から推定した報酬による短いPPOは動作済みで、保存したAdam・AMUSE方策は各1回の再評価で保持未達。行動模倣の学習と未知場面での評価は今後の検証項目。[記録と出力形式](TRAJECTORY_FORMAT.md)・[報酬推定](FEASIBLE_REWARD.md)
