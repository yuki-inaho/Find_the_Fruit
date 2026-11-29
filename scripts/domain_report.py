"""Recompute the domain-randomization measurements and write an offline HTML report."""

import argparse
from base64 import b64encode
from hashlib import file_digest
from html import escape
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

RUNS = {"probe-a": 42, "probe-b": 42, "probe-c": 43}
FACTORS = {
    "light_intensity": "照明だけ変更",
    "background_texture": "背景テクスチャだけ変更",
    "leaf_color": "葉の色調だけ変更",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def image_html(data: np.ndarray, label: str) -> str:
    out = BytesIO()
    Image.fromarray(data).save(out, format="PNG")
    image = b64encode(out.getvalue()).decode("ascii")
    caption = escape(label)
    return f'<figure><img src="data:image/png;base64,{image}" width="256" height="256" alt="{caption}"><figcaption>{caption}</figcaption></figure>'


def summarize_probe(root: Path, report: dict[str, Any]) -> dict[str, Any]:
    with np.load(root / "frames.npz", allow_pickle=False) as data:
        depth, policy, scoring = (data[k] for k in ("raw_depth_m", "policy_depth_m", "scoring_depth_m"))
        valid = np.isfinite(depth) & (depth > 0)
        assert np.array_equal(scoring, np.where(np.isfinite(depth), depth, 0))
        assert np.array_equal(scoring[~valid], policy[~valid])
        usable_pixels, noise_rmse_m = [], []
        for expected, feed, mask in zip(depth, policy, valid, strict=True):
            count = int(mask.sum())
            assert count > 0
            rmse = float(np.sqrt(np.mean(np.square(feed[mask] - expected[mask], dtype=np.float64))))
            assert rmse > 0
            usable_pixels.append(count)
            noise_rmse_m.append(rmse)
        rgb = data["rgb"]
        appearance_changed_pixels = {}
        for field in FACTORS:
            changed = np.any(rgb != data[f"{field}_rgb"], axis=-1).sum(axis=(1, 2))
            assert np.all(changed > 0)
            assert np.array_equal(depth, data[f"{field}_depth_m"])
            assert changed.tolist() == report["appearance_pairs"][field]["changed_pixels"]
            appearance_changed_pixels[field] = changed.tolist()
        before, after = data["fruit_local_before_m"], data["fruit_local_after_env1_reset_m"]
        assert np.array_equal(before[0], after[0])
        assert not np.array_equal(before[1], after[1])
        assert report["score_from_cache"] == report["score_recomputed_from_raw"]
        return {
            "seed": report["seed"],
            "valid_depth_pixels": usable_pixels,
            "noise_rmse_m": noise_rmse_m,
            "appearance_changed_pixels": appearance_changed_pixels,
            "scoring_depth_equal": True,
            "score_from_cache": report["score_from_cache"],
            "fruit_x_before_m": before[:, :, 0].tolist(),
            "fruit_x_after_env1_reset_m": after[:, :, 0].tolist(),
        }


def check_smokes(root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for run in ("smoke", "baseline-smoke"):
        assert int((root / f"{run}.exit").read_text()) == 0
        summary = read_json(root / run / "smoke.json")
        assert (summary["environments"], summary["steps"], summary["deformable_stalks"]) == (2, 32, 7)
        assert 0 < summary["max_parameter_delta"] < float("inf")
        assert (root / run / "policy.pt").stat().st_size > 0
        assert (root / run / "domain_conditions.json").exists() == (run == "smoke")
        result[run] = summary
    return result


def render_report(root: Path, reports: dict[str, Any], summary: dict[str, Any]) -> str:
    reference = reports["probe-a"]
    first = summary["probes"]["probe-a"]
    pictures = []
    with np.load(root / "probe-a" / "frames.npz", allow_pickle=False) as data:
        for index in range(2):
            figures = [image_html(data["rgb"][index], "抽選条件のフレーム")]
            figures.extend(image_html(data[f"{key}_rgb"][index], label) for key, label in FACTORS.items())
            raw = data["raw_depth_m"][index]
            valid = np.isfinite(raw) & (raw > 0)
            grey = np.rint(np.clip(np.where(valid, raw, 0), 0, 1) * 255).astype(np.uint8)
            error = np.zeros_like(raw)
            error[valid] = np.abs(data["policy_depth_m"][index][valid] - raw[valid])
            heat = np.rint(np.clip(error / 0.024, 0, 1) * 255).astype(np.uint8)
            figures += [image_html(grey, "無雑音深度 · 0〜1 m"), image_html(heat, "方策深度の絶対誤差 · 0〜24 mm")]
            pictures.append(f"<h3>環境 {index}</h3><div class=frames>{''.join(figures)}</div>")

    applied = []
    for index, row in enumerate(reference["environments"]):
        usd, physx = row["usd"], row["physx"]
        modulus = next(iter(physx["youngs_modulus_pa"].values()))
        rgb_change = " / ".join(str(first["appearance_changed_pixels"][k][index]) for k in FACTORS)
        before = ", ".join(f"{x:.4f}" for x in first["fruit_x_before_m"][index])
        after = ", ".join(f"{x:.4f}" for x in first["fruit_x_after_env1_reset_m"][index])
        applied.append(
            f'<tr><th>{index}</th><td>{usd["light_intensity"]:.1f}</td>'
            f'<td>{escape(usd["background_texture"])}</td><td>{usd["plant_yaw_deg"]:.2f}°</td>'
            f'<td>{modulus / 1e6:.1f} MPa</td><td>{physx["effort_limits_nm"][0]:.2f} N·m</td>'
            f'<td>{rgb_change}</td><td>{first["noise_rmse_m"][index] * 1000:.2f} mm</td>'
            f"<td>{before} → {after}</td></tr>"
        )
    delta = summary["smokes"]["smoke"]["max_parameter_delta"]
    control_delta = summary["smokes"]["baseline-smoke"]["max_parameter_delta"]
    repeat_pixel_delta = summary["same_seed_max_delta_in_appearance_counts"]

    return f"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Find the Fruit：無作為化の最小実証</title>
<style>
:root {{color-scheme:light; background:#eef2ed; color:#132620; font:16px/1.6 system-ui,sans-serif;}}
body {{margin:0;}} main {{max-width:1120px; margin:auto; padding:clamp(1rem,4vw,3.5rem);}}
header {{border-bottom:2px solid #597b64; padding-bottom:1.1rem;}}
h1 {{font-size:clamp(2rem,5vw,3.4rem); line-height:1.14; margin:.25rem 0;}}
h2 {{font-size:1.45rem; margin-top:2rem;}} h3 {{margin-bottom:.5rem;}}
p {{max-width:82ch;}} .table {{overflow:auto;}}
table {{border-collapse:collapse; min-width:840px; width:100%; font-variant-numeric:tabular-nums; background:#fff;}}
th, td {{padding:.55rem .6rem; border-bottom:1px solid #c5d3c8; text-align:left;}}
thead {{background:#d9e9dd;}}
.frames {{display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:.8rem;}}
figure {{margin:0; min-width:0;}} img {{width:100%; height:auto; display:block; border-radius:.3rem;}}
figcaption {{font-size:.85rem; margin:.25rem 0;}} a {{color:#175b3a;}} code {{overflow-wrap:anywhere;}}
pre {{overflow:auto; background:#e0eae1; padding:.8rem;}}
</style></head><body><main>
<header><p>Find_the_Fruit · Issue #2</p>
<h1>無作為化の最小実証</h1>
<p>同梱植物1種類、2並列環境。GPU PhysX のライブ状態から固定俯瞰 RGB-D を取得し、抽選した設定と適用値を照合しました。</p></header>
<section><h2>実測の結果</h2>
<p>seed 42 の2回で場面条件と適用値が一致し、seed 43 で場面条件が変わりました。全7部位のヤング率と6制御関節のトルク上限を PhysX API から読み戻しました。表は seed 42 の1回目を示します。同じ seed の再取得における差分画素数の最大差は {repeat_pixel_delta} 画素です。</p>
<div class=table><table><thead><tr><th>環境</th><th>光強度</th><th>背景</th><th>植物 yaw</th><th>ヤング率</th><th>上限</th><th>差分画素<br>光 / 背景 / 葉</th><th>深度 RMSE</th><th>果実 x m<br>部分リセット前 → 後</th></tr></thead>
<tbody>{''.join(applied)}</tbody></table></div>
<p>画素数の分母は各画像 65,536。深度 RMSE の母数は各画像の有限・正の画素（環境0は {first['valid_depth_pixels'][0]:,}、環境1は {first['valid_depth_pixels'][1]:,}）。無雑音深度は3つの外観対照で完全一致。方策のみへ雑音を注入した実行の報酬は、無雑音深度から計算した報酬と一致しました。</p></section>
<section><h2>同じ物理状態の RGB-D 対照</h2>
<p>光・背景・葉色を一つずつ変えた再描画です。各環境の同じ姿勢で比較し、画角と深度は固定しています。深度画像の欠測は黒で表示します。</p>
{''.join(pictures)}</section>
<section><h2>短い PPO と再実行</h2>
<p>オプトインの2環境 × 32制御更新は終了0。観測は [2, 256, 256, 5]、計測した方策パラメーターの最大差は {delta:.8f}。
既定 short の同じ描画による回帰も終了0（最大変化 {control_delta:.8f}）。これらは実行とパラメーター更新の確認です。64遷移の smoke から学習効率や実機での成功率は判定していません。</p>
<pre>bash scripts/headless.sh --domain-probe --physics-camera --seed 42 --output .run-results/issue2-repeat
just train --profile domain_demo --physics-camera --smoke --seed 42
uv run --no-sync python scripts/domain_report.py --results .run-results/issue2-domain</pre>
<p>全3試行と既定対照の再現手順は <code>docs/DOMAIN_RANDOMIZATION.md</code>。原記録は <code>probe-*/probe.json</code>、
<code>probe-*/frames.npz</code>、<code>smoke/</code>、<code>baseline-smoke/</code>、集計値は <code>comparison.json</code>。</p></section>
<section><h2>適用範囲と著者に確認する事項</h2>
<p>Isaac Sim 5.1 と Isaac Lab 2.3.2 の公開版環境を使用。画像は <code>physx_surface</code> で取得しました。
背景は同梱テクスチャを地面に平面写像し、光の効果は RGB ゲインで近似。USD の背景依存・照明・葉の設定はステージから確認済みで、ネイティブ RTX の画素確認は未実施です。</p>
<p>今回の範囲・分布・更新頻度は公開実装の検証用に定めました。著者環境のソース・分布・更新頻度・論文結果に使った重みと背景画像は引き続き照合に必要です。
<a href="https://github.com/nitesh-subedi/Find_the_Fruit/issues/2">上流 Issue #2</a> · <a href="https://arxiv.org/html/2505.16547v3">論文 v3</a></p></section>
</main></body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    reports, probes = {}, {}
    for name, seed in RUNS.items():
        assert int((args.results / f"{name}.exit").read_text()) == 0
        report = read_json(args.results / name / "probe.json")
        assert (report["status"], report["renderer"], report["seed"]) == ("passed", "physx_surface", seed)
        reports[name] = report
        probes[name] = summarize_probe(args.results / name, report)
    a, b, c = (reports[name]["environments"] for name in RUNS)
    assert a == b and a != c
    repeat_pixel_delta = max(
        abs(x - y)
        for factor in FACTORS
        for x, y in zip(
            probes["probe-a"]["appearance_changed_pixels"][factor],
            probes["probe-b"]["appearance_changed_pixels"][factor],
            strict=True,
        )
    )
    with Path("uv.lock").open("rb") as lock:
        checksum = file_digest(lock, "sha256").hexdigest()
    summary = {
        "renderer": "physx_surface",
        "uv_lock_sha256": checksum,
        "same_seed_conditions_and_readbacks_equal": True,
        "different_seed_conditions_differ": True,
        "same_seed_max_delta_in_appearance_counts": repeat_pixel_delta,
        "probes": probes,
        "smokes": check_smokes(args.results),
    }
    html = render_report(args.results, reports, summary)
    (args.results / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (args.results / "index.html").write_text(html, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
