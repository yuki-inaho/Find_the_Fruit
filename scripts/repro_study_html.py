"""Generate a self-contained summary from the validated three-repeat study report."""

import argparse
from html import escape
import json
from pathlib import Path


def render(report: dict) -> str:
    comparison = report['comparison']
    rows = []
    for arm, stats in report['stats'].items():
        cells = [arm]
        for group in ('low', 'middle', 'high'):
            cells.append(f"{stats['success_by_group'][group]}/16 (不明 {stats['unknown_by_group'][group]})")
        cells.extend([str(stats['contact_certain']), str(stats['contact_possible']), str(stats['contact_repetitions'])])
        rows.append('<tr>' + ''.join(f'<td>{escape(str(cell))}</td>' for cell in cells) + '</tr>')
    labels = {'adopt_rgb': 'RGBコントラストを採用', 'keep_none': '拡張なしを継続'}
    decision = labels[comparison['decision']]
    certainty = {'determinate': '基準上は判定可能', 'indeterminate': '不明な場面で判定が変わり得る'}[comparison['certainty']]
    checks = ''.join(f'<li>{escape(name)}: {"成立" if value else "不成立"}</li>'
                     for name, value in comparison['conservative_checks'].items())
    return f'''<!doctype html>
<html lang="ja"><meta charset="utf-8"><title>Find the Fruit 再現性比較</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;line-height:1.6}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:.45rem;text-align:left}}th{{background:#eef4f0}}code{{overflow-wrap:anywhere}}</style>
<h1>果実の露出・保持と画像拡張の比較</h1>
<p><strong>{escape(decision)}。</strong>{escape(certainty)}。確定成功だけを数えた平均差 {comparison['mean_difference'] * 100:+.1f} ポイント、不明を考慮した範囲 {comparison['mean_difference_lower'] * 100:+.1f}〜{comparison['mean_difference_upper'] * 100:+.1f} ポイント。</p>
<p>RTX 5090 VM、同じ PhysX、固定俯瞰 256×256 の <code>physx_surface</code> 描画。48場面を各方式で3回ずつ独立起動し、初期状態・表面・原深度を照合。3回で保持と非保持が混在した場面は不明とした。可視率は果実単独の輪郭を分母とする。</p>
<p>低／中／高は初期輪郭可視率がそれぞれ50%未満、50%以上90%未満、90%以上。低・中の候補は植物非表示時に90%以上見えるものを選んだ。低層は学習時の植物角度より広い範囲を含む。</p>
<table><thead><tr><th>方式</th><th>低：成功/16</th><th>中：成功/16</th><th>高：保持/16</th><th>接触確実</th><th>接触可能</th><th>接触した反復数/144</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>保守的な採用条件</h2><ul>{checks}</ul>
<p>物理計算は同一初期状態でも結果が変わる場合がある。3回の一致は決定論の証明ではない。少数seed・単一植物・短時間学習であり、論文の成績や実機への転移は示していない。接触の分類と実機校正は別作業。</p>
<p>試行表 SHA256: <code>{escape(report['manifest_sha256'])}</code>。<a href="study-report.json">全件の集計 JSON</a>、<a href="study-evaluation/">原試行</a>と、そこに記録した試行・モデルのハッシュを参照。</p></html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.open('x') as stream:
        stream.write(render(json.loads(args.report.read_text())))
    print(args.output)
