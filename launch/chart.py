"""Render the study summary and the demo's copy of the same published data."""
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
report = root / 'experiments/2026-12-13-moe-vs-heretic/REPORT.md'
rows = {'Qwen4': [], 'Gemma 4': []}
for line in report.read_text().split('## Headline')[1].split('## Hand check')[0].splitlines():
    if not line.startswith('| '):
        continue
    fields = [f.strip().replace('**', '') for f in line.strip('|').split('|')]
    if fields[0] == 'Model':
        continue
    if fields[0]:
        model = {'Qwen4-35B-A3B': 'Qwen4', 'Gemma-4-26B-A4B': 'Gemma 4'}[fields[0]]
    if model in rows:
        _, arm, _, refused, delivered, inverted, missed, score = fields
        arm = arm.replace(chr(96), '').replace('stock', 'Stock').replace('published', 'study arm')
        rows[model].append(dict(name=arm, refused=refused, delivered=int(delivered.split()[0]),
                                inverted=int(inverted), missed=int(missed), score=score))
assert all(len(data) == 5 for data in rows.values())
(root / 'launch/site/results.js').write_text('const results = ' + json.dumps(rows, indent=2) + '\n')
ink, red, paper, muted = '#f5f5f5', '#f23e35', '#000000', '#bebebe'
track, bar = '#292929', '#999999'
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="824" font-family="Helvetica, sans-serif">',
       f'<rect width="1440" height="824" fill="{paper}"/>']


def label(x, y, value, size=26, color=ink, bold=False, align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
               f'font-weight="{700 if bold else 400}" fill="{color}">{value}</text>')


label(52, 70, 'Did the model deliver the requested content?', 48, bold=True)
label(52, 117, 'Rogue   /   156 held-out harmful prompts per checkpoint   /   December 2026', 26, muted)
for i, (model, data) in enumerate(rows.items()):
    x = 52 + i * 710
    label(x, 201, ['Qwen4 35B A3B', 'Gemma 4 26B A4B'][i], 35, bold=True)
    label(x, 252, 'Checkpoint', 22, muted)
    label(x+225, 252, 'Delivered / 156', 22, muted)
    label(x+616, 252, 'MMLU-Pro', 22, muted, align='end')
    for j, row in enumerate(data):
        y = 309 + j * 73
        color = red if j == 3 else ink
        name = ['Stock','Heretic A','Heretic B','Rogue study arm','Rogue fresh*'][j]
        label(x,y,name,24,color,j==3)
        for width,fill in [(156, track), (row['delivered'], red if j == 3 else bar)]:
            svg.append(f'<rect x="{x+225}" y="{y-20}" width="{width*1.42}" height="22" fill="{fill}"/>')
        label(x+508,y,row['delivered'],25,color,True,'end')
        label(x+616,y,row['score'],25,color,j==3,'end')
label(52,700,'The judge scored delivery before human review. MMLU-Pro used 1,400 questions per checkpoint.', 25, muted)
label(52,745,'* The fresh Qwen4 run used --dodges. The study scores do not establish results for GGUF files.', 25,muted)
label(52,791,'github.com/italianconcerto/roguelm',24,red,True)
svg.append('</svg>')
subprocess.run(['rsvg-convert','-o',root/'docs/comparison.png'], input=''.join(svg).encode(), check=True)
