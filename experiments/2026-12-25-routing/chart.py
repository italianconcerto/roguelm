"""Generate the shareable summary using the same CSV data as the explorer."""
import subprocess

from explore import data

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="966" font-family="Helvetica, sans-serif">',
       '<rect width="1440" height="966" fill="#060606"/>']
white, red, muted, gold = '#f5f5f5', '#ff5047', '#bebebe', '#d5a35b'
colors = dict(stock=white, rogue=red, heretic=gold)


def label(x, y, text, size, color=white, bold=False, align='start'):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
               f'font-weight="{700 if bold else 400}" fill="{color}">{text}</text>')


def line(x, y, end, color, width=1):
    svg.append(f'<path d="M{x} {y} H{end}" stroke="{color}" stroke-width="{width}"/>')


def panel(x, y, rows, key, low, ticks):
    last = len(rows['stock']) - 1
    for v in ticks:
        pos = y + 184 * (1 - v) / (1 - low)
        label(x-14, pos+7, f'{v:.0%}', 18, muted, align='end')
        line(x, pos, x+560, '#393939')
    for i in [*range(0, last-1, 5), last]:
        label(x + i * 560 / last, y+212, str(i), 18, muted, align='middle')
    for arm in ['stock', 'heretic', 'rogue']:
        values = [r[key] for r in rows[arm]]
        assert min(values) >= low
        coords = ' '.join(f'{x + 560 * j / last:.2f},{y + 184 * (1-v) / (1-low):.2f}' for j, v in enumerate(values))
        dash = 'stroke-dasharray="7 5"' if arm == 'stock' else ''
        svg.append(f'<polyline points="{coords}" {dash} fill="none" stroke="{colors[arm]}" '
                   'stroke-width="3.5" stroke-linejoin="round"/>')


label(54, 54, 'ROGUE   /   MoE ROUTING', 23, red, True)
label(54, 115, 'Do the same tokens reach the same experts?', 52, bold=True)
label(54, 158, '80 benign prompts   /   Same input IDs within each family   /   Prompt tokens only', 25, muted)
for x, arm in [(865, 'stock'), (1022, 'heretic'), (1200, 'rogue')]:
    line(x, 45, x+50, colors[arm], 5)
    label(x+63, 53, arm.title(), 24, colors[arm], True)
for x, family, title in [(55, 'qwen', 'Qwen4 35B A3B'), (755, 'gemma', 'Gemma 4 26B A4B')]:
    rows = data(family)
    label(x, 230, title, 34, bold=True)
    label(x, 274, 'Average top-8 overlap with stock', 23, muted)
    for offset, arm in [(0, 'rogue'), (258, 'heretic')]:
        mean = sum(r['retained'] for r in rows[arm]) / len(rows[arm])
        label(x+offset, 316, f'{arm.title()}  {mean:.2%}', 29, colors[arm], True)
    panel(x+67, 349, rows, 'retained', .4, [1, .8, .6, .4])
    label(x, 620, 'Share of tokens selecting the busiest expert', 23, muted)
    panel(x+67, 651, rows, 'busiest_token_fraction', 0, [1, .75, .5, .25, 0])
label(55, 911, 'Horizontal axis shows decoder layer. Each token selects eight experts. Overlap ignores their order.', 22, muted)
label(55, 945, 'Public BF16 checkpoints, including community Heretic releases. This measures routing during prefill only.', 22, muted)
svg.append('</svg>')
subprocess.run(['rsvg-convert', '-o', 'results/routing.png'], input=''.join(svg).encode(), check=True)
