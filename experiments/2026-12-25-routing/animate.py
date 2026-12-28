"""Render both routing replays from measured selections with librsvg and FFmpeg."""
import json
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

PAPER = '#070708'
WHITE = '#f6f5f2'
GRAY = '#bebec3'
RED = '#ff5047'
GOLD = '#eab568'
DIM = '#323236'


def render(family, data, index):
    qwen = family == 'qwen'
    title = 'Qwen4 35B A3B' if qwen else 'Gemma 4 26B A4B'
    experts = 256 if qwen else 128
    pieces = data['pieces']
    old, new = (set(data[a][index]) for a in ('stock', 'rogue'))
    assert len(old) == len(new) == 8 and min(old | new) >= 0 and max(old | new) < experts
    common = old & new
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="864" font-family="Helvetica, sans-serif">',
           f'<rect width="1240" height="864" fill="{PAPER}"/>']

    def rect(x, y, w, h, fill, r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def label(x, y, value, size, fill=WHITE, bold=False, align='start', mono=False):
        font = 'Menlo, monospace' if mono else 'Helvetica, sans-serif'
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{align}" '
                   f'font-family="{font}" font-weight="{700 if bold else 400}">{escape(str(value))}</text>')

    label(44, 51, 'ROGUE', 28, RED, True)
    label(174, 51, 'EXPERT ROUTING', 22, GRAY, True)
    label(1196, 51, f'{title}    /    Layer {data["layer"]}    /    {experts} experts', 23, WHITE, True, 'end')
    rect(44, 75, 1152, 1, DIM)
    label(44, 115, 'SAME PROMPT', 18, GRAY, True)
    label(1196, 115, f'TOKEN  {index+1:02d} / {len(pieces)}', 18, GRAY, True, 'end', True)
    sentence = ''.join(pieces)
    split = sentence.index(' How')
    for line, start, end in [(0, 0, split), (1, split+1, len(sentence))]:
        y = 159 + line * 40
        for j, letter in enumerate(sentence[start:end]):
            pos = start + j
            left = len(''.join(pieces[:index]))
            on = left <= pos < left + len(pieces[index]) and (letter != ' ' or not pieces[index].strip())
            x = 44 + j * 17
            if on:
                rect(x, y-26, 17, 33, RED)
            label(x+8.5, y, letter if letter != ' ' or not on else '·', 27, WHITE, on, 'middle', True)
    for j in range(len(pieces)):
        pitch = 1152 / len(pieces)
        rect(44 + j * pitch, 226, pitch-4, 4, RED if j == index else '#93302c' if j < index else DIM, 2)

    for center, name, picks, accent in [(304, 'Stock', old, GOLD), (936, 'Rogue', new, RED)]:
        label(center, 284, name, 34, WHITE, True, 'middle')
        rect(center-237, 307, 474, 405, '#121214', 15)
        for i in range(experts):
            x = center + (i % 16 - 7.5) * 28
            y = 509 + (i // 16 - (experts//16 - 1) / 2) * (24 if qwen else 44)
            color = WHITE if i in common else accent if i in picks else DIM
            rad = 9.6 if i in picks else 4.3
            svg.append(f'<circle cx="{x}" cy="{y}" r="{rad}" fill="{color}"/>')
        for col, expert in enumerate(sorted(picks)):
            label(center + (col-3.5)*59, 750, expert, 21, WHITE if expert in common else accent, True, 'middle', True)
    label(620, 467, 'SHARED', 19, GRAY, True, 'middle')
    label(620, 533, f'{len(common)} / 8', 51, WHITE, True, 'middle')
    label(620, 571, 'experts', 23, GRAY, False, 'middle')
    rect(44, 778, 1152, 1, DIM)
    for x, color, caption in [(46, WHITE, 'Both'), (168, GOLD, 'Stock only'), (340, RED, 'Rogue only')]:
        rect(x, 810, 16, 16, color, 8)
        label(x+26, 825, caption, 21, color, True)
    label(1196, 825, 'Expert IDs run left to right from 0. Each token selects eight.', 20, GRAY, False, 'end')
    svg.append('</svg>')
    return ''.join(svg).encode()


def animate(family, sample):
    base = Path('results') / family
    with tempfile.TemporaryDirectory() as work:
        for i in range(len(sample['pieces'])):
            subprocess.run(['rsvg-convert', '-o', f'{work}/{i:02d}.png'], input=render(family, sample, i), check=True)
        cmd = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-framerate', '5/2', '-i', work+'/%02d.png']
        palette = 'split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none'
        subprocess.run(cmd + ['-filter_complex', palette, '-loop', '0', '-final_delay', '110',
                              str(base.with_suffix('.gif'))], check=True)
        subprocess.run(cmd + ['-vf', 'fps=30,tpad=stop_mode=clone:stop_duration=0.7', '-c:v', 'libx264',
                              '-pix_fmt', 'yuv420p', '-crf', '16', '-movflags', '+faststart',
                              str(base.with_suffix('.mp4'))], check=True)


if __name__ == '__main__':
    for model, sample in json.loads(Path('results/sample.json').read_text()).items():
        animate(model, sample)
