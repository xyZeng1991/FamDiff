#!/usr/bin/env python3
"""Stack optionA/B/C_full vertically into a comparison sheet with big A/B/C labels."""
from PIL import Image, ImageDraw, ImageFont
import matplotlib

D = '../assets'
BOLD = matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans-Bold.ttf'
REG = matplotlib.get_data_path() + '/fonts/ttf/DejaVuSans.ttf'

TARGET_W = 2400
LEFT = 400          # left label column
PAD = 40
HEAD = 92
DIV = 12

imgs = [Image.open(f'{D}/{n}_full.png').convert('RGB') for n in ('optionA', 'optionB', 'optionC')]
scaled = []
for im in imgs:
    w = TARGET_W
    h = round(im.height * w / im.width)
    scaled.append(im.resize((w, h), Image.LANCZOS))

W = LEFT + TARGET_W + PAD * 2
H = HEAD + sum(im.height for im in scaled) + PAD * 3 + DIV * 2

canvas = Image.new('RGB', (W, H), 'white')
draw = ImageDraw.Draw(canvas)

f_head = ImageFont.truetype(REG, 40)
f_big = ImageFont.truetype(BOLD, 200)
f_sub = ImageFont.truetype(REG, 30)

draw.text((PAD, 24), 'Figure 1a \u00b7 candidate layouts', font=f_head, fill='#333333')

def wrap(text, font, maxw):
    words = text.split()
    lines, cur = [], ''
    for wd in words:
        t = (cur + ' ' + wd).strip()
        if draw.textlength(t, font=font) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines

subs = ['two-body overlay + pocket strip',
        'four-body zoom-out',
        'four panels, same camera']
y = HEAD
for i, im in enumerate(scaled):
    letter = 'ABC'[i]
    cx = LEFT // 2
    cy = y + im.height // 2

    fbb = draw.textbbox((0, 0), letter, font=f_big)
    fw = fbb[2] - fbb[0]
    fh = fbb[3] - fbb[1]
    draw.text((cx - fw // 2 - fbb[0], cy - fh // 2 - fbb[1] - 55), letter,
              font=f_big, fill='#2B2B2B')

    lines = wrap(subs[i], f_sub, LEFT - 30)
    lh = 38
    ty = cy - fh // 2 - 55 + fh + 28
    for ln in lines:
        lw = draw.textlength(ln, font=f_sub)
        draw.text((cx - lw // 2, ty), ln, font=f_sub, fill='#888888')
        ty += lh

    canvas.paste(im, (LEFT + PAD, y))
    y += im.height + PAD
    if i < 2:
        draw.rectangle([LEFT, y, W - PAD, y + 2], fill='#DDDDDD')
        y += DIV

canvas.save(f'{D}/options_ABC.png')
print('options_ABC.png', canvas.size)
