#!/usr/bin/env python3
"""Static explainer for --max-num-batched-tokens (chunked prefill).

Four users are already getting answers (1 token per round each). A new user arrives
with a 12-token prompt. Each round has a token limit. We pretend every token costs 1 ms,
so a round lasts as many ms as it has tokens. The image shows the same work with a
limit of 8 and of 16, as rounds on a timeline.

Usage:
    python3 scripts/diagrams/chunked_prefill_diagram.py OUTPUT_DIR
Writes chunked-prefill-summary.png.
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (14, 20, 27)
FG = (236, 240, 244)
MUTED = (140, 152, 166)
DIM = (52, 63, 76)
PANEL = (22, 31, 41)
BLUE = (42, 120, 214)     # answer tokens (writers)
ORANGE = (242, 165, 65)   # prompt tokens being read
RED = (232, 93, 93)

FONT_DIR = "/usr/share/fonts/opentype/inter"
_fonts = {}


def font(size, weight="Regular"):
    key = (size, weight)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(os.path.join(FONT_DIR, f"Inter-{weight}.otf"), size)
    return _fonts[key]










# ---------------------------------------------------------------- simulation
USERS = ["A", "B", "C", "D"]
START_ANSWERS = {"A": 3, "B": 5, "C": 2, "D": 4, "E": 0}
PROMPT = 12
N_ROUNDS = 5


def simulate(limit):
    answers = dict(START_ANSWERS)
    read, e_writing, clock = 0, False, 0
    rounds = []
    for _ in range(N_ROUNDS):
        writers = USERS + (["E"] if e_writing else [])
        w = len(writers)
        p = min(limit - w, PROMPT - read)
        ms = w + p
        rounds.append(dict(writers=writers, w=w, p=p, ms=ms, start=clock,
                           read_before=read, answers_before=dict(answers)))
        for u in writers:
            answers[u] += 1
        read += p
        clock += ms
        finished_prompt = read == PROMPT and not e_writing
        if finished_prompt:
            answers["E"] += 1
            e_writing = True
        rounds[-1].update(answers_after=dict(answers), read_after=read, end=clock,
                          e_first=finished_prompt)
    return rounds


TL_X0, TL_X1, TL_Y, TL_MAX = 60, 1220, 566, 40  # timeline 0..40 ms


def tl_x(ms, x0=TL_X0, x1=TL_X1, max_ms=TL_MAX):
    return x0 + (x1 - x0) * ms / max_ms


# ---------------------------------------------------------------- drawing
def draw_timeline(d, segments, markers, e_first, y=TL_Y, x0=TL_X0, x1=TL_X1, h=34,
                  axis=True, label=True):
    """segments: list of (start, w_ms, p_ms, fraction_drawn)."""
    d.line([(x0, y + h + 6), (x1, y + h + 6)], fill=DIM, width=2)
    if axis:
        for ms in range(0, TL_MAX + 1, 5):
            x = tl_x(ms, x0, x1)
            d.line([(x, y + h + 2), (x, y + h + 10)], fill=DIM, width=2)
            d.text((x, y + h + 14), f"{ms}", font=font(15), fill=MUTED, anchor="mt")
        d.text((x1, y + h + 32), "ms", font=font(15), fill=MUTED, anchor="rt")
    for start, w_ms, p_ms, frac in segments:
        total = w_ms + p_ms
        shown = total * frac
        xa = tl_x(start, x0, x1)
        xw = tl_x(start + min(shown, w_ms), x0, x1)
        if xw - xa > 2:
            d.rectangle([xa + 1, y, xw - 1, y + h], fill=BLUE)
        if shown > w_ms:
            xp = tl_x(start + shown, x0, x1)
            if xp - xw > 1:
                d.rectangle([xw, y, xp - 1, y + h], fill=ORANGE)
        if frac >= 1 and label:
            xe = tl_x(start + total, x0, x1)
            if xe - xa > 44:
                d.text(((xa + xe) / 2, y + h / 2), f"{total} ms", font=font(15, "SemiBold"),
                       fill=BG, anchor="mm")
    for ms in markers:  # writers get a word
        x = tl_x(ms, x0, x1)
        d.polygon([(x, y - 4), (x - 7, y - 16), (x + 7, y - 16)], fill=BLUE)
    if e_first is not None:
        x = tl_x(e_first, x0, x1)
        d.line([(x, y - 30), (x, y + h)], fill=ORANGE, width=3)
        d.text((x + 8, y - 34), f"New user's first word: {e_first} ms", font=font(17, "SemiBold"),
               fill=ORANGE, anchor="lm")


def summary_image():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((60, 40), "Same work, two limits", font=font(36, "Bold"), fill=FG)
    d.text((60, 88), "Bars are rounds; their width is how long they took.  Blue: answer words.  Orange: reading the new prompt.",
           font=font(17), fill=MUTED)
    blocks = [(8, 200, "Small limit (8)",
               ["Writers get a word every 8 ms: smooth", "New user's first word: 24 ms (later)"]),
              (16, 440, "Big limit (16)",
               ["Writers froze for 16 ms during round 1", "New user's first word: 16 ms (sooner)"])]
    for limit, y, title, notes in blocks:
        rounds = simulate(limit)
        segs = [(r["start"], r["w"], r["p"], 1.0) for r in rounds]
        e_first = next(r["end"] for r in rounds if r["e_first"])
        d.text((60, y - 40), title, font=font(24, "SemiBold"), fill=FG)
        draw_timeline(d, segs, [r["end"] for r in rounds], e_first, y=y + 20)
        for k, note in enumerate(notes):
            d.text((60 + k * 560, y + 120), note, font=font(19), fill=FG if k == 0 else ORANGE)
    d.text((W / 2, 680), "Small limit: smooth streams, slower first word.   Big limit: faster first word, stuttering streams.",
           font=font(20, "SemiBold"), fill=FG, anchor="mm")
    return img


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "chunked-prefill-summary.png")
    summary_image().save(path)
    print("wrote", path)


if __name__ == "__main__":
    main()
