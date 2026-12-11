#!/usr/bin/env python3
"""Animated explainer for --max-num-batched-tokens (chunked prefill).

Four users are already getting answers (1 token per round each). A new user arrives
with a 12-token prompt. Each round has a token limit. We pretend every token costs 1 ms,
so a round lasts as many ms as it has tokens.

Usage:
    python3 scripts/diagrams/chunked_prefill_video.py OUTPUT_DIR
Writes chunked-prefill.mp4, chunked-prefill.gif and chunked-prefill-summary.png.
"""
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1280, 720, 30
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


def mono(size):
    key = (size, "mono")
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size)
    return _fonts[key]


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, t)) for a, b in zip(c1, c2))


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


# ---------------------------------------------------------------- layout
ROW_Y = {"A": 150, "B": 198, "C": 246, "D": 294, "E": 382}
TOK, GAP = 22, 5
ANS_X = 170
SLOT, SLOT_GAP = 46, 8
BOX_X, BOX_Y, BOX_W = 720, 118, 500
TL_X0, TL_X1, TL_Y, TL_MAX = 60, 1220, 566, 40  # timeline 0..40 ms


def answer_xy(user, i, read_total_for_e=PROMPT):
    if user == "E":
        x = ANS_X + PROMPT * (TOK + GAP) + 22 + i * (TOK + GAP)
    else:
        x = ANS_X + i * (TOK + GAP)
    return x, ROW_Y[user]


def prompt_xy(i):
    return ANS_X + i * (TOK + GAP), ROW_Y["E"]


def slot_xy(limit, i):
    per_row = 8
    cols = min(limit, per_row)
    width = cols * (SLOT + SLOT_GAP) - SLOT_GAP
    x0 = BOX_X + (BOX_W - width) // 2
    return x0 + (i % per_row) * (SLOT + SLOT_GAP), BOX_Y + 52 + (i // per_row) * (SLOT + SLOT_GAP)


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


def base_frame(limit, title_alpha=1.0):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((60, 34), f"Limit: {limit} tokens per round", font=font(34, "Bold"), fill=FG)
    d.text((60, 80), f"--max-num-batched-tokens {limit}", font=mono(18), fill=MUTED)
    return img, d


def draw_users(d, answers, read, e_writing, pops=None):
    pops = pops or {}
    d.text((60, ROW_Y["A"] - 30), "Already getting answers", font=font(15, "SemiBold"), fill=MUTED)
    for u in USERS:
        y = ROW_Y[u]
        d.text((60, y + TOK / 2), f"User {u}", font=font(19), fill=FG, anchor="lm")
        for i in range(answers[u]):
            x, _ = answer_xy(u, i)
            s = pops.get((u, i), 1.0)
            c = TOK / 2
            r = TOK / 2 * s
            d.rounded_rectangle([x + c - r, y + c - r, x + c + r, y + c + r], 4, fill=BLUE)
    y = ROW_Y["E"]
    d.text((60, y - 30), "Just arrived with a 12-token prompt", font=font(15, "SemiBold"), fill=MUTED)
    d.text((60, y + TOK / 2), "User E", font=font(19), fill=FG, anchor="lm")
    for i in range(PROMPT):
        x, _ = prompt_xy(i)
        if i < read:
            d.rounded_rectangle([x, y, x + TOK, y + TOK], 4, fill=mix(ORANGE, BG, 0.55))
        else:
            d.rounded_rectangle([x, y, x + TOK, y + TOK], 4, outline=ORANGE, width=2)
    for i in range(answers["E"]):
        x, _ = answer_xy("E", i)
        s = pops.get(("E", i), 1.0)
        c, r = TOK / 2, TOK / 2 * s
        d.rounded_rectangle([x + c - r, y + c - r, x + c + r, y + c + r], 4, fill=BLUE)
    # legend
    ly = 432
    d.rounded_rectangle([170, ly, 184, ly + 14], 3, fill=BLUE)
    d.text((192, ly + 7), "answer word", font=font(15), fill=MUTED, anchor="lm")
    d.rounded_rectangle([310, ly, 324, ly + 14], 3, outline=ORANGE, width=2)
    d.text((332, ly + 7), "prompt token, not read yet", font=font(15), fill=MUTED, anchor="lm")
    d.rounded_rectangle([530, ly, 544, ly + 14], 3, fill=mix(ORANGE, BG, 0.55))
    d.text((552, ly + 7), "read", font=font(15), fill=MUTED, anchor="lm")


def draw_round_box(d, limit, fills, round_no, ms, progress):
    rows = (limit + 7) // 8
    box_h = 52 + rows * (SLOT + SLOT_GAP) + 4
    d.rounded_rectangle([BOX_X, BOX_Y, BOX_X + BOX_W, BOX_Y + box_h], 12, fill=PANEL)
    d.text((BOX_X + 20, BOX_Y + 18), f"Round {round_no}" if round_no else "This round",
           font=font(19, "SemiBold"), fill=FG)
    d.text((BOX_X + BOX_W - 20, BOX_Y + 20), f"{len([f for f in fills if f])} / {limit} tokens",
           font=font(16), fill=MUTED, anchor="ra")
    for i in range(limit):
        x, y = slot_xy(limit, i)
        c = fills[i] if i < len(fills) else None
        if c:
            d.rounded_rectangle([x, y, x + SLOT, y + SLOT], 6, fill=c)
        else:
            d.rounded_rectangle([x, y, x + SLOT, y + SLOT], 6, outline=DIM, width=2)
    by = BOX_Y + box_h + 18
    d.text((BOX_X, by), f"Round length: {ms} ms" if ms else "Round length:", font=font(17), fill=MUTED)
    d.rounded_rectangle([BOX_X, by + 28, BOX_X + BOX_W, by + 40], 6, fill=DIM)
    if progress > 0:
        d.rounded_rectangle([BOX_X, by + 28, BOX_X + BOX_W * progress, by + 40], 6, fill=FG)
    return by + 40


def draw_recipe(d, y, active, leftover_text):
    lines = ["1. Writers first: 1 token each",
             f"2. Leftover room: {leftover_text}",
             "3. Fill the leftover with the new prompt",
             "4. Run the round, then start again"]
    for i, t in enumerate(lines):
        on = i == active
        if on:
            d.rounded_rectangle([BOX_X - 4, y + i * 30 - 3, BOX_X + 4, y + i * 30 + 21], 3, fill=FG)
        d.text((BOX_X + 16, y + i * 30), t, font=font(18, "SemiBold" if on else "Regular"),
               fill=FG if on else MUTED)


def draw_clock(d, ms):
    d.text((W - 60, 38), f"{ms:.0f} ms", font=font(34, "Bold"), fill=FG, anchor="ra")
    d.text((W - 60, 82), "clock (pretend 1 token = 1 ms)", font=font(15), fill=MUTED, anchor="ra")


def caption(d, text, alpha=1.0):
    if text:
        d.text((W / 2, 690), text, font=font(21, "SemiBold"), fill=mix(BG, FG, alpha), anchor="mm")


# ---------------------------------------------------------------- scenes
def scene_limit(limit):
    rounds = simulate(limit)
    segments, markers = [], []
    e_first = None
    cap = ""
    answers = dict(START_ANSWERS)
    read = 0

    def frame(rnd_i, fills, flying, ms_round, prog, clock, active, left_txt, pops=None,
              cap_text="", cap_alpha=1.0, cur_seg=None, show_answers=None, show_read=None):
        img, d = base_frame(limit)
        draw_clock(d, clock)
        draw_users(d, show_answers or answers, read if show_read is None else show_read,
                   False, pops)
        yb = draw_round_box(d, limit, fills, rnd_i, ms_round, prog)
        draw_recipe(d, max(yb + 22, 372), active, left_txt)
        segs = segments + ([cur_seg] if cur_seg else [])
        d.text((60, TL_Y - 46), "Timeline", font=font(15, "SemiBold"), fill=MUTED)
        d.polygon([(150, TL_Y - 32), (144, TL_Y - 42), (156, TL_Y - 42)], fill=BLUE)
        d.text((162, TL_Y - 38), "= the writers get a word", font=font(15), fill=MUTED, anchor="lm")
        draw_timeline(d, segs, markers, e_first)
        for (x, y, c) in flying:
            d.rounded_rectangle([x, y, x + TOK, y + TOK], 4, fill=c)
        caption(d, cap_text, cap_alpha)
        return img

    clock = 0
    yield from hold(frame(0, [], [], 0, 0, 0, -1, "limit − writers"), 1.2)
    for ri, r in enumerate(rounds, 1):
        fast = ri > 1 and r["p"] == 0 and ri > 2
        sp = 0.6 if fast else 1.0
        fills = []
        w, p = r["w"], r["p"]
        left = limit - w
        left_txt = f"{limit} − {w} = {left}"
        cur_cap = cap
        # phase 1: writer tokens fly in
        n = int(FPS * 0.8 * sp)
        for f in range(n + 1):
            t = ease(f / n)
            fl = []
            for k, u in enumerate(r["writers"]):
                sx, sy = answer_xy(u, answers[u])
                dx, dy = slot_xy(limit, k)
                dx, dy = dx + (SLOT - TOK) / 2, dy + (SLOT - TOK) / 2
                fl.append((lerp(sx, dx, t), lerp(sy, dy, t), BLUE))
            yield frame(ri, [], fl, 0, 0, clock, 0, left_txt, cap_text=cur_cap)
        fills = [BLUE] * w
        # phase 2: prompt chunk flies in (or note there's nothing to read)
        n = int(FPS * (0.9 if p else 0.5) * sp)
        for f in range(n + 1):
            t = ease(f / n)
            fl = []
            for j in range(p):
                sx, sy = prompt_xy(r["read_before"] + j)
                dx, dy = slot_xy(limit, w + j)
                dx, dy = dx + (SLOT - TOK) / 2, dy + (SLOT - TOK) / 2
                fl.append((lerp(sx, dx, t), lerp(sy, dy, t), ORANGE))
            active = 2 if p else 1
            yield frame(ri, fills, fl, 0, 0, clock, active if f > n // 3 else 1, left_txt,
                        cap_text=cur_cap, show_read=r["read_before"])
        fills = [BLUE] * w + [ORANGE] * p
        ms = r["ms"]
        if ri == 1:
            cur_cap = "Nobody gets a new word until the round finishes."
        # phase 3: run the round; duration proportional to its length
        n = max(int(FPS * ms * 0.11), 10)
        for f in range(n + 1):
            t = f / n
            seg = (r["start"], w, p, t)
            yield frame(ri, fills, [], ms, t, clock + ms * t, 3, left_txt, cap_text=cur_cap,
                        cur_seg=seg, show_read=r["read_before"])
        clock = r["end"]
        segments.append((r["start"], w, p, 1.0))
        markers.append(clock)
        answers = dict(r["answers_after"])
        read = r["read_after"]
        if r["e_first"]:
            e_first = clock
        # captions after each round
        if limit <= 8:
            if r["e_first"]:
                cap = f"Prompt fully read after {ri} rounds: the new user's first word at {clock} ms."
            elif p:
                cap = f"The writers got a word after {ms} ms. The prompt is {read} of 12 read."
            else:
                cap = f"Now 5 writers and nothing to read: each round is {ms} ms."
        else:
            if r["e_first"]:
                cap = f"Whole prompt in one round: first word at {clock} ms, but the writers froze for {ms} ms."
            else:
                cap = f"Back to quick {ms} ms rounds."
        # phase 4: results pop in
        n = int(FPS * 0.6 * sp)
        new_tokens = [(u, r["answers_before"][u]) for u in r["writers"]]
        if r["e_first"]:
            new_tokens.append(("E", 0))
        for f in range(n + 1):
            t = ease(f / n)
            pops = {k: 0.3 + 0.7 * t for k in new_tokens}
            yield frame(ri, fills if f < n // 2 else [], [], ms, 1 if f < n // 2 else 0, clock, 3,
                        left_txt, pops=pops, cap_text=cap, cap_alpha=t)
        yield from hold(frame(ri, [], [], ms, 0, clock, -1, left_txt, cap_text=cap),
                        1.6 if not fast else 0.9)
    yield from hold(frame(N_ROUNDS, [], [], 0, 0, clock, -1, "limit − writers", cap_text=cap), 1.5)


def hold(img, seconds):
    for _ in range(int(FPS * seconds)):
        yield img


def text_card(lines, seconds):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = 190
    for size, weight, color, text in lines:
        d.text((W / 2, y), text, font=font(size, weight), fill=color, anchor="mm")
        y += size + 26
    yield from hold(img, seconds)


def scene_intro():
    yield from text_card([
        (44, "Bold", FG, "How vLLM shares each step"),
        (22, "Regular", MUTED, "--max-num-batched-tokens, explained with two limits"),
        (10, "Regular", BG, ""),
        (26, "Regular", FG, "4 users are already getting answers: 1 new word each per round."),
        (26, "Regular", FG, "User E arrives with a 12-token prompt to read."),
        (26, "Regular", FG, "Each round can handle only so many tokens: the limit."),
        (26, "Regular", ORANGE, "Pretend every token takes 1 ms, so a round lasts as long as it is full."),
    ], 6.5)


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


def faded(frames, fade=10):
    frames = list(frames)
    blank = Image.new("RGB", (W, H), BG)
    for i in range(min(fade, len(frames))):
        a = (i + 1) / (fade + 1)
        frames[i] = Image.blend(blank, frames[i], a)
        j = len(frames) - 1 - i
        frames[j] = Image.blend(blank, frames[j], a)
    return frames


def encode(frames, path):
    tmp = path + ".part.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
         "-preset", "veryfast", "-pix_fmt", "yuv420p", tmp], stdin=subprocess.PIPE)
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed for {path}")
    os.replace(tmp, path)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    work = os.path.join(out, "_scenes")
    os.makedirs(work, exist_ok=True)
    summary = summary_image()
    summary.save(os.path.join(out, "chunked-prefill-summary.png"))
    scenes = [("1-intro", scene_intro()), ("2-limit8", scene_limit(8)),
              ("3-limit16", scene_limit(16)), ("4-summary", hold(summary, 7))]
    files = []
    for name, gen in scenes:
        p = os.path.join(work, f"{name}.mp4")
        encode(faded(gen), p)
        files.append(p)
    lst = os.path.join(work, "list.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in files)
    mp4 = os.path.join(out, "chunked-prefill.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", mp4 + ".part.mp4"], check=True)
    os.replace(mp4 + ".part.mp4", mp4)
    gif = os.path.join(out, "chunked-prefill.gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf",
                    "fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
                    gif], check=True)
    for p in files + [lst]:
        os.remove(p)
    os.rmdir(work)
    print("wrote", mp4, gif)


if __name__ == "__main__":
    main()
