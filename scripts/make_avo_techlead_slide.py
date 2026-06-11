"""Generate a one-slide tech-lead deck for AVO (dark theme, 16:9).

Run: python scripts/make_avo_techlead_slide.py
Output: docs/developer/avo_techlead_onepager.pptx

Numbers in Results / Progress / ETA are placeholders ([...]) for you to fill in.
"""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt

# ---- palette (dark slide) -------------------------------------------------
BG = RGBColor(0x0F, 0x14, 0x1A)        # near-black
CARD = RGBColor(0x1A, 0x22, 0x2B)      # dark card
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0xB0, 0xBE, 0xC5)
BLUE = RGBColor(0x42, 0xA5, 0xF5)      # GEAK / reused
TEAL = RGBColor(0x26, 0xC6, 0xDA)      # AVO step
GREEN = RGBColor(0x66, 0xBB, 0x6A)     # commit / results
AMBER = RGBColor(0xFF, 0xCA, 0x28)     # progress / gate
PURPLE = RGBColor(0xBA, 0x68, 0xC8)    # supervisor / eta

EMU = 914400  # per inch
SLIDE_W = int(13.333 * EMU)
SLIDE_H = int(7.5 * EMU)


def _box(slide, x, y, w, h, fill=None, line=None):
    from pptx.enum.shapes import MSO_SHAPE

    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    shp.shadow.inherit = False
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.25)
    return shp


def _text(slide, x, y, w, h, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Pt(6)
    tf.margin_right = Pt(6)
    tf.margin_top = Pt(2)
    tf.margin_bottom = Pt(2)
    return tf


def _run(p, text, size, color, bold=False, italic=False):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.italic = italic
    r.font.name = "Segoe UI"
    return r


def _heading(tf, text, color):
    p = tf.paragraphs[0]
    p.space_after = Pt(4)
    _run(p, text, 14, color, bold=True)


def _bullet(tf, runs, size=11.5, space_after=3.0):
    """runs: list of (text, color, bold) tuples; first paragraph reused if empty."""
    p = tf.paragraphs[0] if (len(tf.paragraphs) == 1 and not tf.paragraphs[0].runs) else tf.add_paragraph()
    p.space_after = Pt(space_after)
    _run(p, "\u2022 ", size, MUTED)
    for text, color, bold in runs:
        _run(p, text, size, color, bold=bold)
    return p


def build(out: Path):
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    # background
    bg = _box(slide, 0, 0, SLIDE_W, SLIDE_H, fill=BG)
    bg.line.fill.background()

    M = int(0.45 * EMU)  # margin

    # ---- title ------------------------------------------------------------
    tf = _text(slide, M, int(0.30 * EMU), SLIDE_W - 2 * M, int(0.70 * EMU))
    p = tf.paragraphs[0]
    _run(p, "AVO", 28, TEAL, bold=True)
    _run(p, "  \u2014  Continuous Kernel Optimization on GEAK", 28, WHITE, bold=True)
    # one-liner
    tf = _text(slide, M, int(0.98 * EMU), SLIDE_W - 2 * M, int(0.55 * EMU))
    p = tf.paragraphs[0]
    _run(
        p,
        "An additive evolution layer on GEAK: one-shot, round-based search \u2192 long-horizon "
        "(hours\u2192days), commit-gated search with an anti-stall LLM supervisor.",
        12.5,
        MUTED,
        italic=True,
    )

    top = int(1.65 * EMU)
    gap = int(0.18 * EMU)

    # ---- big card: What we changed (left, tall) ---------------------------
    left_w = int(7.05 * EMU)
    left_h = int(5.35 * EMU)
    _box(slide, M, top, left_w, left_h, fill=CARD, line=BLUE)
    tf = _text(slide, M + int(0.18 * EMU), top + int(0.12 * EMU), left_w - int(0.36 * EMU), left_h - int(0.24 * EMU))
    _heading(tf, "What we changed vs. GEAK  (reuse, don't rebuild)", BLUE)

    _bullet(tf, [("Reused as-is: ", BLUE, True),
                 ("preprocess + COMMANDMENT.md, optimization agent & tools "
                  "(save_and_test, strategy_manager), verified per-shape geomean scoring, finalize.", WHITE, False)])
    _bullet(tf, [("Swapped the loop: ", TEAL, True),
                 ("GEAK's N parallel workers per round \u2192 AVO single-lineage, one step at a time, "
                  "with a ", WHITE, False),
                 ("commit gate", GREEN, True),
                 (" (avo-vN tags) that keeps a step only if correct AND faster.", WHITE, False)])
    _bullet(tf, [("Anti-stall control: ", PURPLE, True),
                 ("stagnation detector + LLM supervisor that nudges / redirects / backtracks / "
                  "escalates when progress flatlines.", WHITE, False)])
    _bullet(tf, [("Hardened for long runs: ", AMBER, True),
                 ("ephemeral per-step worktrees (clean patches, no JIT-cache leakage), configurable "
                  "verification timeouts, infra-failure auto-abort.", WHITE, False)])

    # mini flow line inside the card
    p = tf.add_paragraph()
    p.space_before = Pt(8)
    p.space_after = Pt(0)
    _run(p, "Loop:  ", 11, MUTED, bold=True)
    _run(p, "variation step", 11, TEAL, bold=True)
    _run(p, "  \u2192  ", 11, MUTED)
    _run(p, "correct & faster?", 11, AMBER, bold=True)
    _run(p, "  \u2192  ", 11, MUTED)
    _run(p, "commit avo-vN", 11, GREEN, bold=True)
    _run(p, "   /   ", 11, MUTED)
    _run(p, "supervisor re-plan", 11, PURPLE, bold=True)

    # ---- right column: 3 stacked cards -----------------------------------
    right_x = M + left_w + gap
    right_w = SLIDE_W - right_x - M
    card_h = int((5.35 - 0.36) / 3 * EMU)

    # Results
    y = top
    _box(slide, right_x, y, right_w, card_h, fill=CARD, line=GREEN)
    tf = _text(slide, right_x + int(0.16 * EMU), y + int(0.10 * EMU), right_w - int(0.32 * EMU), card_h - int(0.20 * EMU))
    _heading(tf, "Results", GREEN)
    _bullet(tf, [("Best verified speedup ", WHITE, False), ("[X.XX\u00d7]", GREEN, True),
                 (" on [kernel/shape]", MUTED, False)], size=10.5, space_after=2)
    _bullet(tf, [("Lineage: ", WHITE, False), ("[k]", GREEN, True),
                 (" accepted versions / [n] steps", MUTED, False)], size=10.5, space_after=2)
    _bullet(tf, [("Correctness ", WHITE, False), ("[100%]", GREEN, True),
                 (" verified ([N] shapes)", MUTED, False)], size=10.5, space_after=2)

    # Progress
    y = top + card_h + int(0.18 * EMU)
    _box(slide, right_x, y, right_w, card_h, fill=CARD, line=AMBER)
    tf = _text(slide, right_x + int(0.16 * EMU), y + int(0.10 * EMU), right_w - int(0.32 * EMU), card_h - int(0.20 * EMU))
    _heading(tf, "Progress", AMBER)
    _bullet(tf, [("Core loop + supervisor + commit gate: ", WHITE, False), ("done, E2E", AMBER, True)],
            size=10.5, space_after=2)
    _bullet(tf, [("Hardening: empty-patch guards, worktree-confined edits, timeouts, infra-abort, docs",
                  WHITE, False)], size=10.5, space_after=2)
    _bullet(tf, [("In flight: ", WHITE, False), ("[kernels]", AMBER, True)], size=10.5, space_after=2)

    # ETA / Next
    y = top + 2 * (card_h + int(0.18 * EMU))
    _box(slide, right_x, y, right_w, card_h, fill=CARD, line=PURPLE)
    tf = _text(slide, right_x + int(0.16 * EMU), y + int(0.10 * EMU), right_w - int(0.32 * EMU), card_h - int(0.20 * EMU))
    _heading(tf, "ETA / Next", PURPLE)
    _bullet(tf, [("[Date]", PURPLE, True), (": finish run set, publish speedup table ([m] kernels)", WHITE, False)],
            size=10.5, space_after=2)
    _bullet(tf, [("[Date]", PURPLE, True), (": [supervisor tuning / multi-kernel batch]", WHITE, False)],
            size=10.5, space_after=2)
    _bullet(tf, [("Risk: ", WHITE, False), ("slow profiling/step", MUTED, False),
                 (" \u2192 --no-profiling for dev", MUTED, False)], size=10.5, space_after=2)

    # footer color key
    tf = _text(slide, M, int(7.05 * EMU), SLIDE_W - 2 * M, int(0.35 * EMU))
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    for label, color in [("Reused/GEAK", BLUE), ("AVO step", TEAL), ("Commit/Results", GREEN),
                         ("Gate/Progress", AMBER), ("Supervisor/ETA", PURPLE)]:
        _run(p, "\u25a0 ", 9, color)
        _run(p, label + "    ", 9, MUTED)

    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print(f"wrote {out}")


if __name__ == "__main__":
    here = Path(__file__).resolve().parent.parent
    build(here / "docs" / "developer" / "avo_techlead_onepager.pptx")
