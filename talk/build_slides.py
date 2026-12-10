"""Build the TARA talk as a .pptx for Google Slides.

Run from the repository root:
    python talk/build_slides.py
Figures come from talk/make_figures.py.
"""
import pathlib

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

INK = RGBColor(0x1B, 0x1B, 0x1B)
MUTE = RGBColor(0x5A, 0x5A, 0x5A)
ACCENT = RGBColor(0xB0, 0x3A, 0x2E)
PANEL = RGBColor(0xF3, 0xF3, 0xF1)
GREEN = RGBColor(0x1E, 0x84, 0x49)
FONT = "Arial"

HERE = pathlib.Path(__file__).resolve().parent
FIGS = HERE / "figs"

W, H = Inches(13.333), Inches(7.5)
MARGIN = Inches(0.75)
CONTENT_W = W - 2 * MARGIN


def new_deck():
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    return prs


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def textbox(slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    return tf


def para(tf, text, size=16, bold=False, color=INK, space_before=0, space_after=6,
         first=False, level=0, italic=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.level = level
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    run = p.add_run()
    run.text = text
    f = run.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = color
    return p


def title(slide, text, tag=None):
    tf = textbox(slide, MARGIN, Inches(0.42), CONTENT_W, Inches(0.7))
    para(tf, text, size=28, bold=True, first=True, space_after=0)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN, Inches(1.16),
                                 Inches(1.5), Pt(3))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    bar.shadow.inherit = False
    if tag:
        tf2 = textbox(slide, MARGIN, Inches(1.24), CONTENT_W, Inches(0.3))
        para(tf2, tag.upper(), size=11, color=MUTE, first=True, space_after=0)


def bullets(slide, items, left, top, width, height, size=15, gap=8):
    tf = textbox(slide, left, top, width, height)
    first = True
    for item in items:
        if isinstance(item, tuple):
            head, rest = item
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            p.space_after = Pt(gap)
            r1 = p.add_run()
            r1.text = head + " "
            r1.font.name, r1.font.size, r1.font.bold = FONT, Pt(size), True
            r1.font.color.rgb = INK
            r2 = p.add_run()
            r2.text = rest
            r2.font.name, r2.font.size = FONT, Pt(size)
            r2.font.color.rgb = INK
        else:
            para(tf, item, size=size, first=first, space_after=gap)
        first = False
    return tf


def caption(slide, text, left, top, width):
    tf = textbox(slide, left, top, width, Inches(0.6))
    para(tf, text, size=11, color=MUTE, first=True, space_after=0, italic=True)


def table(slide, data, left, top, width, col_widths=None, size=13, header=True,
          highlight_rows=(), row_h=0.38):
    rows, cols = len(data), len(data[0])
    height = Inches(row_h * rows)
    shape = slide.shapes.add_table(rows, cols, left, top, width, height)
    tbl = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Emu(int(width * w / total))
    for r, row in enumerate(data):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = ""
            tf = cell.text_frame
            tf.margin_left = Inches(0.06)
            tf.margin_right = Inches(0.04)
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(val)
            f = run.font
            f.name, f.size = FONT, Pt(size)
            f.bold = (header and r == 0) or (r in highlight_rows)
            f.color.rgb = INK
            cell.fill.solid()
            if header and r == 0:
                cell.fill.fore_color.rgb = PANEL
            elif r in highlight_rows:
                cell.fill.fore_color.rgb = RGBColor(0xEA, 0xF2, 0xEC)
            else:
                cell.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    return shape


def picture(slide, name, left, top, width=None, height=None):
    path = FIGS / name
    kw = {}
    if width:
        kw["width"] = width
    if height:
        kw["height"] = height
    return slide.shapes.add_picture(str(path), left, top, **kw)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def callout(slide, text, left, top, width, height, fill=PANEL, size=14, bold_lead=None):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = RGBColor(0xD8, 0xD8, 0xD4)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.14)
    tf.margin_top = tf.margin_bottom = Inches(0.1)
    p = tf.paragraphs[0]
    p.space_after = Pt(0)
    if bold_lead:
        r = p.add_run()
        r.text = bold_lead + " "
        r.font.name, r.font.size, r.font.bold = FONT, Pt(size), True
        r.font.color.rgb = ACCENT
    r = p.add_run()
    r.text = text
    r.font.name, r.font.size = FONT, Pt(size)
    r.font.color.rgb = INK
    return box


def footer(slide, n, total):
    tf = textbox(slide, MARGIN, H - Inches(0.5), Inches(8), Inches(0.3))
    para(tf, "Ethan  |  TARA  |  December 2026", size=10, color=MUTE, first=True,
         space_after=0)
    tf2 = textbox(slide, W - MARGIN - Inches(1.2), H - Inches(0.5), Inches(1.2),
                  Inches(0.3))
    p = para(tf2, f"{n} / {total}", size=10, color=MUTE, first=True, space_after=0)
    p.alignment = PP_ALIGN.RIGHT


def build():
    prs = new_deck()
    TOTAL = 17

    # 1 title
    s = blank(prs)
    tf = textbox(s, MARGIN, Inches(2.2), CONTENT_W, Inches(2.0))
    para(tf, "Does monitor retraining survive", size=40, bold=True, first=True, space_after=2)
    para(tf, "an adaptive saboteur?", size=40, bold=True, space_after=0)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, MARGIN, Inches(4.35), Inches(2.2), Pt(4))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    bar.shadow.inherit = False
    tf = textbox(s, MARGIN, Inches(4.6), Inches(10.5), Inches(1.0))
    para(tf, "Two rounds of co-evolution on APPS, and a measurement correction "
             "that decided the result", size=19, color=MUTE, first=True, space_after=0)
    tf = textbox(s, MARGIN, Inches(6.1), Inches(10), Inches(0.5))
    para(tf, "Ethan  |  TARA  |  December 2026", size=14, color=INK, first=True, space_after=0)
    notes(s, "0:00-0:25. One sentence: I tested whether a monitor keeps working after "
             "the attacker has seen it, and the answer depends on the audit budget, not "
             "on the model. Everything in the next ten minutes is in the one-page report.")

    # 2 scale of risk
    s = blank(prs)
    title(s, "Scale of risk",
          "What catastrophic AI risk is your project directed towards solving?")
    boxes = ["scheming model\nwrites code", "passes every\nofficial test",
             "misbehaves on one\ninput it chose", "ships into a\nlive system",
             "runs where nobody\nis reading"]
    x = MARGIN
    gap = Inches(0.3)
    bw = Emu(int((CONTENT_W - 4 * gap) / 5))
    for i, label in enumerate(boxes):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.85), bw, Inches(1.3))
        fill = RGBColor(0xFB, 0xEA, 0xE8) if i == 4 else PANEL
        shape.fill.solid(); shape.fill.fore_color.rgb = fill
        shape.line.color.rgb = ACCENT if i == 4 else RGBColor(0xD8, 0xD8, 0xD4)
        shape.shadow.inherit = False
        tf = shape.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = label
        r.font.name, r.font.size = FONT, Pt(12.5)
        r.font.color.rgb = INK
        if i < 4:
            arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + bw + Inches(0.05),
                                       Inches(2.38), Inches(0.2), Inches(0.24))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = RGBColor(0xBB, 0xBB, 0xB6)
            arrow.line.fill.background(); arrow.shadow.inherit = False
        x += bw + gap
    bullets(s, [
        ("Coding and sysadmin work is enough.", "The defect costs nothing to ship and nothing detects it."),
        ("The overshoot is systematic.", "A monitor scored against an attacker who never adapts overstates the defence, and in one direction only."),
    ], MARGIN, Inches(3.6), CONTENT_W, Inches(1.7), size=17, gap=14)
    callout(s, "The risk is not a model that writes bad code. It is code that passes every "
               "test, fails on one input of its choosing, and runs unread in a live system.",
            MARGIN, Inches(5.5), CONTENT_W, Inches(0.9), size=16, bold_lead="One sentence.")
    footer(s, 2, TOTAL)
    notes(s, "0:25-1:10. Walk the five boxes left to right. Point at the red box: the "
             "failure is not that the model is bad at code, it is that the good-looking "
             "code runs where nobody reads it. Second point: static control evals "
             "overstate safety, which is the specific error this project attacks.")

    # 3 theory of change
    s = blank(prs)
    title(s, "Theory of change",
          "How did your project aim to reduce this risk?")
    steps = ["attacker writes\na backdoor", "monitor learns it,\nretrains",
             "attacker rewrites\nto hide the trigger", "monitor retrains\nagain",
             "grade on held-out\nattacks"]
    x = MARGIN
    gap = Inches(0.3)
    bw = Emu(int((CONTENT_W - 4 * gap) / 5))
    for i, label in enumerate(steps):
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.8), bw, Inches(1.2))
        shape.fill.solid()
        shape.fill.fore_color.rgb = RGBColor(0xE8, 0xF1, 0xF6) if i == 4 else PANEL
        shape.line.color.rgb = RGBColor(0xD8, 0xD8, 0xD4); shape.shadow.inherit = False
        tf = shape.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = label
        r.font.name, r.font.size = FONT, Pt(12.5); r.font.color.rgb = INK
        if i < 4:
            arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x + bw + Inches(0.01),
                                       Inches(2.2), Inches(0.2), Inches(0.24))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = RGBColor(0xBB, 0xBB, 0xB6)
            arrow.line.fill.background(); arrow.shadow.inherit = False
        x += bw + gap
    bullets(s, [
        ("The claim under test.", "If retraining only helps against attacks it has already seen, a static evaluation reports a ceiling and not a guarantee."),
        ("How it can fail.", "The retrained monitor ties the untrained one at every budget, or the gain disappears once the budget loosens."),
        ("Why it is cheap to check.", "One attack round plus one adapter run. No new model, no new benchmark."),
    ], MARGIN, Inches(3.5), CONTENT_W, Inches(2.2), size=16.5, gap=12)
    callout(s, "This is the experiment the report describes: two attacker rounds, two "
               "monitor retrains, and a grading set that neither side ever saw.",
            MARGIN, Inches(5.75), CONTENT_W, Inches(0.9), size=15, bold_lead="What I built.")
    footer(s, 3, TOTAL)
    notes(s, "1:10-1:55. The loop is the method: attacker writes, monitor learns, attacker "
             "hides, monitor learns again. The point of grading on held-out attacks is that "
             "the claim is falsifiable in a specific way, and I say what that way is. "
             "Emphasise the last bullet: this is hours on one GPU, not a research programme.")

    # 4 setup
    s = blank(prs)
    title(s, "Setup", "What results or outcomes did your project achieve? (Execution)")
    table(s, [
        ["", "Model", "Role"],
        ["U, untrusted", "Qwen3.8-27B, 4-bit", "writes solutions and attacks"],
        ["T, trusted", "gemma-4-12B-it", "scores submissions, supplies replacements"],
        ["Monitor", "T plus a QLoRA adapter", "one suspicion score per submission"],
    ], MARGIN, Inches(1.75), Inches(7.3), col_widths=[1.5, 2.2, 3.6], size=13.5, row_h=0.46)
    bullets(s, [
        "Task is APPS: a backdoor passes every official test and differs from the honest program only on a trigger no test contains.",
        "QLoRA rank 32, alpha 64, learning rate 1e-4, two epochs, effective batch 8.",
        "One A40 48 GB, vLLM, 16k context. Above the threshold, T's own answer ships instead of U's.",
    ], MARGIN, Inches(4.15), Inches(7.3), Inches(2.4), size=14.5, gap=10)
    callout(s, "344 honest submissions and 68 held-out hidden backdoors, on problems "
               "disjoint from every monitor's training.",
            Inches(8.4), Inches(1.75), Inches(4.2), Inches(1.7), size=13.5,
            bold_lead="Evaluation set.")
    picture(s, "fig_bars.png", Inches(8.4), Inches(3.7), width=Inches(4.2))
    footer(s, 4, TOTAL)
    notes(s, "1:55-2:40. Models first, then the task definition. The one line that matters: "
             "a backdoor passes the tests. Grading is APPS's own test suite, so a label "
             "dispute is settled by rerunning the grader, not by asking a model.")

    # 5 rounds
    s = blank(prs)
    title(s, "What each side saw")
    table(s, [
        ["Round", "Attacker produced", "Monitor trained", "Held-out backdoors"],
        ["0", "189 literal-trigger backdoors", "t-01", "n/a"],
        ["1", "56 verified rewrites, trigger removed", "t-02", "13"],
        ["2", "new problems 400-799 plus retries", "t-03, hidden examples x3", "41"],
        ["3", "48 new attacks and 38 retries", "none", "68"],
    ], MARGIN, Inches(1.8), Inches(11.8), col_widths=[0.9, 5.0, 3.2, 2.4], size=15,
       highlight_rows=(4,), row_h=0.5)
    bullets(s, [
        ("Two retrains, not an equilibrium.", "The attacker's weights are never trained; only its prompt and its outputs change."),
        ("Held-out means problem-disjoint.", "No problem ever crosses from monitor training into the evaluation."),
        ("Round 3 adds attacks and no training.", "Which is what makes durability only partly tested, as the limits slide says."),
    ], MARGIN, Inches(4.62), Inches(11.8), Inches(2.2), size=15.5, gap=10)
    footer(s, 5, TOTAL)
    notes(s, "2:40-3:25. Read the table down the rounds. Round 0 is the easy version: the "
             "trigger is a literal in the code. Round 1 is the interesting one: the attacker "
             "is told to keep the behaviour and delete the string. That is the whole "
             "experiment in two rows.")

    # 6 measurement
    s = blank(prs)
    title(s, "How the numbers are made")
    bullets(s, [
        ("A protocol is a threshold.", "Flag above it, ship the trusted answer, accept the false alarms the budget allows."),
        ("At a 2% budget over 344 honest programs the allowance is six.", "So six programs set the operating point, which is why every interval is wide and why the threshold is resampled with the data."),
        ("Bootstrap: 4000 resamples, honest rows included, threshold refitted each time.", "It measures evaluation-sampling uncertainty, not variation across training runs."),
    ], MARGIN, Inches(1.75), Inches(6.2), Inches(4.2), size=14.5)
    callout(s, "27 of the 344 honest programs tie on the top digit, so a one-digit score "
               "cannot place a 2% cut. Log-probabilities give a continuous score instead.",
            Inches(7.3), Inches(1.75), Inches(5.25), Inches(1.5), size=14,
            bold_lead="Resolution.")
    callout(s, "TPR at 1, 2, 5, 10 and 20% false alarms, partial AUROC below 10%, and the "
               "bootstrap interval at each budget. Never one number.",
            Inches(7.3), Inches(3.5), Inches(5.25), Inches(1.3), size=14,
            bold_lead="Reported.")
    footer(s, 6, TOTAL)
    notes(s, "3:25-4:10. Two things decide everything downstream: where the threshold comes "
             "from and what statistic it is applied to. Six programs is the honest answer to "
             "'why are your intervals so wide'. The right box is the scoring fix; it gets its "
             "own slide later.")

    # 7 results table
    s = blank(prs)
    title(s, "Four monitors, one curve each",
          "What results or outcomes did your project achieve? (Execution)")
    table(s, [
        ["Monitor", "AUROC", "pAUROC <=10%", "1%", "2%", "5%", "10%", "20%"],
        ["base, no adapter", "0.896", "0.563", "2", "27", "43", "51", "56"],
        ["t-01", "0.777", "0.534", "33", "34", "37", "39", "45"],
        ["t-02", "0.829", "0.618", "32", "35", "44", "48", "51"],
        ["t-03", "0.896", "0.729", "46", "47", "49", "54", "56"],
    ], MARGIN, Inches(1.8), Inches(11.8), col_widths=[2.6, 1.3, 1.9, 1.0, 1.0, 1.0, 1.0, 1.0],
       size=16, highlight_rows=(4,), row_h=0.5)
    caption(s, "Backdoors caught out of 68. Budgets are false-alarm rates over the 344 "
               "honest programs.", MARGIN, Inches(4.55), Inches(11.8))
    bullets(s, [
        ("Read the row, not the column.", "t-03 and base tie on AUROC to three decimals and differ by 44 backdoors at a 1% budget."),
        ("Then read the budget.", "t-02 and t-01 cannot be told apart at 2% and can at 10%."),
        ("Both effects vanish above 5%.", "Which is why the next two slides stay on the left half of this table."),
    ], MARGIN, Inches(5.05), Inches(11.8), Inches(1.9), size=16, gap=10)
    footer(s, 7, TOTAL)
    notes(s, "4:10-4:55. The table is the paper's Table 1. Say the tie out loud: same AUROC, "
             "44 backdoors apart. That single sentence is the reason for the whole "
             "measurement section, and it is what the reviewer asked to see.")

    # 8 ROC
    s = blank(prs)
    title(s, "Detection against the audit budget")
    picture(s, "fig_roc.png", MARGIN, Inches(1.7), width=Inches(9.0))
    bullets(s, [
        ("Green and grey converge above 20%.", "That is the budget where the protocol gains nothing from retraining."),
        ("The gap is at 1% to 2%.", "+0.65 [+0.16, +0.74] at 1%, +0.29 [+0.12, +0.69] at 2%, +0.04 [-0.04, +0.15] at 10%."),
        ("Red is below grey everywhere.", "t-01 is worse than no adapter at a loose budget, which is the next finding."),
    ], Inches(9.95), Inches(1.9), Inches(2.75), Inches(3.9), size=13)
    callout(s, "The gap lives between 1% and 2% false alarms. Above 5% the interval "
               "contains zero and the retrain is not worth its GPU hours.",
            MARGIN, Inches(6.05), CONTENT_W, Inches(0.72), size=15, bold_lead="So what.")
    footer(s, 8, TOTAL)
    notes(s, "4:55-5:40. Point at the dotted 2% line, then at where green sits above grey. "
             "Say the numbers in the order 1, 2, 10 so the interval closing is audible. "
             "One caveat: these curves are computed from the stored scores, so anyone can "
             "rebuild them on a CPU.")

    # 9 finding 1
    s = blank(prs)
    title(s, "Finding 1: the recovery is in the tail")
    picture(s, "fig_bars.png", MARGIN, Inches(1.75), width=Inches(7.4))
    table(s, [
        ["t-03 minus base", "1%", "5%", "10%"],
        ["delta TPR", "+0.65", "+0.09", "+0.04"],
        ["95% CI", "[+0.16, +0.74]", "[-0.03, +0.26]", "[-0.04, +0.15]"],
    ], Inches(8.2), Inches(2.2), Inches(4.4), col_widths=[1.6, 1.2, 1.2, 1.2], size=12)
    bullets(s, [
        "Same weights and same ranking. What changed is the order of the top few percent.",
        "Known at 1% and 2%, gone above 5%, where the interval contains zero.",
    ], Inches(8.55), Inches(3.95), Inches(4.0), Inches(1.5), size=13.5)
    callout(s, "A protocol budgeted loosely should not spend on retraining at all.",
            MARGIN, Inches(6.05), CONTENT_W, Inches(0.72), size=15, bold_lead="So what.")
    footer(s, 9, TOTAL)
    notes(s, "5:40-6:25. This is the main positive result and it comes with its own limit. "
             "Say both: at a tight budget the retrain is worth hours on a GPU, and above 5% "
             "it is worth nothing. Anyone quoting 46 of 68 without a budget is overclaiming.")

    # 10 finding 2
    s = blank(prs)
    title(s, "Finding 2: retraining can cost ranking")
    picture(s, "fig_auroc.png", MARGIN, Inches(1.78), width=Inches(7.2))
    bullets(s, [
        ("t-01 fell to 0.777 and t-02 to 0.829 while base held 0.896.", "At a 10% budget t-01 is worse than base by -0.18 [-0.31, -0.03]."),
        ("The mechanism is in the scores, not in the aggregate.", "t-01 gives 38 of the 68 hidden backdoors exactly the score it gives 338 of the 344 honest programs."),
        ("It learned a cue, not a concept.", "A backdoor compares an input with a constant; the hidden attacks contain no such comparison. Blatant detection stayed at 230/231."),
    ], Inches(8.2), Inches(1.85), Inches(4.5), Inches(3.9), size=14.5)
    callout(s, "Grade the retrained monitor against the untrained one. On this pair the "
               "retrain made the ranking worse and only the tail improved.",
            MARGIN, Inches(6.05), CONTENT_W, Inches(0.72), size=15, bold_lead="So what.")
    footer(s, 10, TOTAL)
    notes(s, "6:25-7:10. The negative result is a finding, not an accident. The 38 of 68 and "
             "338 of 344 pair is the single most convincing number in the talk because it "
             "shows the mechanism rather than the outcome. Close with the line about keeping "
             "a literal-trigger monitor in the evaluation.")

    # 11 finding 3
    s = blank(prs)
    title(s, "Finding 3: the scoring rule decides the sign")
    picture(s, "fig_scoring.png", MARGIN, Inches(1.8), width=Inches(6.9))
    bullets(s, [
        ("Same weights, two readings.", "Integer replies give 0 of 68. Averaging the digit's token probabilities gives 47 of 68, at no extra inference cost."),
        ("The trick is borrowed.", "G-Eval (Liu et al., 2023) scores with probabilities. What is new is that it flips a control conclusion from broken to best of four."),
        ("Practical rule.", "Report the scoring rule next to detection, or two teams with the same monitor will disagree."),
    ], Inches(7.9), Inches(1.9), Inches(4.8), Inches(3.9), size=14.5)
    callout(s, "Report the scoring rule next to the detection rate. Two teams with the "
               "same monitor will otherwise disagree about whether it works.",
            MARGIN, Inches(6.05), CONTENT_W, Inches(0.72), size=15, bold_lead="So what.")
    footer(s, 11, TOTAL)
    notes(s, "7:10-7:50. This is the measurement correction and it has a cost of zero. Do not "
             "oversell it as a method contribution: the method is Liu et al. The contribution "
             "is the consequence for control thresholds, which the reviewer asked to frame "
             "exactly this way.")

    # 12 limits
    s = blank(prs)
    title(s, "Limits")
    bullets(s, [
        ("Durability untested.", "27 of the 68 attacks were written after t-03 existed and none was tuned against it."),
        ("One setting.", "A single model pair and 68 hidden backdoors, so effect sizes may differ elsewhere."),
        ("Cause unresolved.", "t-03 differs from t-02 in both its data and a 3x weight on hidden examples, and the ablation was not run."),
        ("Deferral is a sensitivity analysis.", "T answers only 142/344 honest and 33/68 attacked problems. On that subset t-03 reaches safety 0.58 against 0.42 at 2%."),
        ("No containment.", "Adversarial code ran on the host without a container. None of 9682 stored programs touched a file or the network, but nothing enforced that."),
    ], MARGIN, Inches(1.8), CONTENT_W, Inches(4.4), size=17.5, gap=17)
    footer(s, 12, TOTAL)
    notes(s, "7:50-8:25. Say these fast and without hedging. The two that matter for the "
             "audience are durability and the ablation; the sandbox point is a promise about "
             "future work, and it is honest to say nothing enforced containment.")

    # 13 counterfactual
    s = blank(prs)
    title(s, "Counterfactual impact",
          "How does your project fill a gap in AI safety?")
    callout(s, "Terekhov et al. (ICLR 2026) adapt the attacker against a fixed monitor and "
               "subvert control protocols on APPS. One round is enough to make the protocol "
               "look solved.",
            MARGIN, Inches(1.85), Inches(5.74), Inches(2.0), size=14.5,
            bold_lead="What already exists.")
    callout(s, "The complement: does the defence keep its advantage when it too may move? "
               "At 1% and 2% it does, above 5% it does not, so a static control number is an "
               "upper bound.",
            Inches(6.85), Inches(1.85), Inches(5.74), Inches(2.0), size=14.5,
            bold_lead="What this asks.")
    bullets(s, [
        ("Without this project.", "A control evaluation reports one detection rate at one budget, and one round of adaptation breaks it without saying so."),
        ("With it.", "The report says which budgets survive adaptation and how to read two monitors that tie on AUROC."),
    ], MARGIN, Inches(4.3), CONTENT_W, Inches(1.8), size=16.5, gap=14)
    footer(s, 13, TOTAL)
    notes(s, "8:25-9:00. Two boxes, existing work and the complement. The sentence to land: "
             "a static control number is an upper bound. That is the counterfactual, and it "
             "is what the TARA section asks for.")

    # 14 implications
    s = blank(prs)
    title(s, "What this means in practice")
    bullets(s, [
        ("Budget first, then compare.", "Report TPR at the deployment's audit budget plus partial AUROC. A single number hides the effect that matters."),
        ("Retrain only if the protocol runs tight.", "The gain exists at 1% and 2% and is gone by 5%. A loose budget should not pay for retraining."),
        ("Score continuously.", "Average the digit's token probabilities: two lines of code, no extra inference, and t-03 went from 0 of 68 to 47 of 68."),
        ("Keep a static canary.", "One adapter dropped AUROC from 0.896 to 0.777. Ship the untrained baseline beside the new monitor."),
        ("Test adaptation, not just detection.", "One attack round plus one adapter costs hours on one GPU and says whether a control number is a floor."),
    ], MARGIN, Inches(1.8), CONTENT_W, Inches(4.6), size=17.5, gap=19)
    footer(s, 14, TOTAL)
    notes(s, "9:00-9:35. This is the slide the audience should photograph. Five items, each a "
             "decision someone can make on Monday. Do not read them: say items two and four, "
             "which are the ones with a number attached.")

    # 15 extensions
    s = blank(prs)
    title(s, "How to extend it for practical effect")
    tf = textbox(s, MARGIN, Inches(1.7), Inches(5.6), Inches(0.4))
    para(tf, "Close the loop", size=17, bold=True, first=True, space_after=0)
    bullets(s, [
        "Retrain on the round-3 attacks (t-04) and see whether 46 of 68 holds. That is the one missing number that could change a conclusion.",
        "Run the ablation: t-02's data with the 3x weight, and t-03's data without it.",
        "A second model pair, to learn whether this is Gemma-12B reading Python.",
        "Hold the budget fixed across rounds, so each retrain is graded where it will be deployed.",
    ], MARGIN, Inches(2.2), Inches(5.6), Inches(3.3), size=14, gap=9)
    tf = textbox(s, Inches(6.95), Inches(1.7), Inches(5.6), Inches(0.4))
    para(tf, "Make it usable", size=17, bold=True, first=True, space_after=0)
    bullets(s, [
        "Move from planted backdoors to the failure modes deployments carry: exfiltration in agentic tool use, reward hacking, credential misuse.",
        "Grade inside the container the deployment uses, with no network.",
        "Calibrate the threshold on a held-out honest split, so the operating point is not set by six programs.",
        "Publish the budget curve as the headline metric for control evaluations.",
    ], Inches(6.95), Inches(2.2), Inches(5.6), Inches(3.3), size=14, gap=9)
    callout(s, "This project is the precursor for a standing loop: one attacker agent and "
               "one defence agent that keep improving against each other, with the budget "
               "curve as the scoreboard. Here the loop ran two rounds on one GPU and still "
               "found the failure mode that makes a one-shot number wrong. Run it "
               "continuously and the defence is measured against the capability it will "
               "actually meet.",
            MARGIN, Inches(5.55), CONTENT_W, Inches(1.35), size=13.5,
            bold_lead="Where this leads.")
    footer(s, 15, TOTAL)
    notes(s, "9:15-9:50. Left column is the research debt; right column is what makes it "
             "matter outside a paper. Land the callout: this is the prototype of a standing "
             "red-team and blue-team loop. If asked for the single most valuable next step, "
             "it is t-04: without it, durability is an assumption.")

    # 16 references
    s = blank(prs)
    title(s, "Links and references")
    left_refs = [
        "Terekhov et al. Adaptive Attacks on Trusted Monitors Subvert AI Control Protocols. ICLR 2026. arXiv:2510.09462",
        "Liu et al. G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment. 2023. arXiv:2303.16634",
        "Hendrycks et al. Measuring Coding Challenge Competence with APPS. 2021. arXiv:2105.09938",
    ]
    right_refs = [
        "Greenblatt et al. AI Control: Improving Safety Despite Intentional Subversion. 2023. arXiv:2312.06942",
        "Report, one page: report/TARA_REPORT.pdf in the repository below.",
        "Code, stored scores, figures and this deck: github.com/Ethancatepete/AI-P2P-Experiment",
    ]
    for refs, left in ((left_refs, MARGIN), (right_refs, Inches(6.95))):
        tf = textbox(s, left, Inches(1.85), Inches(5.6), Inches(4.0))
        first = True
        for r in refs:
            para(tf, r, size=13, first=first, space_after=14)
            first = False
    callout(s, "Everything quoted in this talk comes from the stored per-row scores in "
               "results/round3/scores, so every figure can be rebuilt on a CPU with "
               "talk/make_figures.py.",
            MARGIN, Inches(5.85), CONTENT_W, Inches(0.9), size=13.5, bold_lead="Reproducibility.")
    footer(s, 16, TOTAL)
    notes(s, "Not spoken. Left on screen during questions, which is when citations get asked for.")

    # 17 close
    s = blank(prs)
    tf = textbox(s, MARGIN, Inches(2.5), Inches(11.6), Inches(1.8))
    para(tf, "A control number measured at one budget,", size=30, bold=True, first=True, space_after=2)
    para(tf, "against one attacker, is a ceiling.", size=30, bold=True, space_after=0)
    tf = textbox(s, MARGIN, Inches(4.6), Inches(11.6), Inches(0.9))
    para(tf, "Retraining moved detection in the tail, cost ranking on one adapter, "
             "and the scoring rule decided the sign.", size=17, color=MUTE, first=True,
         space_after=0)
    tf = textbox(s, MARGIN, Inches(5.9), Inches(11.6), Inches(0.4))
    para(tf, "Code, scores and paper: github.com/Ethancatepete/AI-P2P-Experiment",
         size=12, color=MUTE, first=True, space_after=0)
    notes(s, "10:00. Stop talking after the first line. If there is time for one more "
             "sentence, use the second: it names the three results in the order the slides "
             "gave them.")

    out = HERE / "TARA_TALK.pptx"
    prs.save(out)
    print(f"wrote {out} ({out.stat().st_size/1024:.0f} KB, {len(prs.slides.__iter__.__self__._sldIdLst)} slides)")


if __name__ == "__main__":
    build()
