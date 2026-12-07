"""Build the four editable research slides after the executed notebook is verified."""

import json
from pathlib import Path

import nbformat
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from ufc_research.models import MODEL_LABELS
from ufc_research.runs import HYPOTHESIS, REFERENCE, load_run

STEM = "Cohen Matthew Cherwin Oliver Project"
WIDTH, HEIGHT = 13.333, 7.5
INK = "201D1D"
INK_LIGHT = "554B4B"
WINE = "A72B31"
DARK = "251E20"
ROSE = "F5E4E2"
PAPER = "FFFFFF"
PALE = "F6F2EF"
LINE = "E3D9D3"
SOFT = "F0D9D8"
FONT = "Arial"


def color(hex_code):
    return RGBColor.from_string(hex_code)


def block(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()
    return shape


def text(slide, content, x, y, w, h, size, *, fill=INK, weight=False, align=PP_ALIGN.LEFT, spacing=1.12):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = frame.margin_right = Inches(0)
    frame.margin_top = frame.margin_bottom = Inches(0)
    lines = str(content).split("\n")
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_before = paragraph.space_after = Pt(0)
        paragraph.line_spacing = spacing
        run = paragraph.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = weight
        run.font.color.rgb = color(fill)
    return box


def footer(slide, note, section, dark=False):
    color_note = SOFT if dark else INK_LIGHT
    block(slide, .70, 6.87, 11.93, .012, "6C5052" if dark else LINE)
    text(slide, note, .70, 7.02, 10.4, .22, 9.3, fill=color_note)
    text(slide, section, 10.8, 7.01, 1.83, .25, 9.7, fill=color_note, weight=True, align=PP_ALIGN.RIGHT)


def new_slide(deck, background=PAPER):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(background)
    return slide


def headline(slide, number, title, detail):
    text(slide, number, .70, .43, 11.9, .30, 12, fill=WINE, weight=True)
    text(slide, title, .70, .88, 11.95, .70, 35, weight=True, spacing=1.01)
    text(slide, detail, .70, 1.68, 11.85, .60, 17, fill=INK_LIGHT)


def question_slide(deck):
    slide = new_slide(deck, DARK)
    text(slide, "AMERICAN UNIVERSITY  /  QUANTITATIVE METHODS AND DATA ANALYSIS IN FINANCE",
         .70, .50, 12.0, .30, 11.5, fill=SOFT, weight=True)
    text(slide, "Can public UFC statistics\nbeat Polymarket prices?", .70, 1.02, 11.8, 1.58, 43,
         fill=PAPER, weight=True, spacing=1.02)
    block(slide, .72, 2.86, .045, 1.13, "D96D70")
    text(slide, HYPOTHESIS, .95, 2.91, 11.35, 1.03, 19, fill=PAPER)
    text(slide, "Why an edge could exist", .72, 4.50, 5.50, .34, 17, fill=SOFT, weight=True)
    text(slide, "Fans might pay a premium to back a favorite fighter. Buyers on the opposite side could benefit if the premium exceeds trading costs.",
         .72, 4.93, 5.45, 1.18, 17, fill=PAPER)
    text(slide, "Why the edge might disappear", 6.84, 4.50, 5.60, .34, 17, fill=SOFT, weight=True)
    text(slide, "Informed traders and market makers can correct the imbalance. We observe prices and outcomes, and cannot identify who traded or why.",
         6.84, 4.93, 5.48, 1.18, 17, fill=PAPER)
    footer(slide, "Matthew Cohen & Oliver Cherwin   ·   Ioannis Spyridopoulos   ·   Fall 2026", "ECONOMIC QUESTION", dark=True)


def data_slide(deck, metrics, run_id):
    slide = new_slide(deck)
    test = metrics["test"]
    count = metrics["counts"]
    headline(slide, "DATA", f"From public records to {test['common_bouts']:,} test fights",
             "UFCStats supplied bout records and fighter history. Polymarket supplied contracts and prices for both outcomes.")
    stages = [
        ("Verified, uniquely matched UFC bouts", count["verified_market_bouts"]),
        ("Matched bouts with two eligible prices", count["paired_quote_bouts"]),
        ("Paired prices and eligible fighter inputs", count["paired_price_bouts_with_eligible_features"]),
        ("Common final forecast test", test["common_bouts"]),
    ]
    maximum = stages[0][1]
    for index, (label, value) in enumerate(stages):
        y = 2.65 + index * .85
        text(slide, label, .72, y, 5.75, .27, 14, weight=index == 3)
        text(slide, f"{value:,}", 5.63, y - .02, 1.10, .31, 17, weight=True, align=PP_ALIGN.RIGHT)
        block(slide, .72, y + .36, 6.00, .12, "E9E0DB")
        block(slide, .72, y + .36, 6.00 * value / maximum, .12, WINE if index == 3 else "987C7E")
    block(slide, 7.22, 2.47, 5.38, 3.89, PALE)
    text(slide, f"{test['common_cards']} UFC cards", 7.53, 2.71, 4.8, .46, 24, weight=True)
    text(slide, "January 2025–November 2026 common test", 7.53, 3.25, 4.72, .32, 15, fill=INK_LIGHT)
    text(slide, "One record per bout. The cutoff was midnight UTC on the day before the UFC card date.",
         7.53, 3.92, 4.58, .87, 17)
    text(slide, "Excluded unclear matches, fighters with no prior UFC bouts, and missing or stale paired prices.",
         7.53, 5.02, 4.52, 1.02, 17)
    footer(slide, f"Sources  UFCStats archive revision 35c0f22  ·  Polymarket Data API v2  ·  Run {run_id}", "MATCHED SAMPLE")


def method_slide(deck, run, run_id):
    slide = new_slide(deck)
    m = run["metrics"]
    headline(slide, "METHOD",
             "The market forecast had the lowest error",
             "All four forecasts use the same 698 decisive bouts. Lower Brier score and log loss indicate better probabilities.")
    text(slide, "Statistics-only inputs", .72, 2.66, 4.00, .32, 17, fill=WINE, weight=True)
    text(slide, "Prior results, opponent rating, recent form, striking and grappling rates, age and reach.",
         .72, 3.07, 3.74, .97, 16)
    text(slide, "Chronological protocol", .72, 4.13, 3.99, .32, 17, fill=WINE, weight=True)
    text(slide, f"Fit {m['split_counts']['train']:,} earlier fights. In 2024, calibrate on "
         f"{m['split_counts']['calibration']:,} fights and select the primary model on "
         f"{m['split_counts']['selection']:,}. Evaluate on 2025–26 without refitting.",
         .72, 4.57, 3.94, 1.43, 16)
    x, y, w = 5.00, 2.61, 7.60
    block(slide, x, y, w, .44, DARK)
    for label, offset, width, align in (("Forecast", .19, 3.0, PP_ALIGN.LEFT),
            ("Brier", 3.55, .90, PP_ALIGN.RIGHT), ("Log loss", 4.75, 1.05, PP_ALIGN.RIGHT),
            ("Accuracy", 6.13, 1.18, PP_ALIGN.RIGHT)):
        text(slide, label, x + offset, y + .09, width, .24, 13, fill=PAPER, weight=True, align=align)
    for index, row in enumerate(run["scores"].itertuples(index=False)):
        top = y + .44 + index * .54
        emphasis = row.model_type in ("market", m["protocol"]["primary_model"])
        block(slide, x, top, w, .53, ROSE if row.model_type == "market" else PALE if index % 2 else PAPER)
        label = MODEL_LABELS.get(row.model_type, "Polymarket proxy")
        if row.model_type == m["protocol"]["primary_model"]:
            label += " (primary)"
        text(slide, label, x + .19, top + .12, 3.54, .28, 15, weight=emphasis)
        for value, offset, width in ((f"{row.brier:.4f}", 3.55, .90), (f"{row.log_loss:.4f}", 4.75, 1.05),
                                     (f"{row.accuracy:.1%}", 6.13, 1.18)):
            text(slide, value, x + offset, top + .12, width, .27, 15, weight=emphasis, align=PP_ALIGN.RIGHT)
    text(slide, "The tree models test for nonlinear effects. The market benchmark uses both token prices. "
         "The paper rule requires 3¢/share in expected value after 2¢ assumed friction and budgets $100 per position.",
         x, 5.44, w, 1.09, 15.2, fill=INK_LIGHT)
    footer(slide, f"Sources  UFCStats and Polymarket Data API v2  ·  Common-cohort results from {run_id}", "FORECAST TEST")


def finding_slide(deck, run, run_id):
    slide = new_slide(deck)
    econ = run["metrics"]["economic"]
    headline(slide, "RESULT", "The paper strategy lost money after assumed costs",
             "The one-sided test found insufficient evidence of positive returns for this rule.")
    block(slide, .72, 2.45, 11.88, 2.08, DARK)
    text(slide, f"{econ['estimate']:.2%}".replace("-", "−"), 1.05, 2.67, 4.4, .86, 52, fill=PAPER, weight=True, spacing=1)
    text(slide, "Net simulation ROI", 1.09, 3.68, 4.27, .31, 17, fill=SOFT)
    text(slide, f"95% interval  {econ['ci_low']:.2%} to +{econ['ci_high']:.2%}".replace("-", "−"),
         5.25, 2.82, 6.85, .38, 21, fill=PAPER, weight=True)
    text(slide, f"Card-bootstrap SE  {100 * econ['se']:.2f} percentage points   ·   p = {econ['one_sided_p']:.3f}",
         5.25, 3.43, 6.87, .36, 16, fill=PAPER)
    text(slide, f"{econ['settled']} of {econ['positions']} positions settled   ·   "
         f"${abs(econ['net_profit']):,.0f} net loss on ${econ['initial_cash_outlay']:,.0f} cash",
         5.25, 3.89, 7.0, .29, 14, fill=SOFT)
    text(slide, "Why to be skeptical", .72, 4.99, 5.61, .34, 17, fill=WINE, weight=True)
    text(slide, "Historical prices lack executable depth and verified fees. Market coverage and price timing can change the result.",
         .72, 5.43, 5.54, 1.04, 16.2)
    text(slide, "The next test", 6.92, 4.99, 5.50, .34, 17, fill=WINE, weight=True)
    text(slide, "Collect contemporaneous asks, sizes and fees before fights. Lock the rule in advance and track an independent popularity measure.",
         6.92, 5.43, 5.54, 1.08, 16.2)
    footer(slide, f"Sources  Polymarket v2 indicative histories and verified UFC outcomes  ·  Run {run_id}", "ECONOMIC TEST")


def main():
    folder = Path("research/deliverables")
    notebook = nbformat.read(folder / (STEM + ".ipynb"), as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code" and (cell.execution_count is None or any(
                result.output_type == "error" for result in cell.outputs)):
            raise ValueError("Presentation requires a successfully executed notebook")
    run_id = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    run = load_run(REFERENCE / run_id, ["scores"])
    notebook_economic = json.loads(Path("work/notebook_outputs/reproduced_economic.json").read_text())
    if abs(notebook_economic["estimate"] - run["metrics"]["economic"]["estimate"]) > 1e-9:
        raise ValueError("Notebook return differs from the reference")
    deck = Presentation()
    deck.slide_width = Inches(WIDTH)
    deck.slide_height = Inches(HEIGHT)
    deck.core_properties.title = "Can public UFC statistics beat Polymarket prices?"
    deck.core_properties.author = "Matthew Cohen and Oliver Cherwin"
    deck.core_properties.subject = "Quantitative Methods and Data Analysis in Finance"
    question_slide(deck)
    data_slide(deck, run["metrics"], run_id)
    method_slide(deck, run, run_id)
    finding_slide(deck, run, run_id)
    assert len(deck.slides) == 4
    deck.save(folder / (STEM + ".pptx"))


if __name__ == "__main__":
    main()
