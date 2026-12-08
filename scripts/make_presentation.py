"""Build the four editable research slides after the executed notebook is verified."""

import json
from pathlib import Path

import nbformat
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from ufc_research.models import MODEL_LABELS
from ufc_research.finance import return_metrics
from ufc_research.runs import HYPOTHESIS, REFERENCE, load_run
from ufc_research.sizing import EXPERIENCE_RULE, replay_sizing
from ufc_research.sources import ROOT

STEM = "Cohen Matthew Cherwin Oliver Project"
WIDTH, HEIGHT = 13.333, 7.5
INK = "15233A"
INK_LIGHT = "526178"
WINE = "A72B39"
DARK = "142640"
TEAL = "087052"
GREEN_PANEL = "EAF5EF"
PAPER = "FFFFFF"
PALE = "F0F4FA"
LINE = "DCE3ED"
SOFT = "CEDAF0"
FONT = "Arial"
ASSETS = ROOT / "ui" / "assets"
CODE_URL = "https://github.com/mpc4900/ufc-edge-model/tree/codex/ufc-research-website"


def color(hex_code):
    return RGBColor.from_string(hex_code)


def block(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()
    shape._element.spPr.append(OxmlElement("a:effectLst"))
    return shape


def text(slide, content, x, y, w, h, size, *, fill=INK, weight=False, align=PP_ALIGN.LEFT,
         spacing=1.12, link=None):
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
        if link:
            run.hyperlink.address = link
        run.font.color.rgb = color(fill)
    return box


def footer(slide, note, section, dark=False):
    color_note = SOFT if dark else INK_LIGHT
    block(slide, .70, 6.87, 11.93, .012, "46617F" if dark else LINE)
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
    text(slide, "Why an edge could exist", .72, 4.37, 5.50, .34, 17, fill=SOFT, weight=True)
    text(slide, "Fans might pay a premium to back a favorite fighter. Buyers on the opposite side could benefit if the premium exceeds trading costs.",
         .72, 4.76, 5.45, 1.18, 17, fill=PAPER)
    text(slide, "Why the edge might disappear", 6.84, 4.37, 5.60, .34, 17, fill=SOFT, weight=True)
    text(slide, "Informed traders and market makers can correct the imbalance. We observe prices and outcomes, and cannot identify who traded or why.",
         6.84, 4.76, 5.48, 1.18, 17, fill=PAPER)
    block(slide, .72, 6.15, 4.12, .47, PALE)
    text(slide, "Public GitHub code and reproduction guide", .85, 6.265, 3.90, .25, 11,
         fill=INK, weight=True, link=CODE_URL)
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
        block(slide, .72, y + .36, 6.00, .12, LINE)
        block(slide, .72, y + .36, 6.00 * value / maximum, .12, TEAL if index == 3 else "8D9DB1")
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
    counts = run["metrics"]["split_counts"]
    headline(slide, "METHOD", "How the original model made a pick",
             "Compare logistic regression and two tree models with Polymarket on the same 698 held-out fights.")
    text(slide, "Fit, calibrate, then test", .72, 2.48, 4.40, .32, 17, fill=TEAL, weight=True)
    text(slide, f"Fit on {counts['train']:,} earlier bouts. Use 2024 bouts to calibrate win chances "
         f"({counts['calibration']:,}) and choose the model ({counts['selection']:,}). "
         "Use 2025–26 bouts for the final test.",
         .72, 2.89, 4.46, 1.00, 14.8)
    x, y, w = .72, 4.12, 4.47
    block(slide, x, y, w, .40, DARK)
    columns = (("Forecast", .14, 2.32, PP_ALIGN.LEFT),
               ("Accuracy", 2.37, .92, PP_ALIGN.RIGHT), ("Brier", 3.50, .78, PP_ALIGN.RIGHT))
    for label, offset, width, align in columns:
        text(slide, label, x + offset, y + .075, width, .23, 11.8, fill=PAPER, weight=True, align=align)
    for index, row in enumerate(run["scores"].itertuples(index=False)):
        top = y + .40 + index * .37
        emphasis = row.model_type in ("market", run["metrics"]["protocol"]["primary_model"])
        block(slide, x, top, w, .36, GREEN_PANEL if row.model_type == "market" else PALE if index % 2 else PAPER)
        values = (MODEL_LABELS.get(row.model_type, "Polymarket"), f"{row.accuracy:.1%}", f"{row.brier:.4f}")
        for value, (_, offset, width, align) in zip(values, columns):
            text(slide, value, x + offset, top + .062, width, .24, 12.6, weight=emphasis, align=align)
    text(slide, "Lower Brier scores mean better win probabilities.", x, 6.10, w, .34, 11.6, fill=INK_LIGHT)

    slide.shapes.add_picture(str(ASSETS / "factors.jpg"), Inches(5.39), Inches(2.30), width=Inches(7.20))
    text(slide, "The Factors page explains 19 inputs, including recent form, opponent quality, "
         "striking, grappling, age and reach.", 5.47, 5.83, 7.08, .37, 11.3, fill=INK_LIGHT)
    text(slide, "Paper bets require 3¢/share in expected profit after 2¢/share in assumed costs. "
         "Experience moves the $100 base stake within $50–$150 before caps.",
         5.47, 6.25, 7.08, .48, 12.6, weight=True)
    footer(slide, f"Sources  UFCStats · Polymarket Data API v2 · Model and Factors page · Run {run_id}", "FORECAST TEST")


def money(amount):
    return f"{'−' if amount < 0 else '+'}${abs(amount):,.2f}"


def finding_slide(deck, periods, run_id):
    slide = new_slide(deck)
    weighted = periods[EXPERIENCE_RULE]
    full = weighted["Full backtest"]
    latest = weighted["2026"]
    headline(slide, "RESULT", "2026 gains and a full-run loss",
             "Same original-model picks and prices. Experience weighting changes the paper stake.")
    for y, title, period, accent, background in (
        (2.32, "2026  ·  JAN 24–NOV 21", latest, TEAL, GREEN_PANEL),
        (3.54, "FULL BACKTEST  ·  JAN 2025–NOV 2026", full, WINE, PALE),
    ):
        block(slide, .72, y, 4.31, 1.10, background)
        text(slide, title, .88, y + .10, 3.94, .22, 10.8, fill=INK_LIGHT, weight=True)
        text(slide, money(period["net_profit"]), .88, y + .31, 3.92, .50, 31, fill=accent, weight=True, spacing=1)
        text(slide, f"{period['estimate']:+.2%} ROI  ·  {period['settled']:,} settled bets".replace("-", "−"),
             .89, y + .81, 3.94, .23, 11.6, fill=INK_LIGHT)
    text(slide, f"Full-run ROI standard error {100 * full['se']:.2f} percentage points. "
         f"The rule lost ${abs(full['estimate']) * 100:.2f} per $100 settled.",
         .72, 4.84, 4.31, .72, 13.2, weight=True)
    text(slide, "Next test", .72, 5.68, 4.30, .26, 14, fill=TEAL, weight=True)
    text(slide, "Indicative prices and assumed costs limit inference. Freeze the rule and test new cards "
         "using recorded asks, available size and fees.",
         .72, 5.99, 4.32, .74, 12.6)
    slide.shapes.add_picture(str(ASSETS / "backtest.jpg"), Inches(5.34), Inches(2.25), width=Inches(7.16))
    footer(slide, f"Sources  Backtest screen and notebook replay from the same archived ledger inputs · Run {run_id}", "PAPER RETURNS")


def main():
    folder = Path("research/deliverables")
    notebook = nbformat.read(folder / (STEM + ".ipynb"), as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code" and (cell.execution_count is None or any(
                result.output_type == "error" for result in cell.outputs)):
            raise ValueError("Presentation requires a successfully executed notebook")
    run_id = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    run = load_run(REFERENCE / run_id, ["scores", "data", "predictions"])
    notebook_economic = json.loads(Path("work/notebook_outputs/reproduced_economic.json").read_text())
    if abs(notebook_economic["estimate"] - run["metrics"]["economic"]["estimate"]) > 1e-9:
        raise ValueError("Notebook return differs from the reference")
    periods = json.loads(Path("work/notebook_outputs/reproduced_experience_returns.json").read_text())
    config = run["config"]
    protocol = run["metrics"]["protocol"]
    original = run["predictions"].loc[run["predictions"]["model_type"].eq(protocol["primary_model"])]
    _, ledger, _ = replay_sizing(original, run["data"], config, flat_stake=config["cash_budget"],
                                threshold=protocol["threshold"], entry_cost=config["cost_per_share"],
                                rules=(EXPERIENCE_RULE,))
    for label, recorded in periods[EXPERIENCE_RULE].items():
        sample = ledger if label == "Full backtest" else ledger.loc[ledger["fight_date"].str.startswith(label)]
        verified = return_metrics(sample, config)
        for key in ("net_profit", "estimate", "se", "settled"):
            if not np.isclose(recorded[key], verified[key], atol=1e-9):
                raise ValueError(f"Notebook and website disagree for {label} {key}")
    deck = Presentation()
    deck.slide_width = Inches(WIDTH)
    deck.slide_height = Inches(HEIGHT)
    deck.core_properties.title = "Can public UFC statistics beat Polymarket prices?"
    deck.core_properties.author = "Matthew Cohen and Oliver Cherwin"
    deck.core_properties.subject = "Quantitative Methods and Data Analysis in Finance"
    question_slide(deck)
    data_slide(deck, run["metrics"], run_id)
    method_slide(deck, run, run_id)
    finding_slide(deck, periods, run_id)
    assert len(deck.slides) == 4
    deck.save(folder / (STEM + ".pptx"))


if __name__ == "__main__":
    main()
