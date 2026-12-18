"""Build the four research slides from the executed notebook and frozen run."""

import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from ufc_research.features import FEATURE_INFO, FEATURES
from ufc_research.finance import DECISION_INPUTS, cash_math, market_resolutions, return_metrics, select_positions
from ufc_research.models import MODEL_LABELS
from ufc_research.runs import REFERENCE, load_models, load_run
from ufc_research.sizing import EXPERIENCE_RULE, replay_sizing
from ufc_research.sources import ROOT

STEM = "Cohen Matthew Cherwin Oliver Project"
WIDTH, HEIGHT = 11.0, 8.5
LEFT, CONTENT = .50, 10.0
INK = "000000"
PAPER = "FFFFFF"
LINE = INK
FONT = "Arial"
ASSETS = ROOT / "ui" / "assets"
CODE_URL = "https://github.com/mpc4900/ufc-edge-model"
WEB_URL = "https://ufc-edge-research.streamlit.app/"
PHOTO_URL = "https://commons.wikimedia.org/wiki/File:Chris_Weidman_knock_out_Anderson_Silva_at_UFC_162..jpg"


def color(hex_code):
    return RGBColor.from_string(hex_code)


def block(slide, x, y, w, h, fill):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(fill)
    shape.line.fill.background()
    shape._element.spPr.append(OxmlElement("a:effectLst"))
    shape._element.xpath("./p:style/a:effectRef")[0].set("idx", "0")
    return shape


def text(slide, content, x, y, w, h, size=12, *, bold=False, align=PP_ALIGN.LEFT,
         italic=False, link=None, font=FONT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = frame.margin_right = Inches(0)
    frame.margin_top = frame.margin_bottom = Inches(0)
    for index, line in enumerate(str(content).split("\n")):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_before = paragraph.space_after = Pt(0)
        paragraph.line_spacing = 1.07
        run = paragraph.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color(INK)
    if link:
        box.click_action.hyperlink.address = link
    return box


def section(slide, title, y, *, x=LEFT, w=CONTENT):
    text(slide, title, x, y, w, .26, 12.2, bold=True)
    block(slide, x, y + .29, w, .008, LINE)


def new_slide(deck, title, page, section_name):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(PAPER)
    text(slide, "QUANTITATIVE METHODS AND DATA ANALYSIS IN FINANCE", LEFT, .17, 5.25, .18,
         8.0, bold=True)
    text(slide, "MATTHEW COHEN  |  OLIVER CHERWIN", 6.15, .17, 4.35, .18, 8.5,
         bold=True, align=PP_ALIGN.RIGHT)
    block(slide, LEFT, .43, CONTENT, .028, INK)
    text(slide, title, LEFT, .61, CONTENT, .68, 22, bold=True)
    block(slide, LEFT, 8.03, CONTENT, .009, LINE)
    text(slide, "UFC Edge Research", LEFT, 8.16, 4.3, .24, 12, font="Georgia")
    text(slide, "AMERICAN UNIVERSITY  |  " + section_name.upper(), 5.15, 8.20, 4.85, .17, 8,
         align=PP_ALIGN.RIGHT)
    text(slide, str(page), 10.12, 8.17, .38, .20, 9, align=PP_ALIGN.RIGHT)
    return slide


def source_note(slide, sources):
    text(slide, sources, LEFT, 7.70, CONTENT, .27, 8.0)


def metrics_row(slide, items, y):
    width = CONTENT / len(items)
    for index, (value, label) in enumerate(items):
        x = LEFT + index * width
        if index:
            block(slide, x, y + .04, .009, .66, LINE)
        text(slide, value, x + .14, y, width - .28, .41, 21, bold=True)
        text(slide, label, x + .14, y + .42, width - .28, .30, 10.6)


def table(slide, x, y, widths, headers, rows, *, size=11.1, row_h=.41, total=False):
    width = sum(widths)
    block(slide, x, y, width, .009, LINE)
    offset = x
    for index, (header, cell_width) in enumerate(zip(headers, widths)):
        alignment = PP_ALIGN.LEFT if index == 0 else PP_ALIGN.RIGHT
        text(slide, header, offset + .11, y + .085, cell_width - .22, .25,
             10.5, bold=True, align=alignment)
        offset += cell_width
    for number, row in enumerate(rows):
        top = y + .37 + number * row_h
        last = total and number == len(rows) - 1
        block(slide, x, top, width, .012 if last else .006, LINE)
        offset = x
        for index, (value, cell_width) in enumerate(zip(row, widths)):
            alignment = PP_ALIGN.LEFT if index == 0 else PP_ALIGN.RIGHT
            text(slide, value, offset + .11, top + .09, cell_width - .22, row_h - .10,
                 size, bold=last, align=alignment)
            offset += cell_width
    block(slide, x, y + .37 + len(rows) * row_h, width, .007, LINE)


def monochrome_picture(slide, path, x, y, w):
    picture = slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    picture._element.blipFill.blip.append(OxmlElement("a:grayscl"))
    return picture


def money(amount, digits=2):
    sign = "−" if amount < 0 else "+"
    return f"{sign}${abs(amount):,.{digits}f}"


def pct(rate, digits=2):
    return f"{rate:.{digits}%}".replace("-", "−")


def question_slide(deck, run, run_id):
    slide = new_slide(deck, "Can a UFC model beat Polymarket?", 1, "Research question")
    primary = run["metrics"]["protocol"]["primary_model"]
    scores = run["scores"].set_index("model_type")
    section(slide, "Hypothesis", 1.40)
    text(slide, "We test the hypothesis that public fighter statistics cannot consistently generate positive net returns against Polymarket after costs.",
         LEFT, 1.83, CONTENT, .64, 16, bold=True)
    text(slide, "H₀   Expected net ROI ≤ 0       H₁   Expected net ROI > 0       α = 5%",
         LEFT, 2.50, CONTENT, .25, 11.5)
    section(slide, "Market intuition", 2.95)
    text(slide, "Fan demand", LEFT, 3.34, 4.70, .24, 13.2, bold=True)
    text(slide, "Popular favorites may be overpriced.", LEFT, 3.66, 4.70, .26, 12.5)
    block(slide, 5.50, 3.33, .009, .65, LINE)
    text(slide, "Informed trading", 5.77, 3.34, 4.73, .24, 13.2, bold=True)
    text(slide, "Market participants may remove the edge.", 5.77, 3.66, 4.73, .26, 12.5)

    section(slide, f"Forecast comparison | {run['metrics']['test']['common_bouts']:,} test fights", 4.23)
    score_rows = [
        (MODEL_LABELS.get(row.model_type, "Polymarket"), pct(row.accuracy, 1), f"{row.brier:.4f}")
        for row in run["scores"].itertuples(index=False)
    ]
    table(slide, LEFT, 4.66, (2.75, 1.22, 1.03), ("Forecast", "Accuracy", "Brier ↓"), score_rows,
          size=12.0, row_h=.43)
    gap = 100 * (scores.loc["market", "accuracy"] - scores.loc[primary, "accuracy"])
    text(slide, f"Market accuracy advantage  +{gap:.1f} pp", LEFT, 6.90, 5.00, .25, 11.1, bold=True)
    monochrome_picture(slide, ASSETS / "ufc-fight.jpg", 6.00, 4.66, 4.50)
    text(slide, "UFC 162 · Weidman vs. Silva | Kevlar / Wikimedia Commons (PD)", 6.00, 7.24, 4.50, .21,
         8.2, link=PHOTO_URL)
    text(slide, "Research notebook and code", LEFT, 7.24, 3.10, .23, 10.5, bold=True, link=CODE_URL)
    text(slide, "Live website", 3.65, 7.24, 1.85, .23, 10.5, bold=True, link=WEB_URL,
         align=PP_ALIGN.RIGHT)
    source_note(slide, f"Sources  |  UFCStats archive 35c0f22, Polymarket Data API v2, research notebook  |  Run {run_id}")
    return slide


def data_slide(deck, run, weights, example, run_id):
    slide = new_slide(deck, "From pre-fight statistics to a paper bet", 2, "Data and model")
    metrics = run["metrics"]
    counts = metrics["counts"]
    section(slide, "UFCStats + Polymarket data", 1.37)
    metrics_row(slide, [
        (f"{counts['verified_market_bouts']:,}", "Verified matches"),
        (f"{counts['paired_quote_bouts']:,}", "Paired prices"),
        (f"{counts['paired_price_bouts_with_eligible_features']:,}", "Eligible fighter inputs"),
        (f"{metrics['test']['common_bouts']:,}", "Common test fights"),
    ], 1.79)
    text(slide, f"{metrics['test']['common_cards']} cards  |  Jan. 2025–Nov. 21, 2026  |  Cutoff 00:00 UTC day before card",
         LEFT, 2.61, CONTENT, .24, 11.4)
    text(slide, "Excluded unclear matchups, missing histories and unusable quotes.", LEFT, 2.93, CONTENT, .24,
         11.0)

    section(slide, "Chronological model development", 3.27)
    splits = metrics["split_counts"]
    metrics_row(slide, [
        (f"{splits['train']:,}", "Training bouts"),
        (f"{splits['calibration']:,}", "Calibrate · H1 2024"),
        (f"{splits['selection']:,}", "Select by log loss · 2024"),
        (f"{metrics['test']['common_bouts']:,}", "Test · 2025–26"),
    ], 3.67)
    section(slide, "Logistic regression", 4.58)
    card = run["model_cards"]["historical"]["logistic"]
    text(slide, f"{len(FEATURES)} inputs · L2 regularization (C = {card['selected_setting']:.2f})",
         LEFT, 4.97, 4.88, .28, 12.1, bold=True)
    text(slide, "History   Prior bouts, win rate, recent form, Elo\nTechnique   Striking, takedowns, control\nPhysical   Age, reach, height, division, rounds",
         LEFT, 5.34, 4.88, .75, 11.7)
    text(slide, f"Two fighter orders averaged · Calibration slope {card['calibration_slope']:.2f}",
         LEFT, 6.15, 4.95, .28, 10.5)
    table(slide, 5.60, 4.95, (3.45, 1.45),
          ("Largest fighter-difference weights", "Weight"), weights, size=10.8, row_h=.31)
    text(slide, "Raw log-odds weight per standard deviation", 5.60, 6.57, 4.90, .19,
         10.0)

    section(slide, f"Trade decision | {example['fighter_a']} vs. {example['fighter_b']}", 6.79)
    probability_cents = 100 * example["selected_probability"]
    price_cents = 100 * example["entry_price"]
    cost_cents = 100 * example["cost_per_share"]
    gap_cents = 100 * example["edge_after_cost"]
    hurdle_cents = 100 * example["threshold"]
    text(slide, f"{probability_cents:.1f}¢ fair value − {price_cents:.0f}¢ price − {cost_cents:.0f}¢ cost = "
         f"{gap_cents:.1f}¢ EV < {hurdle_cents:.0f}¢ hurdle",
         LEFT, 7.15, 8.26, .32, 15.0, bold=True)
    text(slide, example["decision"], 8.89, 7.15, 1.61, .32, 15.0,
         bold=True, align=PP_ALIGN.RIGHT)
    source_note(slide, f"Sources  |  UFCStats, Polymarket Data API v2, saved regression and worked example  |  Run {run_id}")
    return slide


def result_slide(deck, run, comparison, run_id):
    slide = new_slide(deck, "Underdogs drove the flat-stake loss", 3, "Primary result")
    economic = run["metrics"]["economic"]
    total = comparison["total"]
    underdog = next(row for row in comparison["positions_by_side"] if row["Model backed"] == "Underdog")
    section(slide, "Primary test | $100 per bet", 1.37)
    metrics_row(slide, [
        (money(economic["net_profit"]), "Net paper P&L"),
        (pct(economic["estimate"]), "Return on settled cash"),
        (f"{100 * economic['se']:.2f} pp", "Card-bootstrap standard error"),
        (f"{economic['one_sided_p']:.3f}", "One-sided p-value"),
    ], 1.78)
    text(slide, f"95% confidence interval {pct(economic['ci_low'])} to {pct(economic['ci_high'])}  |  p > 0.05",
         LEFT, 2.59, CONTENT, .25, 10.8)
    section(slide, "Model picks vs. buying the favorite on the same fights", 3.00)
    rows = []
    for row in [*comparison["positions_by_side"], total]:
        rows.append((
            row["Model backed"], str(row["Positions"]), str(row["Settled"]),
            money(row["Model P&L ($)"]), pct(row["Model ROI (%)"] / 100),
            money(row["Favorite P&L ($)"]), pct(row["Favorite ROI (%)"] / 100),
        ))
    table(slide, LEFT, 3.39, (1.95, .89, .85, 1.64, 1.15, 1.94, 1.58),
          ("Model backed", "Bets", "Settled", "Model P&L", "Model ROI", "Favorite P&L", "Favorite ROI"),
          rows, size=11.2, row_h=.46, total=True)
    text(slide, f"{underdog['Positions'] / total['Positions']:.1%} underdog bets  |  "
         "$100 per bet, 2¢ per share assumed cost  |  One unsupported payout excluded",
         LEFT, 5.20, CONTENT, .43, 11.1)
    section(slide, "Benchmark on all 698 common test fights", 5.76)
    common = comparison["common_test"]
    model = common["model"]
    text(slide, "BUY THE FAVORITE", LEFT, 6.14, 4.75, .19, 10.8, bold=True)
    text(slide, f"{money(common['favorite_profit'])}  |  {pct(common['favorite_profit'] / common['favorite_cash'])} ROI",
         LEFT, 6.43, 4.75, .32, 16.2, bold=True)
    text(slide, f"{common['fights']} bets on ${common['favorite_cash']:,.0f}", LEFT, 6.77, 4.75, .19, 10.3)
    block(slide, 5.50, 6.14, .009, .85, LINE)
    text(slide, "MODEL WITH PASSES", 5.77, 6.14, 4.73, .19, 10.8, bold=True)
    text(slide, f"{money(model['net_profit'])}  |  {pct(model['estimate'])} ROI", 5.77, 6.43, 4.73, .32, 16.2, bold=True)
    text(slide, f"{model['settled']} bets on ${model['initial_cash_outlay']:,.0f}", 5.77, 6.77, 4.73, .19, 10.3)
    source_note(slide, f"Sources  |  Saved flat-stake ledger, verified payouts and research notebook  |  Run {run_id}")
    return slide


def market_quote_table(slide, run):
    quotes = pd.DataFrame(json.loads((ASSETS / "market-quote-example.json").read_text()))
    if not (quotes.status_a.eq("available") & quotes.status_b.eq("available")).all():
        raise ValueError("Presentation quotes must have two verified asks")
    protocol = run["metrics"]["protocol"]
    cost = run["config"]["cost_per_share"]
    threshold = protocol["threshold"]
    prices = quotes.assign(price_a=quotes.ask_a, price_b=quotes.ask_b, quote_status="paired")
    decisions = select_positions(prices[DECISION_INPUTS], threshold, cost, run["config"]["cash_budget"])
    rows = [
        (row.selected_fighter, pct(row.selected_probability, 1), f"{row.entry_price * 100:.0f}¢",
         f"{row.edge_after_cost * 100:+.1f}¢", "Bet" if row.decision == "POSITION" else "Pass")
        for row in decisions.itertuples(index=False)
    ]
    retrieved = pd.Timestamp(quotes.fetched_a.iloc[0])
    text(slide, "LIVE MARKET CAPTURE  |  UFC 335", 5.60, 2.40, 4.90, .25, 11.5, bold=True)
    text(slide, f"Pre-fight quotes retrieved {retrieved:%b. %d, %Y · %H:%M} UTC", 5.60, 2.71, 4.90, .20, 10.2,
         link=quotes.market_url.iloc[0])
    table(slide, 5.60, 2.99, (1.75, .89, .67, .81, .78), ("Best EV side", "Win %", "Ask", "EV", "Paper"),
          rows, size=10.1, row_h=.31)
    text(slide, f"{cost * 100:.0f}¢ cost / share  |  {threshold * 100:.0f}¢ EV hurdle  |  Simulated signals", 5.60, 4.37, 4.90, .20, 10.0)


def exploration_slide(deck, run, periods, run_id):
    slide = new_slide(deck, "Exploratory staking and our reflections", 4, "Reflection and next test")
    section(slide, "Exploratory results", 1.37)
    text(slide, "Experience weighting and win-chance floors came after the saved flat-stake test, using the same fights.",
         LEFT, 1.80, CONTENT, .53, 13.0, bold=True)

    text(slide, "NET PAPER P&L BY YEAR", LEFT, 2.40, 4.72, .26, 11.5, bold=True)
    rows = []
    for period in ("2025", "2026", "Full backtest"):
        flat = periods["Flat stake"][period]
        weighted = periods[EXPERIENCE_RULE][period]
        rows.append((period, money(flat["net_profit"]), money(weighted["net_profit"])))
    table(slide, LEFT, 2.72, (1.51, 1.46, 1.98), ("Period", "Flat stake", "Experience-weighted"),
          rows, size=11.5, row_h=.42, total=True)
    text(slide, "$50–$150 before caps, based on the less experienced fighter’s prior UFC bouts.",
         LEFT, 4.46, 4.95, .50, 11.3)
    text(slide, "Limits  |  Indicative prices, assumed fees, omitted injury information.",
         LEFT, 4.99, 4.98, .36, 10.7)
    market_quote_table(slide, run)
    monochrome_picture(slide, ASSETS / "backtest.jpg", 5.98, 4.64, 4.32)
    text(slide, "Website backtest · 2026 view", 5.98, 7.42, 4.32, .18, 9.0, align=PP_ALIGN.CENTER, link=WEB_URL)

    section(slide, "Personal reflections", 5.48, w=4.95)
    text(slide, "Matthew Cohen", LEFT, 5.86, 4.95, .21, 12.1, bold=True)
    text(slide, "I’d lock the staking rules before testing the model.", LEFT, 6.10, 4.95, .25, 11.7)
    text(slide, "Oliver Cherwin", LEFT, 6.43, 4.95, .21, 12.1, bold=True)
    text(slide, "I’d save the original quotes and verify each fighter match.", LEFT, 6.68, 4.95, .25, 11.7)
    text(slide, "Next test", LEFT, 7.11, 1.0, .21, 11.4, bold=True)
    text(slide, "New cards with fixed rules, timestamped asks, depth and actual fees.", 1.52, 7.10, 3.93, .48, 11.3)
    source_note(slide, f"Sources  |  Research notebook, exploratory replay and saved Polymarket CLOB quotes  |  Run {run_id}")
    return slide


def verify_favorite_comparison(run, comparison):
    ledger = run["ledger"]
    positions = ledger.loc[ledger.decision.eq("POSITION")].copy()
    favorite_a = positions.price_a.ge(positions.price_b)
    positions["side_group"] = np.select(
        [positions.price_a.eq(positions.price_b), positions.selected_side.eq("a").eq(favorite_a)],
        ["Tied market", "Favorite"], default="Underdog",
    )
    paid = positions.loc[positions.settlement_status.eq("settled")].copy()
    favorite_pnl = []
    for row in paid.itertuples(index=False):
        side = "a" if row.price_a >= row.price_b else "b"
        market_a = row.price_a / (row.price_a + row.price_b)
        favorite_pnl.append(cash_math(
            market_a if side == "a" else 1 - market_a,
            getattr(row, f"price_{side}"), row.cost_per_share, row.budget,
            getattr(row, f"payout_{side}"),
        )["net_profit"])
    paid["market_pnl"] = favorite_pnl
    for row in [*comparison["positions_by_side"], comparison["total"]]:
        label = row["Model backed"]
        selected = positions if label == "All model positions" else positions.loc[positions.side_group.eq(label)]
        settled = paid if label == "All model positions" else paid.loc[paid.side_group.eq(label)]
        cash = settled.initial_cash_outlay.sum()
        expected = (len(selected), len(settled), cash, settled.net_profit.sum(), settled.market_pnl.sum(),
                    100 * settled.net_profit.sum() / cash, 100 * settled.market_pnl.sum() / cash)
        recorded = (row["Positions"], row["Settled"], row["Cash per strategy ($)"],
                    row["Model P&L ($)"], row["Favorite P&L ($)"], row["Model ROI (%)"], row["Favorite ROI (%)"])
        np.testing.assert_allclose(recorded, expected, atol=1e-8)

    config = run["config"]
    primary = run["metrics"]["protocol"]["primary_model"]
    common = run["predictions"].loc[run["predictions"].model_type.eq(primary) & run["predictions"].common_test]
    common = common.merge(market_resolutions(run["data"])[
        ["bout_id", "payout_a", "payout_b", "resolution_status"]
    ], on="bout_id", validate="one_to_one")
    common = common.loc[common.resolution_status.eq("verified")]
    favorite_a = common.price_a.ge(common.price_b)
    market_price = common.price_a.where(favorite_a, common.price_b)
    payout = common.payout_a.where(favorite_a, common.payout_b)
    market_profit = config["cash_budget"] * (payout / (market_price + config["cost_per_share"]) - 1)
    model = return_metrics(ledger.loc[ledger.bout_id.isin(common.bout_id)], config, inference=False)
    reported = comparison["common_test"]
    np.testing.assert_allclose(
        [reported["fights"], reported["favorite_profit"], reported["favorite_cash"],
         reported["model"]["settled"], reported["model"]["net_profit"],
         reported["model"]["initial_cash_outlay"], reported["model"]["estimate"]],
        [len(common), market_profit.sum(), len(common) * config["cash_budget"], model["settled"], model["net_profit"],
         model["initial_cash_outlay"], model["estimate"]],
        atol=1e-8,
    )


def main():
    folder = Path("research/deliverables")
    notebook = nbformat.read(folder / (STEM + ".ipynb"), as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code" and (cell.execution_count is None or any(
                result.output_type == "error" for result in cell.outputs)):
            raise ValueError("Presentation requires a successfully executed notebook")
    run_id = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    run = load_run(REFERENCE / run_id, ["scores", "data", "predictions", "ledger"])
    output = Path("work/notebook_outputs")
    notebook_economic = json.loads((output / "reproduced_economic.json").read_text())
    if abs(notebook_economic["estimate"] - run["metrics"]["economic"]["estimate"]) > 1e-9:
        raise ValueError("Notebook return differs from the reference")
    periods = json.loads((output / "reproduced_experience_returns.json").read_text())
    comparison = json.loads((output / "reproduced_favorite_comparison.json").read_text())
    verify_favorite_comparison(run, comparison)

    config = run["config"]
    protocol = run["metrics"]["protocol"]
    original = run["predictions"].loc[run["predictions"].model_type.eq(protocol["primary_model"])]
    _, ledger, _ = replay_sizing(original, run["data"], config, flat_stake=config["cash_budget"],
                                threshold=protocol["threshold"], entry_cost=config["cost_per_share"],
                                rules=("Flat stake", EXPERIENCE_RULE))
    for rule, recorded_periods in periods.items():
        rule_ledger = ledger.loc[ledger.sizing_rule.eq(rule)]
        for label, recorded in recorded_periods.items():
            sample = rule_ledger if label == "Full backtest" else rule_ledger.loc[rule_ledger.fight_date.str.startswith(label)]
            verified = return_metrics(sample, config)
            for key in ("net_profit", "estimate", "se", "settled"):
                if not np.isclose(recorded[key], verified[key], atol=1e-9):
                    raise ValueError(f"Notebook and website disagree for {rule} {label} {key}")

    fitted = load_models(REFERENCE / run_id, run["manifest"])["historical"]["logistic"]["estimator"]
    terms = fitted["impute"].get_feature_names_out()
    coefficients = pd.Series(fitted["estimate"].coef_[0], index=terms)
    differences = coefficients.loc[
        coefficients.index.str.endswith("_diff") & ~coefficients.index.str.startswith("missingindicator_")
    ]
    largest = differences.abs().nlargest(4).index
    weights = [
        (FEATURE_INFO[term.removesuffix("_diff")][0], f"{differences[term]:+.2f}".replace("-", "−"))
        for term in largest
    ]
    example_id = json.loads((ROOT / "docs" / "worked_example.json").read_text())["bout"]["bout_id"]
    example = run["ledger"].loc[run["ledger"].bout_id.eq(example_id)].iloc[0]

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(WIDTH), Inches(HEIGHT)
    deck.core_properties.title = "Can public UFC statistics beat Polymarket prices?"
    deck.core_properties.author = "Matthew Cohen and Oliver Cherwin"
    deck.core_properties.subject = "Quantitative Methods and Data Analysis in Finance"
    question_slide(deck, run, run_id)
    data_slide(deck, run, weights, example, run_id)
    result_slide(deck, run, comparison, run_id)
    exploration_slide(deck, run, periods, run_id)
    assert len(deck.slides) == 4
    deck.save(folder / (STEM + ".pptx"))


if __name__ == "__main__":
    main()
