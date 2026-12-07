"""Verify the running Streamlit app through Chromium and write local screenshots."""

import csv
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = os.environ.get("UFC_BROWSER_BASE", "http://127.0.0.1:8501")
OPERATOR = os.environ.get("UFC_BROWSER_OPERATOR", "http://127.0.0.1:8502")
OUTPUT = ROOT / "work" / "browser"
OUTPUT.mkdir(parents=True, exist_ok=True)
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def main():
    with sync_playwright() as playwright:
        settings = {"executable_path": str(CHROME)} if CHROME.is_file() else {}
        browser = playwright.chromium.launch(headless=True, **settings)
        desktop = browser.new_context(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
        page = desktop.new_page()
        page.set_default_timeout(30000)

        def heading(title):
            expect(page.get_by_role("heading", name=title, exact=True)).to_be_visible()
            assert page.locator("[data-testid=stException]").count() == 0

        def navigate(title):
            page.get_by_text(title, exact=True).first.click()
            heading(title)

        def download(label):
            with page.expect_download() as capture:
                page.get_by_role("button", name=label, exact=True).click()
            result = capture.value
            assert not result.failure(), result.failure()
            data = Path(result.path()).read_bytes()
            (OUTPUT / result.suggested_filename).write_bytes(data)
            return data

        page.goto(BASE)
        heading("Fight cards")
        expect(page.get_by_role("link", name="View main event breakdown")).to_be_visible()
        first = list(csv.DictReader(io.StringIO(download("Download selected event").decode())))
        assert len(first) and any(row["edge_pp"] for row in first)
        page.locator("[data-testid=stMain]").evaluate("(main) => main.scrollTo(0, 0)")
        page.screenshot(path=str(OUTPUT / "desktop-event.png"))
        page.get_by_text("View options", exact=True).click()
        page.get_by_text("Missing data", exact=True).click()
        missing_count = sum(not row["edge_pp"] for row in first)
        expect(page.get_by_text(f"{missing_count} of {len(first)} fights shown.", exact=True)).to_be_visible()
        filtered = list(csv.DictReader(io.StringIO(download("Download selected event").decode())))
        assert filtered and all(not row["edge_pp"] for row in filtered)
        page.get_by_text("Complete comparisons", exact=True).click()
        expect(page.get_by_text(f"{len(first) - missing_count} of {len(first)} fights shown.", exact=True)).to_be_visible()
        page.get_by_role("link", name="View main event breakdown").click()
        heading("Fight breakdown")
        page.get_by_role("tab", name="Earlier bouts").click()
        expect(page.get_by_text("latest contributing ID", exact=False).first).to_be_visible()
        page.get_by_role("tab", name="Market evidence").click()
        expect(page.get_by_role("link", name="Open Polymarket contract")).to_be_visible()
        page.get_by_role("button", name="Prepare fight evidence").click()
        packed = download("Download fight evidence")
        with ZipFile(io.BytesIO(packed)) as archive:
            fight = json.loads(archive.read("fight.json"))
            assert fight["prediction_id"] and len(json.loads(archive.read("quote_requests.json"))) == 2
            assert abs(100 * (fight["model_pick"] - fight["market_pick"]) - fight["edge_pp"]) < 1e-9
        page.get_by_role("tab", name="Result & sandbox").click()
        cost = page.get_by_role("spinbutton", name="Cost per share")
        cost.fill("0.12")
        cost.press("Enter")
        expect(page.get_by_text("expected net per share", exact=False)).to_be_visible()
        page.get_by_role("button", name="Reset scenario").click()
        expect(cost).to_have_value("0.02")
        deep_link = page.url
        page.reload()
        heading("Fight breakdown")
        expect(page.get_by_role("heading", name=fight["fight"], exact=True)).to_be_visible()
        print("event, filters, fight evidence/archive, sandbox reset and deep-link reload", flush=True)

        navigate("Backtest")
        page.get_by_role("tab", name="Accuracy & calibration").click()
        expect(page.get_by_role("heading", name="How often did each forecast get the winner right?")).to_be_visible()
        scores = list(csv.DictReader(io.StringIO(download("Download forecast scores").decode())))
        assert len(scores) == 4 and len({row["n"] for row in scores}) == 1
        page.screenshot(path=str(OUTPUT / "desktop-results.png"))
        page.get_by_role("tab", name="Decision ledger").click()
        search = page.get_by_role("textbox", name="Search fighter or card")
        search.fill("not-a-real-fighter-xy")
        search.press("Enter")
        expect(page.get_by_text("0 displayed rows", exact=False)).to_be_visible()
        search.fill("")
        search.press("Enter")
        expect(page.get_by_text("739 displayed rows", exact=False)).to_be_visible()
        page.get_by_text("Try a different strategy", exact=True).click()
        fee = page.get_by_role("spinbutton", name="Scenario friction per share")
        fee.fill("0.04")
        page.get_by_role("button", name="Apply exploratory scenario").click()
        expect(page.get_by_text("0.04/share friction", exact=False)).to_be_visible()
        page.get_by_role("button", name="Reset to reference settings").click()
        expect(page.get_by_text("Showing locked reference decisions.", exact=True)).to_be_visible()
        expect(page.get_by_text("Exploratory scenario ·", exact=False)).to_have_count(0)
        ledger = list(csv.DictReader(io.StringIO(download("Download displayed decision records").decode())))
        assert len(ledger) == 739 and "observed_a" in ledger[0]
        print("common forecast score export, empty and restored filters, scenario, locked decision ledger", flush=True)

        navigate("Run analysis")
        expect(page.get_by_role("button", name="Start operation")).to_be_disabled()
        page.get_by_role("button", name="Validate source snapshot").click()
        expect(page.get_by_text("Source snapshot validated", exact=True)).to_be_visible()
        navigate("How it works")
        expect(page.get_by_role("heading", name="Follow one fight")).to_be_visible()
        navigate("Data & downloads")
        page.get_by_role("tab", name="Reproduction downloads").click()
        picker = page.get_by_role("combobox", name="Download artifact")
        picker.click()
        page.get_by_text("Run manifest and checksums", exact=True).click()
        manifest = json.loads(download("Download run manifest and checksums"))
        assert manifest["run_id"] == fight["prediction_id"].split("/")[0]
        print("read-only validation, methods, data audit, and manifest download", flush=True)

        navigate("Fight cards")
        page.get_by_text("Current / Upcoming", exact=True).click()
        page.get_by_role("button", name="Refresh market prices").click()
        expect(page.get_by_text("Last successful retrieval", exact=False)).to_be_visible(timeout=60000)
        live = list(csv.DictReader(io.StringIO(download("Download selected event").decode())))
        assert any(row["edge_pp"] for row in live)
        assert any(row["feature_status"] != "eligible" for row in live)
        assert all(row["mode"] == "CURRENT_FORECAST" for row in live)
        page.screenshot(path=str(OUTPUT / "desktop-current.png"))
        print("official upcoming card, real Gamma/CLOB refresh, API times and withheld forecasts", flush=True)

        mobile = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True,
                                     has_touch=True, device_scale_factor=1)
        narrow = mobile.new_page()
        narrow.goto(deep_link)
        expect(narrow.get_by_role("heading", name="Fight breakdown", exact=True)).to_be_visible()
        expect(narrow.get_by_role("heading", name=fight["fight"], exact=True)).to_be_visible()
        expect(narrow.get_by_test_id("stSidebar").get_by_role("heading", name="UFC Edge Research")).not_to_be_in_viewport()
        assert narrow.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        narrow.screenshot(path=str(OUTPUT / "narrow-fight.png"), full_page=True)
        print("390px fight deep link and layout", flush=True)

        page.goto(OPERATOR + "/?page=run")
        heading("Run analysis")
        expect(page.get_by_role("button", name="Start operation")).to_be_enabled()
        page.get_by_role("button", name="Start operation").click()
        expect(page.get_by_text("Operation completed", exact=True)).to_be_visible(timeout=60000)
        output = list(csv.DictReader(io.StringIO(download("Download operation output").decode())))
        assert len(output) > 1000 and any(row["status"] == "verified" for row in output)
        print("loopback operator market matching and output download", flush=True)
        page.get_by_role("combobox", name="Operation").click()
        page.get_by_text("Run research pipeline", exact=True).click()
        page.get_by_role("button", name="Start operation").click()
        expect(page.get_by_text("Completed run", exact=False).first).to_be_visible(timeout=75000)
        expect(page.get_by_role("heading", name="Persisted pipeline jobs")).to_be_visible()
        print("loopback full pipeline and persisted job report", flush=True)
        browser.close()


if __name__ == "__main__":
    main()
