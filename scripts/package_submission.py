"""Package the checked notebook, deck, source, figures and full frozen inputs."""

import json
from zipfile import ZipFile

import nbformat
from pypdf import PdfReader
from pptx import Presentation

from ufc_research import exports, runs, sources

STEM = "Cohen Matthew Cherwin Oliver Project"


def main():
    root = sources.ROOT / "research" / "deliverables"
    notebook = root / (STEM + ".ipynb")
    powerpoint = root / (STEM + ".pptx")
    pdf = root / (STEM + ".pdf")
    figures = root / "Reference Figures.zip"
    result = root / (STEM + ".zip")
    run_id = json.loads((runs.REFERENCE / "reference.json").read_text())["run_id"]
    folder = runs.REFERENCE / run_id
    runs.verify_artifacts(folder)
    sources.validate_snapshot(sources.SNAPSHOT)

    cells = nbformat.read(notebook, as_version=4).cells
    if [cell.source.splitlines()[0] for cell in cells[:3]] != ["## Data", "## Method", "## Reflection"]:
        raise ValueError("Notebook appendix must open with Data, Method and Reflection")
    for cell in cells:
        if cell.cell_type == "code" and (cell.execution_count is None or
                any(item.output_type == "error" for item in cell.outputs)):
            raise ValueError("All notebook calculations must pass before packaging")
    pages = PdfReader(pdf).pages
    if len(Presentation(powerpoint).slides) != 4 or len(pages) != 4:
        raise ValueError("The editable and PDF slides must each contain exactly four slides")
    if not all(run_id in page.extract_text() for page in pages[1:]):
        raise ValueError("The slides must cite the bundled reference run")
    result.write_bytes(exports.reproduction_bundle(sources.SNAPSHOT, folder, [notebook, powerpoint, pdf, figures]))
    with ZipFile(result) as package:
        if package.testzip() is not None:
            raise ValueError("Submission ZIP failed the integrity check")
        required = {
            "docs/worked_example.json", "research/public_snapshot/manifest.json",
            "research/data_used/README.md", "research/DATA_SOURCES_AND_METHOD.md",
            "research/earlier_backtest/model_card.json", "research/earlier_backtest/seed_prediction_log.csv",
            f"research/runs/{run_id}/manifest.json", "research/runs/reference.json",
            f"research/deliverables/{STEM}.ipynb", f"research/deliverables/{STEM}.pptx",
            f"research/deliverables/{STEM}.pdf", "research/deliverables/Reference Figures.zip",
            "ui/assets/factors.jpg", "ui/assets/backtest.jpg", "research/prefight/pre_ufc_bouts.csv.gz",
        }
        if not required.issubset(package.namelist()):
            raise ValueError("Submission package lacks a required artifact")
        print(f"{len(package.namelist())} files; {result.stat().st_size:,} bytes; {run_id}")
    print(result.name)


if __name__ == "__main__":
    main()
