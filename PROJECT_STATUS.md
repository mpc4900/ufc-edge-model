# UFC research project status

Starting checkout `mpc4900/ufc-edge-model`, default branch `main`, commit
`44e9b646b01f572558aa075ea571ac80fb6e3ebc`. The supplied workspace had an
unborn `master` and no remote. The implementation branch is
`codex/ufc-research-website`. No other remote branches or drafts existed at
intake.

- [x] Audit the original app, model, workbooks, notebook, deployment paths
  and assignment PDF. The old app seeded its ledger during a controlled
  startup. Legacy results stay outside the research run.
- [x] Collect and audit a separate public snapshot. `public-72830f6ae54d`
  matches 1,037 distinct bouts and contains 943 paired pre-cutoff quote sets.
- [x] Freeze chronological models, comparisons, simulated decisions and
  uncertainty in `ufc-aaff0469ef0b55`. 698 common test bouts, 504 selected
  positions and 503 settled. Net ROI −4.43% (SE 6.77 points).
- [x] Verify all six views, browser downloads, live books, scenarios and
  loopback operator runs. Verified local URL `http://127.0.0.1:8501`.
- [x] Produce walkthroughs and reconcile the Soriano–Medic example. Execute
  the Colab-format notebook before creating the four-slide deck and PDF.
- [x] Provide the final submission package and verification report.

`docs/VERIFICATION.md` records the commands that passed. The cutoff, split
boundaries, model choice, $100 fixed budget and assumed $0.02/share cost
belong to the reference study. Exploratory changes use separate job/run IDs.

The original December ZIP remains necessary to reproduce its exact candidate
and legacy-price counts. External service publication requires a Python/
Streamlit hosting workspace. No assignment submission or invitation was sent.
