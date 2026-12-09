# Course handoff and sharing

[Final submission downloads](https://github.com/mpc4900/ufc-edge-model/releases/tag/submission) has the website, GitHub,
and a direct link to each file. The shorter download names are for convenience.
The [course-named ZIP](https://raw.githubusercontent.com/mpc4900/ufc-edge-model/HEAD/research/deliverables/Cohen%20Matthew%20Cherwin%20Oliver%20Project.zip) uses the required submission filename.

The submission ZIP contains the editable presentation, matching PDF, executed
notebook, research code, frozen data and output tables. The notebook opens
with Data, Method and Reflection. Review the reflection and add your own
first-person experiences before submitting if needed.

The slides use screenshots of the Factors and Backtest pages. The notebook
replays experience-weighted stakes using the original model and shows the
2026 period alongside the full result. The [GitHub homepage](https://github.com/mpc4900/ufc-edge-model)
links to the public app, original data, presentation, and reproduction instructions.

## Colab and Drive

1. Create a folder named **Cohen Matthew Cherwin Oliver Project** in Drive.
   Upload the ZIP and the course-named PDF, PowerPoint, and notebook found
   under `research/deliverables` inside it.
2. Extract a copy of the ZIP so the professor can browse the research data
   and source code online. In Colab, open the notebook and follow the
   supplied ZIP setup in its first code cell.
3. Confirm the professor's Gmail through your course materials or direct
   correspondence. In Drive, open Share for the folder, enter that address,
   and select Editor. Verify the selected recipient and permission.
4. Use the separate final-project submission box in Canvas. The syllabus
   requires the final after the exam; check Canvas for the exact date and
   time. The November 15 milestone was the Code and Data check-in.

## Draft Code and Data check-in

We ask whether a model using public pre-fight UFC statistics can earn a
hypothetical edge against Polymarket after costs. Our public rebuild pairs
dated UFCStats bout results and earlier fight statistics with both outcomes'
Polymarket Data API v2 price history. It verifies 1,037 individual matched
bouts, of which 943 have both eligible price observations. Every number in
the combined market/price file links back to the listed contract and source
request. We use the prior UTC midnight cutoff to account for incomplete
historical schedule evidence. The original December 2 snapshot can be audited
when its exact archive is available.

## Draft Results check-in

Fans might be willing to pay a premium to back a fighter they like. The
trader taking the other side only has an advantage if that demand moves
prices enough to cover costs, and informed traders may remove the gap.
Using the same 698 out-of-sample bouts, the normalized Polymarket price proxy
had a Brier score of 0.2074 compared with 0.2218 for our validation-selected
logistic regression. The fixed-budget simulation's settled net ROI was
−4.43% after assuming two cents per share in entry friction
(SE 6.77 percentage points). The results give us insufficient evidence of
positive net returns under these assumptions. The recorded prices are
indicative and we could not verify historical fills or identify whether
specific traders were fans.
