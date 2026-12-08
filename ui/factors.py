"""Presentation of the published forecast inputs and the experience stake rule."""

import streamlit as st

from ufc_research.features import FEATURE_INFO
from ufc_research.models import MODEL_LABELS
from ufc_research.sizing import EXPERIENCE_FIGHTS_CAP
from ui.shared import page_heading, page_url, source_link

LABELS = {f"{key}_diff": label for key, (label, _) in FEATURE_INFO.items()} | {
    "rounds_context": "Scheduled rounds",
    "weight_limit_context": "Division weight limit",
    "missing_inputs": "Missing data",
    "stake_experience": "Experience-weighted stakes",
}

FACTORS = {
    "elo_diff": (
        "Fighter history",
        "Elo starts at 1,500 and updates after each earlier rated bout. Surprising results move it more.",
        "A win against a strong opponent can tell us more than a win against a weaker one.",
    ),
    "experience_diff": (
        "Fighter history",
        "The number of earlier UFC bouts in the archive for each fighter.",
        "The model can test whether having more UFC experience helps explain a matchup.",
    ),
    "record_diff": (
        "Fighter history",
        "Earlier UFC wins divided by rated bouts, with draws counting as half a win. One starting win and loss smooth small records.",
        "A 1–0 record and a 10–0 record carry different amounts of evidence.",
    ),
    "recent_diff": (
        "Fighter history",
        "Average result across up to five previous UFC bouts with a win, loss or draw.",
        "Recent results can reflect changes that a career average takes longer to show.",
    ),
    "inactivity_diff": (
        "Fighter history",
        "Days from a fighter’s last recorded UFC bout to the forecast cutoff.",
        "Layoffs give the model a way to account for time away, even when the reason for the break is unknown.",
    ),
    "sig_landed_rate_diff": (
        "Striking",
        "Significant strikes a fighter landed per minute in earlier UFC bouts.",
        "This tracks offensive volume independently of how long those fights lasted.",
    ),
    "sig_absorbed_rate_diff": (
        "Striking",
        "Significant strikes opponents landed on the fighter per minute in earlier UFC bouts.",
        "It adds a measure of how much offense the fighter allowed, alongside how much they produced.",
    ),
    "sig_accuracy_diff": (
        "Striking",
        "The share of significant strikes the fighter attempted that landed in earlier bouts.",
        "Two fighters can land the same number of strikes at very different rates of accuracy.",
    ),
    "sig_defense_diff": (
        "Striking",
        "The share of opponents’ significant strike attempts that failed to land in earlier bouts.",
        "It distinguishes how often opponents miss from how many strikes they attempt.",
    ),
    "td_rate_diff": (
        "Grappling",
        "Takedowns landed in earlier bouts, expressed per 15 minutes of recorded fight time.",
        "It helps the model account for how often a fighter changes where the fight takes place.",
    ),
    "td_accuracy_diff": (
        "Grappling",
        "The share of a fighter’s previous takedown attempts that succeeded.",
        "It captures how efficiently a fighter converts attempts, alongside their takedown volume.",
    ),
    "td_defense_diff": (
        "Grappling",
        "The share of opponents’ earlier takedown attempts that the fighter stopped.",
        "It gives the model a way to compare the fighters’ records of staying on their feet.",
    ),
    "sub_rate_diff": (
        "Grappling",
        "Recorded submission attempts in earlier bouts, expressed per 15 minutes of fight time.",
        "It records how often a fighter created submission attempts alongside other grappling stats.",
    ),
    "control_rate_diff": (
        "Grappling",
        "Minutes of recorded control in earlier UFC bouts per 15 minutes of recorded fight time.",
        "A takedown and sustained control capture different parts of a grappling performance.",
    ),
    "age_diff": (
        "Physical profile",
        "Age in years at the historical forecast cutoff, calculated from date of birth.",
        "Age can capture career-stage differences that experience and recent results miss.",
    ),
    "reach_diff": (
        "Physical profile",
        "The difference in the fighters’ listed reach, measured in inches.",
        "Reach gives the model a way to test whether an arm-length advantage adds information beyond striking stats.",
    ),
    "height_diff": (
        "Physical profile",
        "The difference in the fighters’ listed height, measured in inches.",
        "Height adds another measure of physical matchup. Fighters of the same height can have different reach.",
    ),
    "rounds_context": (
        "Fight context",
        "The number of rounds scheduled in the bout record. Both fighters share this input.",
        "A five-round bout gives the model a different setting from a three-round bout.",
    ),
    "weight_limit_context": (
        "Fight context",
        "The standard weight limit in pounds for the recorded division. Both fighters share this input.",
        "It gives the model context for comparisons across divisions with different typical fighter sizes.",
    ),
    "missing_inputs": (
        "Data handling",
        "The model flags missing inputs. It fills missing fighter differences with zero and missing fight context with training medians.",
        "This keeps a missing measurement distinguishable from a recorded tie or typical value.",
    ),
    "stake_experience": (
        "Paper bet sizing",
        "Set the stake using the smaller of the two fighters’ prior UFC bout counts with recorded stats. "
        f"The multiplier grows from 0.5× to 1.5× and stops increasing at {EXPERIENCE_FIGHTS_CAP} bouts.",
        "When both fighters have more documented history, the replay increases the stake on a pick that already qualifies.",
    ),
}


def select_factor(key, feature):
    st.session_state[key] = feature


def factors_page(run):
    model = run["metrics"]["protocol"]["primary_model"]
    inputs = run["model_cards"]["historical"][model]["features"]
    run_id = run["manifest"]["run_id"]
    factors = [field for field in FACTORS if field in inputs] + ["missing_inputs", "stake_experience"]
    page_heading("Factors", f"What the original {MODEL_LABELS[model].lower()} model measures and why we use each input.")

    key = f"factor_slide_{run_id}"
    requested = st.query_params.get("factor")
    if key not in st.session_state or st.session_state[key] not in factors:
        st.session_state[key] = requested if requested in factors else factors[0]
    selected = st.selectbox("Jump to a factor", factors, format_func=LABELS.__getitem__, key=key)
    if requested != selected:
        st.query_params["factor"] = selected
    group, measures, reason = FACTORS[selected]
    with st.container(key="factor-slide", border=True):
        st.caption(group)
        st.header(LABELS[selected])
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**What it measures**")
            st.write(measures)
        with right:
            st.markdown("**Why we chose it**")
            st.write(reason)

    position = factors.index(selected)
    previous, count, following = st.columns([2, 1, 2], vertical_alignment="center")
    previous.button("← Previous factor", on_click=select_factor, args=(key, factors[max(0, position - 1)]),
                    disabled=position == 0, width="stretch")
    count.caption(f"{position + 1} of {len(factors)}")
    following.button("Next factor →", on_click=select_factor, args=(key, factors[min(position + 1, len(factors) - 1)]),
                     disabled=position == len(factors) - 1, width="stretch")

    with st.expander("How the model uses the factors"):
        st.write("The forecast compares Fighter A minus Fighter B for each fighter-level input. "
                 "The model checks both fighter orders and calibrates the final win chance using earlier fights. "
                 "Experience weighting applies when the backtest sets the stake.")
        st.markdown(f"[How the model was built]({source_link(run, 'ufc_research/models.py')}) · "
                    f"[Original report and regression]({page_url('factors', run=run_id, study='original')})")
    st.markdown(f"[Backtest results]({page_url('results', run=run_id)}) · "
                f"[Further factor research and source audit]({page_url('factors', run=run_id, study='context')})")
