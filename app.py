"""UFC Edge Research Streamlit entry point."""

import json

import streamlit as st

from ufc_research import runs, sources
from ui import context_research, dashboard, factors, model_upgrade, operations, research_lab, study
from ui.shared import NAV, design, read_models, read_run, reference_manifest


def reset_factor_subpage():
    if "study" in st.query_params:
        del st.query_params["study"]


def main():
    st.set_page_config(page_title="UFC Edge Research", layout="wide", initial_sidebar_state="auto")
    design()
    selector = runs.REFERENCE / "reference.json"
    try:
        reference = json.loads(selector.read_text())["run_id"]
        choices = {reference: runs.REFERENCE / reference}
        if operations.local_operator():
            choices.update({path.name: path for path in (runs.OPERATIONS / "runs").glob("ufc-*")
                            if (path / "manifest.json").is_file()})
        requested = st.query_params.get("run", reference)
        with st.sidebar:
            st.title("UFC Edge Research")
            st.caption("Matthew Cohen & Oliver Cherwin")
            pending = st.session_state.pop("_next_page", None)
            if pending in NAV:
                st.session_state["navigation"] = pending
            if "navigation" not in st.session_state:
                incoming = st.query_params.get("page", "events")
                if incoming == "upgrade":
                    incoming = "factors"
                st.session_state["navigation"] = incoming if incoming in NAV else "events"
            elif st.session_state["navigation"] == "upgrade":
                st.session_state["navigation"] = "factors"
            page = st.radio("Pages", list(NAV), format_func=NAV.get, key="navigation", label_visibility="collapsed",
                            on_change=reset_factor_subpage)
            selected_run = (st.selectbox("Research run", list(choices), index=list(choices).index(requested)
                                         if requested in choices else 0, key="research_run")
                            if len(choices) > 1 else reference)

        folder = choices[selected_run]
        manifest_hash = reference_manifest(folder)
        with st.spinner("Loading the checksummed research run…"):
            run = read_run(str(folder), manifest_hash)
            models = read_models(str(folder), manifest_hash)
        snapshot = json.loads((sources.SNAPSHOT / "manifest.json").read_text())
        if snapshot["snapshot_id"] != run["manifest"]["snapshot_id"]:
            raise ValueError("INCOMPATIBLE_ARTIFACT: run and packaged source snapshot differ")
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Research run could not be loaded. {error}")
        st.code("python research_cli.py validate\npython research_cli.py run --out research/runs --reference")
        return
    for key, value in (("page", page), ("run", selected_run)):
        if st.query_params.get(key) != value:
            st.query_params[key] = value
    with st.sidebar:
        with st.expander("Research run & sources"):
            st.caption(run["manifest"]["mode"].replace("_", " ").title())
            st.write(run["manifest"]["run_id"])
            st.write(run["manifest"]["snapshot_id"])
            st.write(run["manifest"]["config_hash"])
    if page == "events":
        dashboard.event_page(run, models)
    elif page == "fight":
        dashboard.fight_page(run, models)
    elif page == "results":
        study.results_page(run, models)
    elif page == "factors":
        research_view = st.query_params.get("study")
        if research_view == "original":
            research_lab.factor_page(run)
        elif research_view == "tuned":
            model_upgrade.upgrade_page(run)
        elif research_view == "context":
            context_research.context_page(run)
        else:
            factors.factors_page(run)
    elif page == "run":
        operations.run_page(run, folder, models)
    elif page == "about":
        study.about_page(run)
    else:
        operations.data_page(run, folder)


if __name__ == "__main__":
    main()
