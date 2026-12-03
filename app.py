"""Interactive Streamlit dashboard for the jack-up EMS MILP."""
from __future__ import annotations

import csv
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ems_milp import (
    CO2_KG_PER_L,
    Params,
    baseline_pms,
    build_profile,
    solve_milp,
)


SCENARIOS = {
    2: "S2 Phase-aware gensets (MILP)",
    3: "S3 + Battery (MILP)",
    4: "S4 + Battery & SC (MILP)",
}
SCENARIO_IDS = {name: scenario_id for scenario_id, name in SCENARIOS.items()}


@st.cache_data
def load_reference_workbook(file_path: str) -> dict[str, pd.DataFrame]:
    sheets = pd.read_excel(file_path, sheet_name=None, header=None)
    return {
        name: sheet.dropna(how="all").dropna(axis="columns", how="all")
        for name, sheet in sheets.items()
    }


st.set_page_config(page_title="Jack-up EMS MILP", page_icon="⚡", layout="wide")
st.title("Jack-up EMS: Interactive MILP")
st.caption(
    "Explore generator commitment, battery and supercapacitor settings for the "
    "synthetic 24-hour drilling profile."
)
st.info(
    "This is a planning tool: the MILP has perfect foresight of the full day "
    "and uses a synthetic load profile. It is not a real-time controller."
)

with st.sidebar:
    st.header("Model settings")
    with st.form("model_settings"):
        dt_min = st.select_slider(
            "Time step",
            options=[1, 5, 10, 15, 30],
            value=Params.dt_min,
            format_func=lambda value: f"{value} min",
            help="Smaller steps give more detail but can take longer to solve.",
        )
        selected_names = st.multiselect(
            "MILP scenarios",
            options=list(SCENARIO_IDS),
            default=list(SCENARIO_IDS),
        )

        st.subheader("Storage")
        batt_kwh = st.slider(
            "Battery capacity (kWh)", 0, 3000, int(Params.batt_kwh), step=100
        )
        batt_kw = st.slider(
            "Battery power (kW)", 0, 3000, int(Params.batt_kw), step=100
        )
        soc_target = st.slider(
            "Initial / target battery SOC",
            min_value=0.1,
            max_value=0.9,
            value=float(Params.soc_target),
            step=0.05,
            format="%.0f%%",
        )
        sc_share = st.slider(
            "Supercapacitor power (% of battery)",
            min_value=0.0,
            max_value=1.0,
            value=float(Params.sc_share),
            step=0.05,
            format="%.0f%%",
        )
        sc_kwh = st.slider(
            "Supercapacitor capacity (kWh)",
            min_value=0.0,
            max_value=100.0,
            value=float(Params.sc_kwh),
            step=5.0,
        )

        st.subheader("Operation")
        crit = st.slider(
            "Critical load fraction (N-1)",
            min_value=0.3,
            max_value=0.9,
            value=float(Params.crit),
            step=0.05,
            format="%.0f%%",
        )
        price = st.number_input(
            "Fuel price (Rp/L)",
            min_value=0.0,
            max_value=100_000.0,
            value=float(Params.price),
            step=1_000.0,
        )
        time_limit = st.slider(
            "Solver time limit (seconds)", 15, 600, 120, step=15
        )
        run_model = st.form_submit_button(
            "Run optimization", type="primary", use_container_width=True
        )

if run_model:
    if not selected_names:
        st.error("Select at least one MILP scenario.")
        st.session_state.pop("last_run", None)
    else:
        p = Params(
            dt_min=dt_min,
            batt_kwh=float(batt_kwh),
            batt_kw=float(batt_kw),
            soc_target=float(soc_target),
            sc_share=float(sc_share),
            sc_kwh=float(sc_kwh),
            crit=float(crit),
            price=float(price),
        )
        scenario_ids = tuple(SCENARIO_IDS[name] for name in selected_names)
        try:
            with st.spinner("Solving the selected scenarios..."):
                profile = build_profile()
                results = [baseline_pms(profile, p)]
                for scenario_id in scenario_ids:
                    results.append(
                        solve_milp(
                            scenario_id,
                            profile,
                            p,
                            time_limit=float(time_limit),
                        )
                    )
            st.session_state["last_run"] = {
                "params": p,
                "results": results,
                "scenario_ids": scenario_ids,
                "time_limit": time_limit,
            }
        except RuntimeError as exc:
            st.session_state.pop("last_run", None)
            st.error(f"Optimization failed: {exc}")

last_run = st.session_state.get("last_run")
if last_run is None:
    st.write("Choose settings in the sidebar and run the optimization to begin.")
else:
    results = last_run["results"]
    p = last_run["params"]
    baseline_fuel = results[0]["fuel"]

    st.subheader("Scenario comparison")
    comparison = []
    for result in results:
        saving = (1 - result["fuel"] / baseline_fuel) * 100
        comparison.append(
            {
                "Scenario": result["name"],
                "Fuel (L/day)": round(result["fuel"]),
                "vs S1": "Baseline" if result is results[0] else f"{saving:.1f}% less",
                "Starts": result["starts"],
                "N-1 secure (%)": round(result["secure"] * 100, 1),
                "Low-load hours": round(result["low_load_h"], 1),
                "Annual fuel cost (Rp bn)": round(
                    result["fuel"] * p.price * 365 / 1e9, 2
                ),
                "CO2 (tonnes/month)": round(
                    result["fuel"] * CO2_KG_PER_L * 30 / 1000
                ),
            }
        )
    st.dataframe(comparison, hide_index=True, use_container_width=True)

    scenario_by_name = {
        result["name"]: (scenario_id, result)
        for scenario_id, result in zip(last_run["scenario_ids"], results[1:])
    }
    selected_result_name = st.selectbox(
        "Inspect schedule",
        options=list(scenario_by_name),
    )
    scenario_id, result = scenario_by_name[selected_result_name]

    fuel_saving = (1 - result["fuel"] / baseline_fuel) * 100
    metric_columns = st.columns(4)
    metric_columns[0].metric("Fuel", f"{result['fuel']:,.0f} L/day")
    metric_columns[1].metric("Fuel saved vs S1", f"{fuel_saving:.1f}%")
    metric_columns[2].metric("Genset starts", f"{result['starts']}")
    metric_columns[3].metric("N-1 secure", f"{result['secure'] * 100:.1f}%")

    if result["gap"] is not None:
        st.caption(
            f"Solver status: {result['status']} | "
            f"MILP relative gap: {result['gap']:.2%} | "
            f"Time limit: {last_run['time_limit']} s"
        )
    else:
        st.caption(
            f"Solver status: {result['status']} | "
            f"Time limit: {last_run['time_limit']} s"
        )

    hours = np.arange(len(result["n"])) * p.dt_min / 60
    dispatch = go.Figure()
    dispatch.add_trace(
        go.Scatter(
            x=hours,
            y=result["load"],
            name="Demand",
            mode="lines",
            line_shape="hv",
        )
    )
    dispatch.add_trace(
        go.Scatter(
            x=hours,
            y=result["gen"],
            name="Generator output",
            mode="lines",
            line_shape="hv",
        )
    )
    dispatch.add_trace(
        go.Scatter(
            x=hours,
            y=result["bat"],
            name="Battery net output (+ discharge)",
            mode="lines",
            line_shape="hv",
        )
    )
    dispatch.add_trace(
        go.Scatter(
            x=hours,
            y=result["sc"],
            name="Supercapacitor net output (+ discharge)",
            mode="lines",
            line_shape="hv",
        )
    )
    dispatch.update_layout(
        title=f"Power dispatch — {selected_result_name}",
        xaxis_title="Hour of day",
        yaxis_title="Power (kW)",
        hovermode="x unified",
        legend_title="",
    )
    st.plotly_chart(dispatch, use_container_width=True)

    commitment = make_subplots(specs=[[{"secondary_y": True}]])
    commitment.add_trace(
        go.Scatter(
            x=hours,
            y=result["n"],
            name="Gensets online",
            mode="lines",
            line_shape="hv",
        ),
        secondary_y=False,
    )
    if scenario_id >= 3:
        commitment.add_trace(
            go.Scatter(
                x=hours,
                y=result["soc"] * 100,
                name="Battery SOC",
                mode="lines",
            ),
            secondary_y=True,
        )
    commitment.update_layout(
        title="Genset commitment and battery state of charge",
        xaxis_title="Hour of day",
        hovermode="x unified",
        legend_title="",
    )
    commitment.update_yaxes(title_text="Gensets online", secondary_y=False)
    if scenario_id >= 3:
        commitment.update_yaxes(
            title_text="Battery SOC (%)", range=[0, 100], secondary_y=True
        )
    st.plotly_chart(commitment, use_container_width=True)

    csv_buffer = StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(
        [
            "minute",
            "load_kw",
            "units_online",
            "gen_kw",
            "battery_kw(+out)",
            "supercap_kw",
            "soc",
        ]
    )
    for step in range(len(result["n"])):
        writer.writerow(
            [
                step * p.dt_min,
                f"{result['load'][step]:.0f}",
                result["n"][step],
                f"{result['gen'][step]:.0f}",
                f"{result['bat'][step]:.0f}",
                f"{result['sc'][step]:.0f}",
                f"{result['soc'][step]:.3f}",
            ]
        )
    st.download_button(
        "Download schedule CSV",
        data=csv_buffer.getvalue(),
        file_name=f"schedule_s{scenario_id}.csv",
        mime="text/csv",
    )

with st.expander("Workbook reference data", expanded=False):
    st.caption(
        "Reference figures from Data_Genset_per_Mode_Petroleague.xlsx. "
        "These tables do not change the live MILP calculations."
    )
    workbook_path = Path(__file__).with_name(
        "Data_Genset_per_Mode_Petroleague.xlsx"
    )
    if not workbook_path.is_file():
        st.error(f"Reference workbook not found: {workbook_path.name}")
    else:
        reference_sheets = load_reference_workbook(str(workbook_path))
        reference_tabs = st.tabs(list(reference_sheets))
        for sheet_name, tab in zip(reference_sheets, reference_tabs):
            with tab:
                st.dataframe(
                    reference_sheets[sheet_name],
                    hide_index=True,
                    use_container_width=True,
                )
        st.download_button(
            "Download original Excel workbook",
            data=workbook_path.read_bytes(),
            file_name=workbook_path.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )