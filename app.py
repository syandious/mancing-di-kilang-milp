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
    evaluate_unexpected_load_event,
    solve_milp,
)


SCENARIOS = {
    2: "S2 Phase-aware gensets (MILP)",
    3: "S3 + Battery (MILP)",
    4: "S4 + Battery & SC (MILP)",
}
SCENARIO_IDS = {name: scenario_id for scenario_id, name in SCENARIOS.items()}
PHASES = (
    "Drilling-1",
    "Circulating",
    "POOH",
    "BHA handling",
    "RIH",
    "Drilling-2",
)


@st.cache_data
def load_reference_workbook(file_path: str) -> dict[str, pd.DataFrame]:
    sheets = pd.read_excel(file_path, sheet_name=None, header=None)
    return {
        name: sheet.dropna(how="all").dropna(axis="columns", how="all")
        for name, sheet in sheets.items()
    }


def phase_rows(sheet: pd.DataFrame, phase: str) -> pd.DataFrame:
    headers = sheet.index[
        sheet.iloc[:, 0].eq("Skenario") & sheet.iloc[:, 1].eq("Fase")
    ]
    if len(headers) == 0:
        raise ValueError("Workbook sheet does not contain a phase data table.")

    header_position = int(sheet.index.get_loc(headers[0]))
    columns = sheet.iloc[header_position].tolist()
    columns = [
        column if pd.notna(column) else f"Column {index + 1}"
        for index, column in enumerate(columns)
    ]
    rows = sheet.iloc[header_position + 1 :].copy()
    rows.columns = columns
    return rows.loc[rows["Fase"].eq(phase)].reset_index(drop=True)


def phase_bar_chart(
    data: pd.DataFrame,
    category: str,
    value: str,
    title: str,
    yaxis_title: str,
) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=data[category],
            y=data[value],
            text=data[value],
            textposition="auto",
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="",
        yaxis_title=yaxis_title,
        showlegend=False,
    )
    return figure


def phase_metrics_chart(
    row: pd.Series,
    phase: str,
    scenario: str,
) -> go.Figure:
    metrics = (
        ("Genset menyala rata-rata", "Average gensets online", "Gensets"),
        ("BBM (L)", "Fuel by phase", "Fuel (L)"),
        ("Beban rata-rata (kW)", "Average phase load", "Load (kW)"),
        ("Loading rata-rata (%)", "Average phase loading", "Loading (%)"),
    )
    figure = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=tuple(title for _, title, _ in metrics),
    )
    for index, (column, _, unit) in enumerate(metrics):
        subplot_row, subplot_column = divmod(index, 2)
        value = float(row[column])
        figure.add_trace(
            go.Bar(
                x=[phase],
                y=[value],
                text=[f"{value:,.2f}"],
                textposition="auto",
                showlegend=False,
            ),
            row=subplot_row + 1,
            col=subplot_column + 1,
        )
        figure.update_yaxes(
            title_text=unit,
            row=subplot_row + 1,
            col=subplot_column + 1,
        )
    figure.update_layout(
        title=f"{scenario} — {phase}",
        showlegend=False,
        height=520,
    )
    return figure


st.set_page_config(page_title="Jack-up EMS MILP", page_icon="⚡", layout="wide")
st.title("Jack-up EMS: Interactive MILP")
st.caption(
    "Explore generator commitment, battery and supercapacitor settings for the "
    "synthetic 24-hour drilling profile."
)
st.info(
    "This is a planning tool: the MILP has perfect foresight of the full day "
    "and uses a synthetic load profile, not the paper's physical load curve. "
    "It is not a real-time controller."
)

with st.sidebar:
    st.header("Model settings")
    selected_phase = st.pills(
        "Phase for analysis",
        options=PHASES,
        selection_mode="single",
        default=PHASES[0],
        required=True,
        key="analysis_phase",
        help="Filters the workbook reference charts only; the MILP still optimizes the full day.",
        wrap=True,
    )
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
            min_value=float(Params.soc_min),
            max_value=float(Params.soc_max),
            value=float(Params.soc_target),
            step=0.05,
            format="%.0f%%",
        )
        sc_kw = st.slider(
            "Supercapacitor power (kW)",
            min_value=0,
            max_value=2000,
            value=int(Params.sc_kw),
            step=50,
        )
        sc_kwh = st.slider(
            "Supercapacitor capacity (kWh)",
            min_value=0.0,
            max_value=100.0,
            value=float(Params.sc_kwh),
            step=0.5,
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
        st.subheader("Unexpected load event")
        event_enabled = st.checkbox(
            "Run an exploratory load-spike test",
            value=False,
            help=(
                "This applies a load spike after optimization; it does not "
                "re-optimize the schedule."
            ),
        )
        event_start_min = st.number_input(
            "Event start (minute of day)",
            min_value=0,
            max_value=1439,
            value=0,
            step=1,
        )
        event_duration_min = st.number_input(
            "Event duration (minutes)",
            min_value=1,
            max_value=1440,
            value=1,
            step=1,
        )
        event_load_kw = st.number_input(
            "Additional event load (kW)",
            min_value=0.0,
            max_value=10_000.0,
            value=0.0,
            step=100.0,
        )
        st.caption(
            "Event values are user inputs, not paper data. The test assumes "
            "online gensets can immediately use nameplate headroom and checks "
            "storage within its limits; it omits ramp/start dynamics."
        )
        run_model = st.form_submit_button(
            "Run optimization", type="primary", use_container_width=True
        )

workbook_path = Path(__file__).with_name("Data_Genset_per_Mode_Petroleague.xlsx")
if workbook_path.is_file():
    reference_sheets = load_reference_workbook(str(workbook_path))
    model_phase = phase_rows(reference_sheets["Per Fase (Model)"], selected_phase)
    dashboard_phase = phase_rows(
        reference_sheets["S2 per Fase (Dashboard)"], selected_phase
    )
else:
    model_phase = pd.DataFrame()
    dashboard_phase = pd.DataFrame()

if run_model:
    if event_enabled and event_load_kw <= 0:
        st.error("Enter an additional event load greater than 0 kW.")
        st.session_state.pop("last_run", None)
    elif event_enabled and event_start_min + event_duration_min > 24 * 60:
        st.error("The event must end within the 24-hour modeled day.")
        st.session_state.pop("last_run", None)
    elif not selected_names:
        st.error("Select at least one MILP scenario.")
        st.session_state.pop("last_run", None)
    else:
        p = Params(
            dt_min=dt_min,
            batt_kwh=float(batt_kwh),
            batt_kw=float(batt_kw),
            soc_target=float(soc_target),
            sc_kw=float(sc_kw),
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
                event_responses = {}
                if event_enabled:
                    event_responses = {
                        scenario_id: evaluate_unexpected_load_event(
                            result,
                            p,
                            scenario_id,
                            int(event_start_min),
                            int(event_duration_min),
                            float(event_load_kw),
                        )
                        for scenario_id, result in zip(
                            scenario_ids, results[1:]
                        )
                    }
            st.session_state["last_run"] = {
                "params": p,
                "results": results,
                "scenario_ids": scenario_ids,
                "time_limit": time_limit,
                "event_enabled": event_enabled,
                "event_responses": event_responses,
            }
        except RuntimeError as exc:
            st.session_state.pop("last_run", None)
            st.error(f"Optimization failed: {exc}")

last_run = st.session_state.get("last_run")
selected_scenario_id = None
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
    selected_scenario_id = scenario_id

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
            title_text="Battery SOC (%)",
            range=[Params.soc_min * 100, Params.soc_max * 100],
            secondary_y=True,
        )
    st.plotly_chart(commitment, use_container_width=True)

    if last_run.get("event_enabled", False):
        st.subheader("Unexpected load event stress test")
        st.caption(
            "This post-optimization estimate does not change the day-ahead "
            "schedule. It covers only the event window and does not model "
            "post-event recovery or reproduce the paper's wiper-trip test."
        )
        event_rows = []
        for event_scenario_id in last_run["scenario_ids"]:
            event_response = last_run["event_responses"][event_scenario_id]
            event_rows.append(
                {
                    "Scenario": SCENARIOS[event_scenario_id],
                    "Added load (kW)": event_response["event_kw"],
                    "Unserved minutes": round(
                        event_response["unserved_minutes"], 1
                    ),
                    "Unserved energy (kWh)": round(
                        event_response["unserved_kwh"], 2
                    ),
                    "Peak unserved (kW)": round(
                        event_response["peak_unserved_kw"], 1
                    ),
                    "Generator support (kWh)": round(
                        event_response["generator_support_kwh"], 2
                    ),
                    "Battery support (kWh)": round(
                        event_response["battery_support_kwh"], 2
                    ),
                    "Supercapacitor support (kWh)": round(
                        event_response["sc_support_kwh"], 2
                    ),
                }
            )
        st.dataframe(
            pd.DataFrame(event_rows),
            hide_index=True,
            use_container_width=True,
        )

        selected_event = last_run["event_responses"][scenario_id]
        event_hours = selected_event["time_min"] / 60
        event_figure = go.Figure()
        event_figure.add_trace(
            go.Scatter(
                x=event_hours,
                y=np.full(len(event_hours), selected_event["event_kw"]),
                name="Additional event load",
                mode="lines+markers",
                line_shape="hv",
            )
        )
        for key, label in (
            ("generator_support_kw", "Generator headroom"),
            ("sc_support_kw", "Supercapacitor response"),
            ("battery_support_kw", "Battery response"),
            ("unserved_kw", "Unserved load"),
        ):
            event_figure.add_trace(
                go.Scatter(
                    x=event_hours,
                    y=selected_event[key],
                    name=label,
                    mode="lines+markers",
                    line_shape="hv",
                )
            )
        event_figure.update_layout(
            title=f"Event response — {selected_result_name}",
            xaxis_title="Hour of day",
            yaxis_title="Power (kW)",
            hovermode="x unified",
            legend_title="",
        )
        st.plotly_chart(event_figure, use_container_width=True)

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

st.subheader(f"Phase analysis — {selected_phase}")
st.caption(
    "These charts filter the workbook reference data. They do not change the "
    "full-day MILP results above."
)
if not workbook_path.is_file():
    st.error(f"Reference workbook not found: {workbook_path.name}")
else:
    if model_phase.empty or dashboard_phase.empty:
        st.warning(f"No workbook rows were found for phase {selected_phase}.")
    else:
        st.markdown("#### Model per-phase comparison")
        model_charts = st.columns(4)
        with model_charts[0]:
            st.plotly_chart(
                phase_bar_chart(
                    model_phase,
                    "Skenario",
                    "Genset menyala rata-rata",
                    "Average gensets online",
                    "Gensets",
                ),
                use_container_width=True,
            )
        with model_charts[1]:
            st.plotly_chart(
                phase_bar_chart(
                    model_phase,
                    "Skenario",
                    "BBM (L)",
                    "Fuel by phase",
                    "Fuel (L)",
                ),
                use_container_width=True,
            )
        with model_charts[2]:
            st.plotly_chart(
                phase_bar_chart(
                    model_phase,
                    "Skenario",
                    "Beban rata-rata (kW)",
                    "Average phase load",
                    "Load (kW)",
                ),
                use_container_width=True,
            )
        with model_charts[3]:
            st.plotly_chart(
                phase_bar_chart(
                    model_phase,
                    "Skenario",
                    "Loading rata-rata (%)",
                    "Average generator loading",
                    "Loading (%)",
                ),
                use_container_width=True,
            )

        model_s2 = model_phase.loc[model_phase["Skenario"].eq("S2")].iloc[0]
        dashboard_s2 = dashboard_phase.iloc[0]
        s2_sources = pd.DataFrame(
            {
                "Source": ["Per Fase (Model)", "S2 per Fase (Dashboard)"],
                "Average gensets": [
                    model_s2["Genset menyala rata-rata"],
                    dashboard_s2["Genset menyala rata-rata"],
                ],
                "Fuel (L)": [model_s2["BBM (L)"], dashboard_s2["BBM (L)"]],
                "Average load (kW)": [
                    model_s2["Beban rata-rata (kW)"],
                    dashboard_s2["Beban rata-rata (kW)"],
                ],
            }
        )
        st.markdown("#### S2 source comparison")
        st.caption(
            "The workbook notes that these S2 figures come from different sources "
            "and may not match."
        )
        if selected_scenario_id is not None:
            selected_phase_row = model_phase.loc[
                model_phase["Skenario"].eq(f"S{selected_scenario_id}")
            ]
            if selected_phase_row.empty:
                st.warning(
                    f"No model metrics were found for S{selected_scenario_id} "
                    f"during {selected_phase}."
                )
            else:
                phase_row = selected_phase_row.iloc[0]
                phase_metrics = st.columns(4)
                phase_metrics[0].metric(
                    "Average gensets online",
                    f"{float(phase_row['Genset menyala rata-rata']):,.2f}",
                )
                phase_metrics[1].metric(
                    "Fuel by phase",
                    f"{float(phase_row['BBM (L)']):,.2f} L",
                )
                phase_metrics[2].metric(
                    "Average phase load",
                    f"{float(phase_row['Beban rata-rata (kW)']):,.2f} kW",
                )
                phase_metrics[3].metric(
                    "Average phase loading",
                    f"{float(phase_row['Loading rata-rata (%)']):,.2f}%",
                )

        source_charts = st.columns(3)
        for column, metric, title, yaxis_title in zip(
            source_charts,
            ("Average gensets", "Fuel (L)", "Average load (kW)"),
            ("Average gensets online", "Fuel by phase", "Average load"),
            ("Gensets", "Fuel (L)", "Load (kW)"),
        ):
            with column:
                st.plotly_chart(
                    phase_bar_chart(
                        s2_sources,
                        "Source",
                        metric,
                        title,
                        yaxis_title,
                    ),
                    use_container_width=True,
                )

        for scenario_name in ("S3", "S4"):
            scenario_rows = model_phase.loc[
                model_phase["Skenario"].eq(scenario_name)
            ]
            if scenario_rows.empty:
                st.warning(
                    f"No {scenario_name} model data was found for {selected_phase}."
                )
                continue

            scenario_row = scenario_rows.iloc[0]
            st.markdown(f"#### {scenario_name} phase model")
            st.caption(
                "Model-only reference data; no dashboard export for this scenario "
                "is included in the workbook."
            )
            scenario_metrics = st.columns(4)
            scenario_metrics[0].metric(
                "Average gensets online",
                f"{float(scenario_row['Genset menyala rata-rata']):,.2f}",
            )
            scenario_metrics[1].metric(
                "Fuel by phase",
                f"{float(scenario_row['BBM (L)']):,.2f} L",
            )
            scenario_metrics[2].metric(
                "Average phase load",
                f"{float(scenario_row['Beban rata-rata (kW)']):,.2f} kW",
            )
            scenario_metrics[3].metric(
                "Average phase loading",
                f"{float(scenario_row['Loading rata-rata (%)']):,.2f}%",
            )
            st.plotly_chart(
                phase_metrics_chart(scenario_row, selected_phase, scenario_name),
                use_container_width=True,
            )

st.download_button(
    "Download original Excel workbook",
    data=workbook_path.read_bytes() if workbook_path.is_file() else b"",
    file_name=workbook_path.name,
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    disabled=not workbook_path.is_file(),
)