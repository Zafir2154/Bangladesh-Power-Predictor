"""Load-shedding page."""
import pandas as pd
import streamlit as st

import app_data
from data_cleaning import REGIONS
from shedding import EVENT_MW, summarise_shedding

import ui_charts as charts
from ui_common import COLORS, fmt, pct, pretty

HIST_DAYS = 120
BENCH_REG = "Last-7-day average"
BENCH_CLF = "Last-14-day share of shedding days"
RISK_COLOR = {"High": "red", "Moderate": "orange", "Low": "green"}


def _verdict(model_rmse, bench_rmse):
    if abs(model_rmse - bench_rmse) < 3:           # a 1-2 MW gap is not a real difference
        return "About the same"
    ratio = model_rmse / bench_rmse
    return "Better" if ratio < 0.95 else "Worse" if ratio > 1.05 else "About the same"


def render(sig, clean, shed_bundle, region, days):
    path = app_data.shedding_forecast(sig, region).iloc[:days]
    info = shed_bundle["regions"][region]
    shed = clean[f"{region}_shed"]
    s = summarise_shedding(path, shed)

    st.subheader(f"{region}, next {days} days")
    st.caption(f"Forecast for {pretty(s['start'])} to {pretty(s['end'])}. Megawatts of demand expected "
               "to go unmet each day, averaged over the chance of shedding.")
    st.plotly_chart(charts.forecast_chart(
        shed.iloc[-HIST_DAYS:], path, "expected_mw", "Expected", COLORS["amber"], COLORS["amber_band"],
        "Load shedding (MW)", pd.Timestamp(s["peak"]["date"]),
        hover_extra=("probability", "Chance of shedding"), zero_base=True))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Load-shedding risk", s["risk"])
    k1.caption(f"Average chance {pct(s['average_probability'])} per day; "
               f"{s['high_risk_days']} day{'s' if s['high_risk_days'] != 1 else ''} at 60% or more")
    k2.metric("Expected days with shedding", f"{round(s['expected_days'])} of {len(path)}")
    k2.caption(f"Last 28 days: {s['recent']['last_28_days_with_shedding']} of 28 had shedding")
    k3.metric("Worst expected day", f"{fmt(s['peak']['mw'])} MW")
    k3.caption(f"On {pretty(s['peak']['date'])}, could reach {fmt(s['peak']['mw_upper'])}")
    k4.metric("Average expected shedding", f"{fmt(s['average_mw'])} MW")
    k4.caption(f"Last 28 days averaged {fmt(s['recent']['last_28_avg_mw'])} MW")

    st.subheader("Chance of load shedding each day")
    st.caption(f"How likely it is that at least {EVENT_MW:.0f} MW is cut in {region} on each day. "
               "Green: low (under 30%), amber: moderate (30-60%), red: high (60%+).")
    st.plotly_chart(charts.probability_chart(path["probability"]))

    notes = []
    cm = info["clf_metrics"]
    if 1 - cm[info["best_classifier"]]["Brier"] / cm[BENCH_CLF]["Brier"] < 0.02:
        notes.append(f"In testing, the chance estimates for {region} were no better than the simple "
                     "benchmark, so treat them as a rough guide.")
    if len(path) > 30:
        notes.append("Past about a month, daily values are a seasonal risk level, "
                     "not a prediction of particular days.")
    if notes:
        st.info(" ".join(notes))

    left, right = st.columns(2)
    with left:
        st.subheader("How good are the forecasts?")
        st.caption("Tested by forecasting five separate 90-day periods the models had never seen. Both "
                   "tables are compared with a simple benchmark, because load shedding comes in spells "
                   "and “same as lately” is hard to beat.")
        st.markdown("**Expected megawatts** (lower error is better)")
        reg = [{"Model": n + (" (selected)" if n == info["best_regressor"] else " (benchmark)" if n == BENCH_REG else ""),
                "RMSE (MW)": m["RMSE"], "MAE (MW)": m["MAE"]}
               for n, m in sorted(info["reg_metrics"].items(), key=lambda kv: kv[1]["RMSE"])]
        st.dataframe(pd.DataFrame(reg), hide_index=True, column_config={
            "RMSE (MW)": st.column_config.NumberColumn(format="%.0f"),
            "MAE (MW)": st.column_config.NumberColumn(format="%.0f")})
        st.markdown("**Chance of shedding** (lower Brier score is better)")
        clf = [{"Model": n + (" (selected, calibrated)" if n == info["best_classifier"] else " (benchmark)" if n == BENCH_CLF else ""),
                "Brier": m["Brier"], "AUC": m["AUC"], "Right call (%)": m["Accuracy"] * 100}
               for n, m in sorted(cm.items(), key=lambda kv: kv[1]["Brier"])]
        st.dataframe(pd.DataFrame(clf), hide_index=True, column_config={
            "Brier": st.column_config.NumberColumn(format="%.3f"),
            "AUC": st.column_config.NumberColumn(format="%.2f"),
            "Right call (%)": st.column_config.NumberColumn(format="%.0f")})
        st.caption("RMSE is the typical miss in MW and MAE the average miss. Brier score rewards honest "
                   "probabilities (0 is perfect). AUC is 0.5 for a coin flip and 1.0 for perfect. “Right call” "
                   "counts a day as shedding when the chance is above 50%.")
    with right:
        st.subheader("Latest test period")
        v = info["validation"]
        st.caption(f"The selected model forecast {pretty(v['dates'][0])} to {pretty(v['dates'][-1])} using only "
                   "data from before then. Real shedding is jagged; the forecast tracks the level, not each day.")
        st.plotly_chart(charts.validation_chart(
            pd.to_datetime(v["dates"]), v["actual"], v["predicted"], "Expected", COLORS["amber"], zero_base=True))
        st.markdown("**How the forecast fades with distance**")
        hz = pd.DataFrame([{"Days ahead": h["bucket"].replace("Days ", ""),
                            "Model (MW)": h["model_RMSE"], "Benchmark (MW)": h["bench_RMSE"],
                            "Verdict": _verdict(h["model_RMSE"], h["bench_RMSE"])}
                           for h in info["horizon_table"]])
        st.dataframe(hz, hide_index=True, column_config={
            "Model (MW)": st.column_config.NumberColumn(format="%.0f"),
            "Benchmark (MW)": st.column_config.NumberColumn(format="%.0f")})
        st.caption("Model and benchmark are typical misses (RMSE) at each distance.")
        st.markdown("**Can the chances be trusted?**")
        if info["calibration"]:
            cal = pd.DataFrame([{"We said": f"{c['range']} (avg {pct(c['predicted'])})",
                                 "It happened on": f"{pct(c['actual'])} of days", "Test days": c["days"]}
                                for c in info["calibration"]])
            st.dataframe(cal, hide_index=True)
        else:
            st.caption("Not enough test days.")

    st.subheader("Regional comparison")
    app_data.warm_all_regions(sig)
    rows = []
    for r in REGIONS:
        p = app_data.shedding_forecast(sig, r).iloc[:days]
        sm = summarise_shedding(p, clean[f"{r}_shed"])
        rows.append({"Region": r, "Risk": sm["risk"], "Average chance (%)": sm["average_probability"] * 100,
                     "Expected days": sm["expected_days"], "Average expected (MW)": sm["average_mw"],
                     "Worst day (MW)": sm["peak"]["mw"], "Last 28 days avg (MW)": sm["recent"]["last_28_avg_mw"]})
    cmp_df = pd.DataFrame(rows).sort_values("Average expected (MW)", ascending=False)
    st.caption(f"Average expected load shedding over the next {days} days, against what each region averaged "
               f"over the last 28 days of data. All regions together: about "
               f"{fmt(cmp_df['Average expected (MW)'].sum())} MW on an average day.")
    st.plotly_chart(charts.comparison_chart(
        cmp_df["Region"], cmp_df["Average expected (MW)"], cmp_df["Last 28 days avg (MW)"],
        region, "Expected average", "Last 28 days average", COLORS["amber"], "Load shedding (MW)"))
    st.dataframe(cmp_df, hide_index=True, column_config={
        "Average chance (%)": st.column_config.NumberColumn(format="%.0f"),
        "Expected days": st.column_config.NumberColumn(format="%.0f"),
        "Average expected (MW)": st.column_config.NumberColumn(format="%.0f"),
        "Worst day (MW)": st.column_config.NumberColumn(format="%.0f"),
        "Last 28 days avg (MW)": st.column_config.NumberColumn(format="%.0f")})

    with st.expander("What to keep in mind"):
        st.markdown(
            f"- **Load shedding** here means demand the grid could not supply, in megawatts (demand minus supply), "
            f"as recorded in the dataset. A “shedding day” is a day with at least {EVENT_MW:.0f} MW cut in that region.\n"
            "- **Expected MW is an average outcome.** It includes the days with no shedding, so a 40% chance of a "
            "150 MW cut shows up as about 60 MW. The likely range is wide because shedding is either off or on.\n"
            "- **The main drivers are not known in advance.** Gas and coal shortages, plant outages and weather decide "
            "most shedding, and none can be forecast months ahead. Treat forecasts past about a month as a seasonal "
            "risk level, not a day-by-day prediction.\n"
            "- Shedding is uneven across regions and does not simply follow demand, so each region has its own model.\n"
            "- The forecast begins the day after the last record in the data. Add newer rows to "
            "`dataset/electricity.csv` and retrain to roll it forward.")


def downloads(sig, region, days):
    """CSV payloads for the sidebar download buttons."""
    def frame(r, cols):
        f = app_data.shedding_forecast(sig, r).iloc[:days].rename(columns={
            "probability": "chance_of_load_shedding", "expected_mw": "expected_load_shedding_mw",
            "lower": "likely_low_mw", "upper": "likely_high_mw", "demand_forecast": "forecast_demand_mw"})
        f = f[cols].round(3)
        f.insert(0, "region", r)
        return f.rename_axis("date")
    base = ["chance_of_load_shedding", "expected_load_shedding_mw", "likely_low_mw", "likely_high_mw"]
    return {
        f"{region.lower()}_load_shedding_{days}d.csv": frame(region, base + ["forecast_demand_mw"]).to_csv(),
        f"all_regions_load_shedding_{days}d.csv": pd.concat([frame(r, base) for r in REGIONS]).to_csv(),
    }
