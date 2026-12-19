"""Demand page."""
import pandas as pd
import streamlit as st

import app_data
from data_cleaning import REGIONS
from prediction import summarise_forecast, band_mw

import ui_charts as charts
from ui_common import COLORS, fmt, pretty

HIST_DAYS = 120


def render(sig, clean, bundle, region, days):
    path = app_data.demand_path(sig, region).iloc[:days]
    info = bundle["regions"][region]
    s = summarise_forecast(path, band_mw(bundle, region))
    metrics = info["metrics"]

    st.subheader(f"{region}, next {days} days")
    st.caption(f"Forecast for {pretty(s['start'])} to {pretty(s['end'])}. "
               "Evening peak demand per day, in megawatts.")
    hist = clean[f"{region}_demand"].iloc[-HIST_DAYS:]
    st.plotly_chart(charts.forecast_chart(
        hist, path, "predicted", "Forecast", COLORS["green"], COLORS["green_band"],
        "Demand (MW)", pd.Timestamp(s["peak"]["date"])))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Expected peak", f"{fmt(s['peak']['mw'])} MW")
    k1.caption(f"On {pretty(s['peak']['date'])}, could reach {fmt(s['peak']['mw_upper'])}")
    k2.metric("Average daily demand", f"{fmt(s['average_mw'])} MW")
    k2.caption(f"Range of about ±{fmt(s['band_mw'])} MW on any day")
    k3.metric("Lowest day", f"{fmt(s['lowest_mw'])} MW")
    k3.caption("Usually a Friday or holiday")
    k4.metric("Model used", info["best_model"])
    k4.caption(f"Test error {metrics[info['best_model']]['MAPE']:.1f}% (MAPE)")

    left, right = st.columns(2)
    with left:
        st.subheader("Model performance")
        st.caption("Each model forecast 90 days it had never seen, three times. Lower error is better.")
        rows = []
        for name, m in sorted(metrics.items(), key=lambda kv: kv[1]["MAPE"]):
            tag = " (selected)" if name == info["best_model"] else " (benchmark)" if name.startswith("Naive") else ""
            rows.append({"Model": name + tag, "MAPE (%)": m["MAPE"], "MAE (MW)": m["MAE"],
                         "RMSE (MW)": m["RMSE"], "R²": m["R2"]})
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "MAPE (%)": st.column_config.NumberColumn(format="%.1f"),
            "MAE (MW)": st.column_config.NumberColumn(format="%.0f"),
            "RMSE (MW)": st.column_config.NumberColumn(format="%.0f"),
            "R²": st.column_config.NumberColumn(format="%.2f")})
        st.caption("MAPE is the average percentage miss. The weekday average is a simple benchmark: "
                   "a model has to beat it to be worth using.")
    with right:
        st.subheader("Latest test of the selected model")
        v = info["validation"]
        st.caption(f"{info['best_model']} predicted {pretty(v['dates'][0])} to {pretty(v['dates'][-1])} "
                   f"using only data from before {pretty(v['dates'][0])}.")
        st.plotly_chart(charts.validation_chart(
            pd.to_datetime(v["dates"]), v["actual"], v["predicted"], "Predicted", COLORS["green"]))

    st.subheader("Regional comparison")
    st.caption(f"Expected peak over the next {days} days against the highest demand each region "
               "recorded in the last 12 months.")
    app_data.warm_all_regions(sig)
    rows = []
    for r in REGIONS:
        p = app_data.demand_path(sig, r).iloc[:days]
        last_year = clean[f"{r}_demand"].iloc[-365:]
        rows.append({"Region": r, "Forecast peak (MW)": float(p["predicted"].max()),
                     "Forecast average (MW)": float(p["predicted"].mean()),
                     "Last 12 months peak (MW)": float(last_year.max()),
                     "Model": bundle["regions"][r]["best_model"]})
    cmp_df = pd.DataFrame(rows).sort_values("Forecast peak (MW)", ascending=False)
    st.plotly_chart(charts.comparison_chart(
        cmp_df["Region"], cmp_df["Forecast peak (MW)"], cmp_df["Last 12 months peak (MW)"],
        region, "Forecast peak", "Highest in last 12 months", COLORS["green"], "Demand (MW)"))
    st.dataframe(cmp_df, hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.0f") for c in cmp_df.columns if "(MW)" in c})

    with st.expander("What to keep in mind"):
        st.markdown(
            "- The dataset has nine regional series, not figures for each city inside a region. Forecasts are regional.\n"
            "- The forecast begins the day after the last record in the data and rolls forward one day at a time, "
            "so long forecasts are less certain than short ones. The shaded range is based on the models' real errors in testing.\n"
            "- Weather and future holiday dates are not known in advance. Ramadan and Eid dates beyond the data "
            "can be added in `dataset/future_holidays.csv`.\n"
            "- In 2019 and early 2020 the regional figures look like a fixed split of the national total "
            "(Barishal and Rangpur are identical), so the earliest history is less informative than recent years.")


def downloads(sig, clean, bundle, region, days):
    """CSV payloads for the sidebar download buttons."""
    path = app_data.demand_path(sig, region).iloc[:days]
    one = path.rename(columns={"predicted": "predicted_demand_mw", "lower": "lower_80_mw",
                               "upper": "upper_80_mw"}).round(1)
    one.insert(0, "region", region)
    one["model"] = bundle["regions"][region]["best_model"]
    frames = []
    for r in REGIONS:
        f = app_data.demand_path(sig, r).iloc[:days][["predicted"]].round(1)
        f.columns = ["predicted_demand_mw"]
        f.insert(0, "region", r)
        f["model"] = bundle["regions"][r]["best_model"]
        frames.append(f)
    hist = clean[f"{region}_demand"].rename("demand_mw")
    return {
        f"{region.lower()}_forecast_{days}d.csv": one.rename_axis("date").to_csv(),
        f"all_regions_forecast_{days}d.csv": pd.concat(frames).rename_axis("date").to_csv(),
        f"{region.lower()}_history.csv": hist.to_csv(),
    }
