"""DFW Flight Explorer — Streamlit app.

Tabs: Explore, Feature Lab, Predict, Models, Descriptive Report and Inferential.
From the project root, activate `.venv` and run:  streamlit run app/app.py
"""
import os
import re
import sys
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from pandas.tseries.holiday import USFederalHolidayCalendar

# ---------- Configuration ----------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from models import models as delay_models

DATA_DIR = Path(os.environ.get("DFW_DATA_DIR", PROJECT_ROOT / "data" / "processed" / "dfw"))
MIN_FLIGHTS = 200  # minimum flights for an airport or group to count in rankings
REDESIGN_DATE = pd.Timestamp(2026, 4, 1)  # American's DFW schedule redesign (April 2026; day approximate)
CAUSES = ["CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay"]
CAUSE_NAMES = {"CarrierDelay": "Airline", "WeatherDelay": "Weather", "NASDelay": "Air traffic system",
               "SecurityDelay": "Security", "LateAircraftDelay": "Late aircraft"}

# Airline codes reported to BTS since 2017. Codes not listed show as the code alone.
AIRLINE_NAMES = {
    "9E": "Endeavor Air", "AA": "American Airlines", "AS": "Alaska Airlines", "B6": "JetBlue Airways",
    "C5": "CommutAir", "DL": "Delta Air Lines", "EV": "ExpressJet Airlines", "F9": "Frontier Airlines",
    "G4": "Allegiant Air", "G7": "GoJet Airlines", "HA": "Hawaiian Airlines", "MQ": "Envoy Air",
    "MX": "Breeze Airways", "NK": "Spirit Airlines", "OH": "PSA Airlines", "OO": "SkyWest Airlines",
    "PT": "Piedmont Airlines", "QX": "Horizon Air", "UA": "United Airlines", "VX": "Virgin America",
    "WN": "Southwest Airlines", "YV": "Mesa Airlines", "YX": "Republic Airways", "ZW": "Air Wisconsin",
}


def airline_label(code: str) -> str:
    """'AA' -> 'American Airlines [AA]'."""
    return f"{AIRLINE_NAMES[code]} [{code}]" if code in AIRLINE_NAMES else f"[{code}]"


st.set_page_config(page_title="DFW Flight Explorer", page_icon="✈️", layout="wide")


@st.cache_resource(show_spinner="Loading trained models…")
def load_model_bundle():
    return delay_models.load_saved()


# ---------- Data helpers ----------
def file_month(name: str) -> pd.Timestamp | None:
    """'..._2024_7.parquet' -> Timestamp('2024-07-01'); None if the name has no year_month."""
    m = re.search(r"_(\d{4})_(\d{1,2})\.parquet$", name)
    return pd.Timestamp(int(m.group(1)), int(m.group(2)), 1) if m else None


def list_files() -> dict[pd.Timestamp, str]:
    """Monthly files keyed by the first day of their month, oldest first."""
    found = {file_month(p.name): p.name for p in DATA_DIR.glob("*.parquet")}
    return dict(sorted((k, v) for k, v in found.items() if k is not None))


def hhmm(s: pd.Series) -> pd.Series:
    """Scheduled times like '0905', 905 or 905.0 -> 905 as a number."""
    return pd.to_numeric(s.astype(str).str.replace(r"\.0$", "", regex=True), errors="coerce")


@st.cache_data(show_spinner="Loading flights and building features…")
def load(files: tuple[str, ...]) -> pd.DataFrame:
    df = pd.concat((pd.read_parquet(DATA_DIR / f) for f in files), ignore_index=True)
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    df["Period"] = df["FlightDate"].dt.to_period("M").dt.to_timestamp()
    is_dep = df["Origin"].eq("DFW")
    df["Direction"] = is_dep.map({True: "Departure", False: "Arrival"})
    df["OtherAirport"] = df["Dest"].where(is_dep, df["Origin"])
    df["Airline"] = df["Reporting_Airline"].map(airline_label)

    # Times: departure hour, and the scheduled time at DFW (departure time out, arrival time in).
    dep, arr = hhmm(df["CRSDepTime"]), hhmm(df["CRSArrTime"])
    df["DepHour"] = (dep // 100) % 24
    df["DFWTime"] = dep.where(is_dep, arr)
    df["DFWHour"] = (df["DFWTime"] // 100) % 24

    # Hourly congestion: flights scheduled at DFW in the same date and hour.
    df["HourlyFlights"] = df.groupby(["FlightDate", "DFWHour"])["Origin"].transform("size")

    # Holiday window: within 3 days of a U.S. federal holiday.
    hol = USFederalHolidayCalendar().holidays(df["FlightDate"].min() - pd.Timedelta(days=3),
                                              df["FlightDate"].max() + pd.Timedelta(days=3))
    near = {h + pd.Timedelta(days=k) for h in hol for k in range(-3, 4)}
    df["HolidayWindow"] = df["FlightDate"].isin(near)

    # Aircraft sequence through DFW on the same day (only flights touching DFW are in the data).
    df = df.sort_values(["Tail_Number", "FlightDate", "DFWTime"], na_position="last").reset_index(drop=True)
    has_tail = df["Tail_Number"].notna()
    g = df[has_tail].groupby(["Tail_Number", "FlightDate"], sort=False)
    df.loc[has_tail, "PrevLegDelay"] = g["ArrDelay"].shift()
    df.loc[has_tail, "PrevLegDirection"] = g["Direction"].shift()
    df.loc[has_tail, "LegOfDay"] = g.cumcount() + 1

    # Route's past delay rate: the airport's late share in the previous month.
    rates = df.groupby(["OtherAirport", "Period"])["ArrDel15"].mean().rename("RoutePastRate").reset_index()
    rates["Period"] = rates["Period"] + pd.offsets.MonthBegin(1)
    df = df.merge(rates, on=["OtherAirport", "Period"], how="left")

    df["AfterRedesign"] = df["FlightDate"].ge(REDESIGN_DATE)
    return df


def pct(x: float) -> str:
    return "–" if pd.isna(x) else f"{x:.1%}"


# ---------- Feature Lab definitions ----------
DOW = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
FEATURES = {
    "Departure hour": dict(col="DepHour", kind="ordered", fmt=lambda v: f"{int(v):02d}:00",
                           q="Do later departures run later? Delays tend to build through the day."),
    "Day of week": dict(col="DayOfWeek", kind="ordered", fmt=lambda v: DOW.get(int(v), v),
                        q="Are some days of the week worse than others?"),
    "Month": dict(col="Month", kind="ordered", fmt=lambda v: pd.Timestamp(2000, int(v), 1).strftime("%b"),
                  q="Is there a seasonal pattern, such as summer storms or holidays?"),
    "Airline": dict(col="Airline", kind="category", q="Do airlines differ in reliability at DFW?"),
    "Direction": dict(col="Direction", kind="category", q="Are flights into DFW or out of DFW later more often?"),
    "Other airport (top 20)": dict(col="OtherAirport", kind="top", top=20,
                                   q="Which airports connected to DFW have the most delays?"),
    "Hourly congestion at DFW": dict(col="HourlyFlights", kind="numeric",
                                     q="Do busy hours at DFW (more flights scheduled) mean more delays?"),
    "Holiday window (±3 days)": dict(col="HolidayWindow", kind="category",
                                     fmt=lambda v: "Near a holiday" if v else "Normal day",
                                     q="Are flights near federal holidays late more often?"),
    "Aircraft's earlier delay": dict(col="PrevLegDelay", kind="bins",
                                     bins=[-1e9, 0, 15, 30, 60, 1e9],
                                     labels=["Early/on time", "0–15 min", "15–30 min", "30–60 min", "60+ min"],
                                     q="If the same aircraft's earlier flight was late, is this one late too?",
                                     note="Known only shortly before departure, so use it carefully in models. "
                                          "Only earlier flights touching DFW are in the data."),
    "Flight's place in the aircraft's day": dict(col="LegOfDay", kind="ordered",
                                                 fmt=lambda v: "5+" if v >= 5 else str(int(v)), clip=5,
                                                 q="Do delays pile up as an aircraft flies more legs in a day?",
                                                 note="Counts only the aircraft's flights to or from DFW that day."),
    "Route's past delay rate": dict(col="RoutePastRate", kind="numeric",
                                    q="Do airports with many delays last month keep having them?",
                                    note="Empty for the first month loaded, which has no previous month."),
    "Distance": dict(col="Distance", kind="numeric", q="Do longer flights make up time in the air?"),
    "Scheduled flight time": dict(col="CRSElapsedTime", kind="numeric",
                                  q="Do flights with more scheduled time (schedule padding) arrive late less often?"),
    "After April 2026 schedule redesign": dict(col="AfterRedesign", kind="category",
                                               fmt=lambda v: "After redesign" if v else "Before redesign",
                                               q="Did late arrivals change after American moved from 9 to 13 DFW banks?",
                                               note="Select American Airlines and a range spanning April 2026."),
}
SPLITS = {"None": None, "Direction": "Direction", "Year": "Year", "Airline (top 5)": "Airline"}


def groups(d: pd.DataFrame, spec: dict) -> pd.Series:
    """Turn a feature into ordered, readable group labels."""
    s = d[spec["col"]]
    kind = spec["kind"]
    if kind == "numeric":
        out = pd.qcut(s, 8, duplicates="drop")
        cats = out.cat.categories
        nice = [f"{iv.left:.0%}–{iv.right:.0%}" if s.max() <= 1 else f"{iv.left:,.0f}–{iv.right:,.0f}" for iv in cats]
        return out.cat.rename_categories(nice)
    if kind == "bins":
        return pd.cut(s, spec["bins"], labels=spec["labels"])
    if kind == "top":
        top = s.value_counts().nlargest(spec["top"]).index
        return s.where(s.isin(top), "Other")
    if kind == "ordered":
        v = s.clip(upper=spec["clip"]) if "clip" in spec else s
        order = sorted(v.dropna().unique())
        labels = [spec["fmt"](x) for x in order]
        return pd.Categorical(v.map(dict(zip(order, labels))), categories=labels, ordered=True)
    fmt = spec.get("fmt")
    return s.map(fmt) if fmt else s


def feature_table(d: pd.DataFrame, spec: dict, split: str | None = None) -> pd.DataFrame:
    d = d.assign(Group=groups(d, spec))
    keys = ["Group"]
    if split == "Airline":
        top = d["Airline"].value_counts().nlargest(5).index
        d = d.assign(Split=d["Airline"].where(d["Airline"].isin(top), "Other airlines"))
        keys.append("Split")
    elif split:
        d = d.assign(Split=d[split].astype(str))
        keys.append("Split")
    return (d.groupby(keys, observed=True)["ArrDel15"].agg(LateShare="mean", Flights="size")
            .reset_index().query("Flights > 0"))


def spread(t: pd.DataFrame) -> tuple[float, pd.Series | None, pd.Series | None]:
    """Gap in late share between the best and worst group with enough flights."""
    big = t[t["Flights"] >= MIN_FLIGHTS]
    if len(big) < 2:
        return float("nan"), None, None
    best, worst = big.loc[big["LateShare"].idxmin()], big.loc[big["LateShare"].idxmax()]
    return worst["LateShare"] - best["LateShare"], best, worst


# ---------- Sidebar ----------
st.sidebar.title("✈️ DFW Flight Explorer")
files = list_files()
if not files:
    st.error(
        f"No Parquet files found in `{DATA_DIR}`.\n\n"
        "Move your monthly files there, or set the `DFW_DATA_DIR` environment variable."
    )
    st.stop()

first = min(files).date()
last = (max(files) + pd.offsets.MonthEnd(0)).date()
presets = {
    "Last 12 months": (max(pd.Timestamp(first), pd.Timestamp(last) - pd.DateOffset(years=1) + pd.Timedelta(days=1)).date(), last),
    "Pre-pandemic (2017–2019)": (max(first, pd.Timestamp(2017, 1, 1).date()), min(last, pd.Timestamp(2019, 12, 31).date())),
    "Post-pandemic (2023–latest)": (max(first, pd.Timestamp(2023, 1, 1).date()), last),
    "All data": (first, last),
}
preset = st.sidebar.selectbox(
    "Quick range",
    list(presets),
    index=list(presets).index("All data"),
    help="Pick a preset, then fine-tune the dates below.",
)
dates = st.sidebar.date_input(
    "Date range", presets[preset], min_value=first, max_value=last, format="MM/DD/YYYY", key=f"dates_{preset}"
)
if not (isinstance(dates, tuple) and len(dates) == 2):
    st.info("Pick an end date to finish the range.")
    st.stop()
start, end = pd.Timestamp(dates[0]), pd.Timestamp(dates[1])

# Load only the monthly files the range touches.
needed = [name for month, name in files.items() if start.to_period("M") <= month.to_period("M") <= end.to_period("M")]
st.sidebar.caption(f"Loading {len(needed)} of {len(files)} months ({first:%b %Y} – {last:%b %Y} available).")
if len(needed) > 36:
    st.sidebar.warning("Long ranges take longer to load the first time.")
df = load(tuple(needed))

direction = st.sidebar.radio("Direction", ["All", "Departure", "Arrival"], horizontal=True)
# Airline checkboxes: one per airline in the loaded data, all ticked at first.
airlines = sorted(df["Reporting_Airline"].dropna().unique(), key=airline_label)
for code in airlines:
    st.session_state.setdefault(f"airline_{code}", True)
st.sidebar.markdown("**Airlines**")
b1, b2 = st.sidebar.columns(2)
if b1.button("Select all", width="stretch"):
    for code in airlines:
        st.session_state[f"airline_{code}"] = True
if b2.button("Clear all", width="stretch"):
    for code in airlines:
        st.session_state[f"airline_{code}"] = False
with st.sidebar.expander(f"Choose airlines ({len(airlines)} in this range)", expanded=True):
    pick_airlines = [code for code in airlines if st.checkbox(airline_label(code), key=f"airline_{code}")]
if not pick_airlines:
    st.info("Tick at least one airline in the sidebar.")

f = df[df["FlightDate"].between(start, end) & df["Reporting_Airline"].isin(pick_airlines)]
if direction != "All":
    f = f[f["Direction"] == direction]

flown = f[f["Cancelled"] == 0]  # delay metrics exclude cancelled flights
st.sidebar.caption(f"{len(f):,} flights match the filters.")
if f.empty:
    st.warning("No flights match the current filters. Explore and Feature Lab will be empty, but Predict and Models remain available.")

# ---------- Tabs ----------
tab_explore, tab_lab, tab_predict, tab_models, tab_report = st.tabs(
    ["Explore", "Feature Lab", "Predict", "Models", "Report"]
)

with tab_explore:
    st.header("Explore DFW flights")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Flights", f"{len(f):,}")
    k2.metric("Arrived 15+ min late", pct(flown["ArrDel15"].mean()))
    k3.metric("Cancelled", pct(f["Cancelled"].mean()))
    k4.metric("Median arrival delay", f"{flown['ArrDelay'].median():.0f} min")
    k5.metric("Avg taxi-out", f"{flown['TaxiOut'].mean():.0f} min")

    c1, c2 = st.columns(2)
    monthly = flown.groupby("Period").agg(Flights=("ArrDel15", "size"), Delayed=("ArrDel15", "mean")).reset_index()
    c1.plotly_chart(px.bar(monthly, x="Period", y="Flights", title="Flights per month"), width="stretch")
    c2.plotly_chart(
        px.line(monthly, x="Period", y="Delayed", markers=True, title="Share arriving 15+ min late")
        .update_yaxes(tickformat=".0%"),
        width="stretch",
    )

    c3, c4 = st.columns(2)
    by_hour = flown.groupby("DepTimeBlk")["ArrDel15"].mean().reset_index()
    c3.plotly_chart(
        px.bar(by_hour, x="DepTimeBlk", y="ArrDel15", title="Late share by departure time")
        .update_yaxes(tickformat=".0%", title="Late share").update_xaxes(title="Departure hour"),
        width="stretch",
    )
    by_airline = (
        flown.groupby("Airline")["ArrDel15"].agg(["mean", "size"]).reset_index()
        .rename(columns={"mean": "Late share", "size": "Flights"}).sort_values("Late share")
    )
    c4.plotly_chart(
        px.bar(by_airline, x="Late share", y="Airline", orientation="h",
               hover_data=["Flights"], title="Late share by airline")
        .update_xaxes(tickformat=".0%").update_yaxes(title="Airline"),
        width="stretch",
    )

    c5, c6 = st.columns(2)
    routes = (
        flown.groupby("OtherAirport")["ArrDel15"].agg(["mean", "size"]).reset_index()
        .rename(columns={"mean": "Late share", "size": "Flights"})
        .query("Flights >= @MIN_FLIGHTS").nlargest(15, "Late share").sort_values("Late share")
    )
    c5.plotly_chart(
        px.bar(routes, x="Late share", y="OtherAirport", orientation="h", hover_data=["Flights"],
               title=f"Most delay-prone airports to/from DFW (≥{MIN_FLIGHTS} flights)")
        .update_xaxes(tickformat=".0%").update_yaxes(title="Airport"),
        width="stretch",
    )
    present = [c for c in CAUSES if c in flown]
    if present:
        hours = (flown[present].sum() / 60).rename(CAUSE_NAMES).sort_values()
        c6.plotly_chart(
            px.bar(x=hours.values, y=hours.index, orientation="h", title="Total delay hours by cause")
            .update_xaxes(title="Hours").update_yaxes(title="Cause"),
            width="stretch",
        )

    with st.expander("Filtered data (first 1,000 rows)"):
        st.dataframe(f.head(1000), width="stretch")
        st.download_button("Download filtered data as CSV", f.to_csv(index=False), "dfw_filtered.csv")

with tab_lab:
    st.header("Feature Lab")
    st.caption("Pick a feature to see how the share of flights arriving 15+ minutes late changes across its values. "
               "Big gaps between groups with many flights point to useful model features.")
    lab = flown.dropna(subset=["ArrDel15"])

    s1, s2 = st.columns([2, 1])
    name = s1.selectbox("Feature", list(FEATURES))
    split_name = s2.selectbox("Split by", list(SPLITS))
    spec = FEATURES[name]
    st.markdown(f"**Question:** {spec['q']}")
    if "note" in spec:
        st.caption(f"Note: {spec['note']}")

    usable = lab[spec["col"]].notna()
    if usable.sum() == 0:
        st.warning("This feature has no values for the current filters.")
    else:
        d = lab[usable]
        overall = feature_table(d, spec)
        gap, best, worst = spread(overall)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Gap, best to worst group", "–" if pd.isna(gap) else f"{gap * 100:.1f} pts")
        m2.metric("Best group", "–" if best is None else str(best["Group"]),
                  None if best is None else f"{best['LateShare']:.1%} late", delta_color="off")
        m3.metric("Worst group", "–" if worst is None else str(worst["Group"]),
                  None if worst is None else f"{worst['LateShare']:.1%} late", delta_color="off")
        if spec["kind"] in ("numeric", "bins") or d[spec["col"]].dtype == bool:
            corr = d[spec["col"]].astype(float).corr(d["ArrDel15"])
            m4.metric("Correlation with being late", f"{corr:+.3f}")
        else:
            m4.metric("Flights analyzed", f"{len(d):,}")
        st.caption(f"Best and worst groups only count groups with at least {MIN_FLIGHTS} flights.")

        split = SPLITS[split_name]
        t = feature_table(d, spec, split)
        order = [str(c) for c in overall["Group"]]
        t["Group"] = t["Group"].astype(str)
        chart_args = dict(x="Group", y="LateShare", hover_data=["Flights"],
                          category_orders={"Group": order}, title=f"Late share by {name.lower()}")
        if split:
            fig = px.line(t, color="Split", markers=True, **chart_args)
        else:
            fig = px.bar(t, **chart_args)
        c1, c2 = st.columns(2)
        c1.plotly_chart(fig.update_yaxes(tickformat=".0%", title="Late share").update_xaxes(title=name),
                        width="stretch")

        present = [c for c in CAUSES if c in d]
        if present:
            cause = (d.assign(Group=groups(d, spec)).groupby("Group", observed=True)[present].sum()
                     .rename(columns=CAUSE_NAMES))
            share = cause.div(cause.sum(axis=1), axis=0).reset_index()
            share["Group"] = share["Group"].astype(str)
            long = share.melt(id_vars="Group", var_name="Cause", value_name="Share")
            c2.plotly_chart(
                px.bar(long, x="Group", y="Share", color="Cause", category_orders={"Group": order},
                       title="What causes the delay minutes in each group")
                .update_yaxes(tickformat=".0%", title="Share of delay minutes").update_xaxes(title=name),
                width="stretch",
            )

        with st.expander("Table"):
            st.dataframe(t.rename(columns={"LateShare": "Late share"}).style.format({"Late share": "{:.1%}"}),
                         width="stretch")

    st.divider()
    st.subheader("Which features matter most?")
    st.caption("Ranks every feature by the gap in late share between its best and worst group. "
               "Uses up to 300,000 flights from the current filters.")
    if st.button("Rank all features"):
        sample = lab.sample(min(len(lab), 300_000), random_state=42)
        rows = []
        for fname, fspec in FEATURES.items():
            ds = sample[sample[fspec["col"]].notna()]
            if ds.empty:
                continue
            g, b, w = spread(feature_table(ds, fspec))
            if not pd.isna(g):
                rows.append({"Feature": fname, "Gap (pts)": g * 100, "Best group": str(b["Group"]),
                             "Worst group": str(w["Group"])})
        if rows:
            rank = pd.DataFrame(rows).sort_values("Gap (pts)")
            st.plotly_chart(px.bar(rank, x="Gap (pts)", y="Feature", orientation="h",
                                   hover_data=["Best group", "Worst group"],
                                   title="Gap in late share between best and worst group"),
                            width="stretch")
            st.dataframe(rank.sort_values("Gap (pts)", ascending=False).round(1), width="stretch", hide_index=True)
        else:
            st.info("Not enough flights in the current filters to rank features.")

with tab_predict:
    st.header("Predict flight delay")
    st.caption(
        "Estimate the chance that an operated flight arrives at least 15 minutes late. "
        "Route distance and scheduled duration use recent historical medians."
    )
    bundle = load_model_bundle()

    if bundle is None:
        st.info("No trained models found. Activate `.venv`, then run `python scripts/train_models.py` from the project root.")
    else:
        saved_models, results, lookups = bundle
        route_options = lookups["routes"].reset_index(drop=True)
        model_results = results.get("models", {})
        model_keys = [
            key for key in delay_models.MODELS
            if key in saved_models and key in model_results
        ]

        if route_options.empty:
            st.warning("The saved lookup data does not contain any routes.")
        elif not model_keys:
            st.warning("No matching trained models and evaluation results were found. Train the models again.")
        else:
            def format_route(index: int) -> str:
                route = route_options.iloc[index]
                return (
                    f"{route['Reporting_Airline']} — {route['Direction']} — "
                    f"{route['OtherAirport']} ({int(route['Flights']):,} recent flights)"
                )

            with st.form("flight_prediction_form"):
                route_index = st.selectbox(
                    "Airline and route",
                    options=range(len(route_options)),
                    format_func=format_route,
                )
                model_key = st.selectbox(
                    "Prediction model",
                    options=model_keys,
                    format_func=lambda key: delay_models.MODELS[key],
                )
                flight_date = st.date_input(
                    "Flight date",
                    value=pd.Timestamp.today().date(),
                    help="Use the date of the flight in the schedule.",
                )

                route = route_options.iloc[route_index]
                if route["Direction"] == "Departure":
                    scheduled_dfw_time = st.time_input(
                        "Scheduled departure time at DFW",
                        value=time(12, 0),
                    )
                    dep_hour = scheduled_dfw_time.hour
                    dfw_hour = scheduled_dfw_time.hour
                else:
                    col1, col2 = st.columns(2)
                    scheduled_origin_departure = col1.time_input(
                        "Scheduled departure time at origin",
                        value=time(9, 0),
                    )
                    scheduled_dfw_arrival = col2.time_input(
                        "Scheduled arrival time at DFW",
                        value=time(12, 0),
                    )
                    dep_hour = scheduled_origin_departure.hour
                    dfw_hour = scheduled_dfw_arrival.hour

                leg = st.number_input(
                    "Aircraft's leg of the day",
                    min_value=1,
                    max_value=30,
                    value=1,
                    help="Count the aircraft's flights touching DFW earlier that day.",
                )
                has_previous_delay = st.checkbox(
                    "I know the aircraft's previous-leg arrival delay"
                )
                previous_delay = None
                if has_previous_delay:
                    previous_delay = st.number_input(
                        "Previous-leg arrival delay (minutes)",
                        min_value=-120.0,
                        max_value=1440.0,
                        value=0.0,
                        step=5.0,
                    )

                submitted = st.form_submit_button("Predict")

            if submitted:
                route = route_options.iloc[route_index]
                row = {
                    "airline": route["Reporting_Airline"],
                    "direction": route["Direction"],
                    "airport": route["OtherAirport"],
                    "date": flight_date,
                    "dep_hour": int(dep_hour),
                    "dfw_hour": int(dfw_hour),
                    "leg": int(leg),
                    "prev_delay": previous_delay,
                    "distance": route["Distance"],
                    "elapsed": route["CRSElapsedTime"],
                }
                features = delay_models.flight_rows([row], lookups)
                probability = float(saved_models[model_key].predict_proba(features)[0, 1])
                threshold = float(model_results[model_key]["threshold"])

                st.metric("Estimated chance of arriving 15+ minutes late", f"{probability:.1%}")
                st.caption(
                    f"{delay_models.MODELS[model_key]} decision threshold: {threshold:.1%}. "
                    "This classification threshold is selected on the validation data."
                )
                if probability >= threshold:
                    st.warning("The model classifies this flight as likely to arrive 15+ minutes late.")
                else:
                    st.success("The model does not classify this flight as likely to arrive 15+ minutes late.")

with tab_models:
    st.header("Model comparison")
    if st.button("Reload trained model files"):
        load_model_bundle.clear()
        st.rerun()
    bundle = load_model_bundle()

    if bundle is None:
        st.info("No trained model results found. Activate `.venv`, then run `python scripts/train_models.py` from the project root.")
    else:
        saved_models, results, lookups = bundle
        model_results = results.get("models", {})
        result_keys = [key for key in delay_models.MODELS if key in model_results]

        if not result_keys:
            st.warning("No model evaluation results were found.")
        else:
            st.caption(
                f"Target: arrival 15+ minutes late. Models are evaluated on a later, held-out test period. "
                f"Last trained: {results.get('trained_at', 'unknown')}."
            )
            score_table = pd.DataFrame({
                model_results[key]["label"]: {
                    **model_results[key]["scores"],
                    "Decision threshold": model_results[key]["threshold"],
                }
                for key in result_keys
            }).T
            st.subheader("Held-out test metrics")
            st.dataframe(score_table.round(3), width="stretch")

            importance_key = st.selectbox(
                "Feature importance for",
                options=result_keys,
                format_func=lambda key: model_results[key]["label"],
            )
            importance = model_results[importance_key]["importance"]
            importance_df = pd.DataFrame({
                "Feature": importance.index.map(
                    lambda feature: delay_models.FEATURE_NAMES.get(feature, feature)
                ),
                "Importance": importance.to_numpy(),
            }).sort_values("Importance", ascending=True)

            st.subheader("Permutation feature importance")
            st.caption("Higher values indicate a larger effect on test-set ROC AUC when that feature is shuffled.")
            st.plotly_chart(
                px.bar(
                    importance_df,
                    x="Importance",
                    y="Feature",
                    orientation="h",
                    title=delay_models.MODELS[importance_key],
                ),
                width="stretch",
            )

            monthly_auc = model_results[importance_key].get("monthly_auc")
            if monthly_auc is not None and not monthly_auc.empty:
                monthly_df = monthly_auc.rename("ROC AUC").rename_axis("Month").reset_index()
                monthly_df["Month"] = monthly_df["Month"].astype(str)
                st.subheader("Test ROC AUC by month")
                st.plotly_chart(
                    px.line(monthly_df, x="Month", y="ROC AUC", markers=True),
                    width="stretch",
                )

with tab_report:
    st.header("DFW flight report")
    st.subheader("Descriptive analysis")
    st.caption(
        "A data-driven summary of the ten questions, using the date range, airlines and direction "
        "selected in the sidebar. Delay rates exclude cancelled flights; cancellation rates include all flights."
    )
    coverage_start, coverage_end = min(files), max(files)
    st.info(
        f"Available monthly files cover {coverage_start:%b %Y}–{coverage_end:%b %Y}. "
        "The report uses the full available dataset by default; adjust the date range in the sidebar if needed."
    )
    st.caption(
        f"Report filters: {start:%b %d, %Y}–{end:%b %d, %Y} · {direction} · "
        f"{len(pick_airlines)} airlines selected."
    )

    if f.empty:
        st.warning("There are no flights for the selected filters, so a report cannot be generated.")
    else:
        operated = f[f["Cancelled"].eq(0)]
        valid_arrivals = operated["ArrDelay"].dropna()
        annual = f.groupby("Year").agg(Flights=("FlightDate", "size")).reset_index()
        annual_late = operated.groupby("Year")["ArrDel15"].mean().rename("Late share")
        annual_cancel = f.groupby("Year")["Cancelled"].mean().rename("Cancellation rate")
        annual = annual.join(annual_late, on="Year").join(annual_cancel, on="Year")
        annual["Taxi-out (min)"] = operated.groupby("Year")["TaxiOut"].mean().reindex(annual["Year"]).to_numpy()

        report_sections = []
        report_sections.append(
            f"## 1. Flight volumes and on-time performance across the available years\n"
            f"Coverage is {coverage_start:%b %Y}–{coverage_end:%b %Y}. Within the selected period, "
            f"annual flights ranged from {annual['Flights'].min():,.0f} to {annual['Flights'].max():,.0f}. "
            "The annual chart shows volume and the share arriving at least 15 minutes late."
        )
        report_sections.append(
            f"## 2. Airline on-time performance\n"
            "Rankings use airlines with at least 200 operated flights in the selected data. "
            "A lower late-arrival share means better on-time performance."
        )

        annual_fig = px.bar(annual, x="Year", y="Flights", title="Annual DFW flight volume")
        annual_fig.update_layout(yaxis_title="Flights")
        st.plotly_chart(annual_fig, width="stretch")
        annual_rate = annual.melt(
            id_vars="Year", value_vars=["Late share", "Cancellation rate"],
            var_name="Measure", value_name="Rate",
        )
        st.plotly_chart(
            px.line(annual_rate, x="Year", y="Rate", color="Measure", markers=True,
                    title="Annual late-arrival and cancellation rates")
            .update_yaxes(tickformat=".0%"),
            width="stretch",
        )
        st.dataframe(
            annual[["Year", "Flights", "Late share", "Cancellation rate"]].style.format(
                {"Flights": "{:,.0f}", "Late share": "{:.1%}", "Cancellation rate": "{:.1%}"}
            ),
            hide_index=True,
            width="stretch",
        )

        airline_summary = (
            operated.groupby(["Reporting_Airline", "Airline"])["ArrDel15"]
            .agg(LateShare="mean", Flights="size").reset_index()
            .query("Flights >= @MIN_FLIGHTS").sort_values("LateShare")
        )
        if not airline_summary.empty:
            best_airline, worst_airline = airline_summary.iloc[0], airline_summary.iloc[-1]
            st.markdown(
                f"**Best on-time rate:** {best_airline['Airline']} "
                f"({1 - best_airline['LateShare']:.1%}, {best_airline['Flights']:,.0f} flights). "
                f"**Lowest:** {worst_airline['Airline']} "
                f"({1 - worst_airline['LateShare']:.1%}, {worst_airline['Flights']:,.0f} flights)."
            )
            st.plotly_chart(
                px.bar(airline_summary, x="LateShare", y="Airline", orientation="h",
                       hover_data=["Flights"], title="Airline late-arrival rate (eligible airlines)")
                .update_xaxes(tickformat=".0%"),
                width="stretch",
            )
            st.dataframe(
                airline_summary.assign(OnTime=1 - airline_summary["LateShare"])
                [["Airline", "Flights", "OnTime", "LateShare"]]
                .rename(columns={"OnTime": "On-time rate", "LateShare": "Late-arrival rate"})
                .style.format({"On-time rate": "{:.1%}", "Late-arrival rate": "{:.1%}"}),
                hide_index=True,
                width="stretch",
            )
            report_sections[1] += (
                f" Best: {best_airline['Airline']} at {1 - best_airline['LateShare']:.1%} on time; "
                f"lowest: {worst_airline['Airline']} at {1 - worst_airline['LateShare']:.1%}."
            )
        else:
            st.info(f"No airline has at least {MIN_FLIGHTS} operated flights in this selection.")
            report_sections[1] += f" No airline met the {MIN_FLIGHTS}-flight threshold."

        route_summary = (
            f.groupby(["Direction", "OtherAirport"])
            .agg(
                Flights=("FlightDate", "size"),
                Cancellations=("Cancelled", "mean"),
            )
            .join(operated.groupby(["Direction", "OtherAirport"])["ArrDelay"].mean().rename("AvgDelay"))
            .reset_index()
            .query("Flights >= @MIN_FLIGHTS")
        )
        if not route_summary.empty:
            delay_routes = route_summary.dropna(subset=["AvgDelay"]).nlargest(10, "AvgDelay")
            cancel_routes = route_summary.nlargest(10, "Cancellations")
            r1, r2 = st.columns(2)
            r1.subheader("Routes with highest average arrival delay")
            r1.dataframe(
                delay_routes.rename(columns={"OtherAirport": "Airport", "AvgDelay": "Avg delay (min)"})
                .style.format({"Avg delay (min)": "{:.1f}", "Cancellations": "{:.1%}"}),
                hide_index=True, width="stretch",
            )
            r2.subheader("Routes with highest cancellation rate")
            r2.dataframe(
                cancel_routes.rename(columns={"OtherAirport": "Airport", "Cancellations": "Cancellation rate"})
                .style.format({"Cancellation rate": "{:.1%}", "AvgDelay": "{:.1f}"}),
                hide_index=True, width="stretch",
            )
            worst_delay_route = delay_routes.iloc[0]
            worst_cancel_route = cancel_routes.iloc[0]
            report_sections.append(
                f"## 3. Routes with delays and cancellations\n"
                f"Among routes with at least {MIN_FLIGHTS} flights, the highest mean arrival delay was "
                f"{worst_delay_route['AvgDelay']:.1f} min at {worst_delay_route['Direction'].lower()} "
                f"DFW–{worst_delay_route['OtherAirport']}. The highest cancellation rate was "
                f"{worst_cancel_route['Cancellations']:.1%} at {worst_cancel_route['Direction'].lower()} "
                f"DFW–{worst_cancel_route['OtherAirport']}. Average delay excludes cancellations; "
                "the cancellation rate includes them."
            )
        else:
            st.info(f"No routes have at least {MIN_FLIGHTS} flights in this selection.")
            report_sections.append("## 3. Routes\nNo routes met the minimum flight-count threshold.")

        if not valid_arrivals.empty:
            delay_bins = [-float("inf"), 0, 15, 60, 120, 240, float("inf")]
            delay_labels = ["Early (<0 min)", "On time (0–14)", "15–59 min", "60–119 min",
                            "120–239 min", "240+ min"]
            delay_dist = (
                pd.cut(valid_arrivals, bins=delay_bins, labels=delay_labels, right=False)
                .value_counts(sort=False).rename_axis("Arrival delay").rename("Flights").reset_index()
            )
            delay_dist["Share"] = delay_dist["Flights"] / delay_dist["Flights"].sum()
            quantiles = valid_arrivals.quantile([.5, .9, .95, .99])
            over_3h, over_6h = (valid_arrivals >= 180).mean(), (valid_arrivals >= 360).mean()
            st.subheader("Arrival-delay distribution and long-delay tail")
            d1, d2 = st.columns([2, 1])
            d1.plotly_chart(
                px.bar(delay_dist, x="Arrival delay", y="Share", hover_data=["Flights"],
                       title="Distribution of arrival delay")
                .update_yaxes(tickformat=".0%", title="Share of operated flights"),
                width="stretch",
            )
            d2.metric("Median", f"{quantiles.loc[.5]:.0f} min")
            d2.metric("90th / 95th percentile", f"{quantiles.loc[.9]:.0f} / {quantiles.loc[.95]:.0f} min")
            d2.metric("99th percentile", f"{quantiles.loc[.99]:.0f} min")
            d2.metric("3+ hours late", pct(over_3h))
            d2.metric("6+ hours late", pct(over_6h))
            st.dataframe(
                delay_dist.style.format({"Share": "{:.1%}", "Flights": "{:,.0f}"}),
                hide_index=True, width="stretch",
            )
            report_sections.append(
                f"## 4. Arrival delays and the long tail\n"
                f"Median delay: {quantiles.loc[.5]:.0f} min; 90th/95th/99th percentiles: "
                f"{quantiles.loc[.9]:.0f}/{quantiles.loc[.95]:.0f}/{quantiles.loc[.99]:.0f} min. "
                f"{over_3h:.1%} arrived at least 3 hours late and {over_6h:.1%} at least 6 hours late."
            )
        else:
            report_sections.append("## 4. Arrival delays\nNo operated flights with arrival-delay values were available.")

        cause_cols = [cause for cause in CAUSES if cause in operated.columns]
        if cause_cols:
            yearly_causes = operated.groupby("Year")[cause_cols].sum(min_count=1).fillna(0) / 60
            yearly_causes.columns = [CAUSE_NAMES[cause] for cause in cause_cols]
            total_causes = yearly_causes.sum()
            cause_shares = total_causes / total_causes.sum() if total_causes.sum() else total_causes
            if total_causes.sum() > 0:
                st.subheader("Delay minutes by reported cause")
                st.plotly_chart(
                    px.area(yearly_causes.reset_index(), x="Year", y=yearly_causes.columns,
                            title="Reported delay hours by cause and year")
                    .update_yaxes(title="Delay hours"),
                    width="stretch",
                )
                st.dataframe(
                    pd.DataFrame({"Delay hours": total_causes, "Share": cause_shares})
                    .sort_values("Delay hours", ascending=False)
                    .style.format({"Delay hours": "{:,.0f}", "Share": "{:.1%}"}),
                    width="stretch",
                )
                cause_text = ", ".join(
                    f"{name} {share:.1%}" for name, share in cause_shares.sort_values(ascending=False).items()
                )
                report_sections.append(
                    f"## 5. Delay causes and changes over time\n"
                    f"Cause shares of reported delay minutes in this selection: {cause_text}. "
                    "The annual stacked-area chart shows how the mix changes. Cause totals are BTS-reported "
                    "minutes and may not be populated for every flight."
                )
            else:
                report_sections.append("## 5. Delay causes\nNo reported cause-delay minutes were available.")

        if "DFWHour" in operated:
            by_hour = (
                operated.groupby("DFWHour")
                .agg(Flights=("ArrDel15", "size"), LateShare=("ArrDel15", "mean"),
                     AvgDelay=("ArrDelay", "mean"))
                .reset_index().dropna(subset=["DFWHour"])
            )
            if not by_hour.empty:
                st.subheader("How delays build through the day")
                st.plotly_chart(
                    px.line(by_hour, x="DFWHour", y="AvgDelay", markers=True,
                            hover_data=["Flights", "LateShare"],
                            title="Mean arrival delay by scheduled hour at DFW")
                    .update_xaxes(title="Scheduled DFW hour (local schedule time)")
                    .update_yaxes(title="Mean arrival delay (min)"),
                    width="stretch",
                )
                peak_hour, low_hour = by_hour.loc[by_hour["AvgDelay"].idxmax()], by_hour.loc[by_hour["AvgDelay"].idxmin()]
                report_sections.append(
                    f"## 6. Delays through the day\n"
                    f"Among hours with flights in the selected data, the highest mean arrival delay was "
                    f"{peak_hour['AvgDelay']:.1f} min at scheduled hour {int(peak_hour['DFWHour']):02d}:00; "
                    f"the lowest was {low_hour['AvgDelay']:.1f} min at {int(low_hour['DFWHour']):02d}:00. "
                    "Hours are based on the scheduled DFW departure time for departures and scheduled DFW arrival "
                    "time for arrivals."
                )

        month_summary = (
            f.groupby("Month").agg(Flights=("FlightDate", "size"), Cancellations=("Cancelled", "mean"))
            .join(operated.groupby("Month")["ArrDelay"].mean().rename("AvgDelay"))
            .reindex(range(1, 13)).dropna(subset=["Flights"]).reset_index()
        )
        if not month_summary.empty:
            month_summary["MonthName"] = month_summary["Month"].map(
                lambda month: pd.Timestamp(2000, int(month), 1).strftime("%b")
            )
            st.subheader("Seasonality")
            st.plotly_chart(
                px.line(month_summary, x="MonthName", y=["AvgDelay", "Cancellations"],
                        markers=True, title="Average delay and cancellation rate by calendar month")
                .update_yaxes(title="Value; delay in minutes, cancellations as rate"),
                width="stretch",
            )
            peak_delay_month = month_summary.loc[month_summary["AvgDelay"].idxmax()]
            low_delay_month = month_summary.loc[month_summary["AvgDelay"].idxmin()]
            peak_cancel_month = month_summary.loc[month_summary["Cancellations"].idxmax()]
            report_sections.append(
                f"## 7. Seasonal patterns\n"
                f"Highest average arrival delay: {peak_delay_month['MonthName']} "
                f"({peak_delay_month['AvgDelay']:.1f} min); lowest: {low_delay_month['MonthName']} "
                f"({low_delay_month['AvgDelay']:.1f} min). Highest cancellation rate: "
                f"{peak_cancel_month['MonthName']} ({peak_cancel_month['Cancellations']:.1%}). "
                "These are pooled month-of-year averages, so they summarize the selected years rather than "
                "claiming each individual year followed the same pattern."
            )

        st.subheader("Severe-weather periods")
        feb_2021 = f[f["FlightDate"].between("2021-02-01", "2021-02-28")]
        other_feb = f[(f["Month"] == 2) & (f["Year"] != 2021)]
        weather_cancels = f[f["CancellationCode"].eq("B")] if "CancellationCode" in f else f.iloc[0:0]
        summer_weather = weather_cancels[weather_cancels["Month"].isin([6, 7, 8])]
        wx1, wx2, wx3 = st.columns(3)
        if not feb_2021.empty:
            wx1.metric("Feb 2021 cancellations", pct(feb_2021["Cancelled"].mean()),
                       f"{len(feb_2021):,} flights")
            wx2.metric("Feb 2021 diversions", pct(feb_2021["Diverted"].mean()))
        else:
            wx1.info("February 2021 is outside the selected date range.")
        if not other_feb.empty:
            wx3.metric("Other February cancellation rate", pct(other_feb["Cancelled"].mean()),
                       f"{len(other_feb):,} flights")
        else:
            wx3.info("No other February observations in this selection.")
        if not summer_weather.empty:
            st.write(
                f"Summer (June–August) weather-coded cancellations: {len(summer_weather):,} "
                f"({len(summer_weather) / max(int(f['Month'].isin([6, 7, 8]).sum()), 1):.1%} "
                "of summer flights)."
            )
            storm_days = (
                summer_weather.groupby("FlightDate").size().rename("Weather cancellations")
                .nlargest(10).reset_index()
            )
            st.dataframe(storm_days, hide_index=True, width="stretch")
        else:
            st.write("No summer weather-coded cancellations appear in this selection.")
        if not feb_2021.empty:
            feb_wx_cancel = feb_2021["Cancelled"].mean()
            feb_divert = feb_2021["Diverted"].mean()
            compare = (
                f"February 2021 had a {feb_wx_cancel:.1%} cancellation rate and "
                f"{feb_divert:.1%} diversion rate"
            )
            if not other_feb.empty:
                compare += f", versus {other_feb['Cancelled'].mean():.1%} cancellations in other Februaries"
            report_sections.append(
                f"## 8. Severe-weather periods\n{compare}. Summer weather-coded cancellations are counted "
                "using BTS cancellation code B. The data can show when cancellations and diversions spiked, "
                "but does not identify individual thunderstorm events or prove that weather caused every "
                "observed disruption."
            )
        else:
            report_sections.append(
                "## 8. Severe-weather periods\nFebruary 2021 is outside the selected range. "
                "Summer cancellations are identified by BTS weather cancellation code where available."
            )

        taxi_monthly = (
            operated.groupby("Period").agg(Flights=("FlightDate", "size"), TaxiOut=("TaxiOut", "mean"))
            .dropna().reset_index()
        )
        if not taxi_monthly.empty:
            taxi_corr = taxi_monthly["Flights"].corr(taxi_monthly["TaxiOut"]) if len(taxi_monthly) > 1 else float("nan")
            st.subheader("Taxi-out time and flight volume")
            st.plotly_chart(
                px.scatter(taxi_monthly, x="Flights", y="TaxiOut", hover_data=["Period"],
                           trendline="ols" if len(taxi_monthly) > 1 else None,
                           title="Monthly taxi-out time vs. operated flights")
                .update_xaxes(title="Operated flights per month")
                .update_yaxes(title="Mean taxi-out time (min)"),
                width="stretch",
            )
            report_sections.append(
                f"## 9. Taxi-out time as volume changes\n"
                f"Across months in the selected range, the correlation between operated flight count and mean "
                f"taxi-out was {taxi_corr:+.2f}. The scatterplot shows the relationship; correlation alone "
                "does not establish that volume caused taxi-out changes."
            )

        pandemic_rows = annual[annual["Year"].between(2019, 2025)]
        if not pandemic_rows.empty:
            st.subheader("Pandemic disruption and recovery")
            st.dataframe(
                pandemic_rows.style.format(
                    {"Flights": "{:,.0f}", "Late share": "{:.1%}", "Cancellation rate": "{:.1%}"}
                ),
                hide_index=True, width="stretch",
            )
            y2019, y2020 = annual[annual["Year"] == 2019], annual[annual["Year"] == 2020]
            if not y2019.empty and not y2020.empty:
                baseline, pandemic = y2019.iloc[0], y2020.iloc[0]
                volume_change = pandemic["Flights"] / baseline["Flights"] - 1
                recovery = annual[annual["Year"] > 2020].copy()
                recovered_year = recovery.loc[recovery["Flights"] >= baseline["Flights"], "Year"]
                recovery_text = (
                    f"Annual volume first met/exceeded 2019 in {int(recovered_year.iloc[0])}."
                    if not recovered_year.empty else "Annual volume had not yet reached 2019 levels in the selected data."
                )
                report_sections.append(
                    f"## 10. Pandemic impact and recovery\n"
                    f"From 2019 to 2020, annual volume changed by {volume_change:+.1%}; late-arrival rate moved "
                    f"from {baseline['Late share']:.1%} to {pandemic['Late share']:.1%}, and cancellation rate "
                    f"from {baseline['Cancellation rate']:.1%} to {pandemic['Cancellation rate']:.1%}. "
                    f"{recovery_text} See the annual series for the performance trajectory."
                )
            else:
                report_sections.append(
                    "## 10. Pandemic impact and recovery\n"
                    "The selected data does not contain both 2019 and 2020, so a direct baseline comparison is unavailable."
                )
        else:
            report_sections.append("## 10. Pandemic impact and recovery\nNo annual observations from 2019–2025 are selected.")

        report = (
            "# DFW Flight Performance Report\n\n"
            f"Selected dates: {start:%Y-%m-%d} to {end:%Y-%m-%d}. "
            f"Direction: {direction}. Airlines selected: {len(pick_airlines)}.\n\n"
            "Rates and rankings are calculated from the filtered records. On-time performance is the share "
            "arriving less than 15 minutes late. Cancelled flights are excluded from arrival-delay statistics. "
            f"Airline and route comparisons require at least {MIN_FLIGHTS} flights.\n\n"
            + "\n\n".join(report_sections)
            + f"\n\n## Data coverage\nThe supplied data covers {coverage_start:%b %Y}–{coverage_end:%b %Y}. "
            "Weather-event interpretations are descriptive and not causal."
        )
        st.download_button(
            "Download report as Markdown",
            data=report,
            file_name="dfw_flight_performance_report.md",
            mime="text/markdown",
        )
        with st.expander("Read report summary"):
            st.markdown(report)

with tab_report:
    st.divider()
    st.subheader("Inferential analysis")
    st.caption(
        "Tests are run on the sidebar-filtered flights. Estimates describe associations, not proof of causation. "
        "Reported p-values are unadjusted; interpret them alongside effect sizes, confidence intervals and data limits."
    )
    if f.empty:
        st.info("Select flights in the sidebar to run the available tests.")
    else:
        inferential_operated = f[f["Cancelled"].eq(0)].copy()

        st.subheader("1. Does same-hour scheduled traffic increase taxi-out times and delays?")
        st.write(
            "Weighted regressions compare flight outcomes with the number of flights scheduled at DFW in the "
            "same date/hour, controlling for hour, calendar month and year. Standard errors are clustered by date."
        )

        delay_cells = (
            inferential_operated.dropna(subset=["DFWHour", "HourlyFlights", "ArrDelay"])
            .groupby(["FlightDate", "DFWHour"])
            .agg(
                ScheduledFlights=("HourlyFlights", "first"),
                Flights=("ArrDelay", "size"),
                MeanArrivalDelay=("ArrDelay", "mean"),
            )
            .reset_index()
        )
        delay_cells["Year"] = delay_cells["FlightDate"].dt.year
        delay_cells["Month"] = delay_cells["FlightDate"].dt.month

        def traffic_fit(cells: pd.DataFrame, outcome: str):
            if len(cells) < 30 or cells["FlightDate"].nunique() < 10:
                return None
            return smf.wls(
                f"{outcome} ~ ScheduledFlights + C(DFWHour) + C(Month) + C(Year)",
                data=cells,
                weights=cells["Flights"],
            ).fit(cov_type="cluster", cov_kwds={"groups": cells["FlightDate"]})

        traffic_results = []
        delay_fit = traffic_fit(delay_cells, "MeanArrivalDelay")
        if delay_fit is not None:
            coef = delay_fit.params["ScheduledFlights"] * 10
            ci = delay_fit.conf_int().loc["ScheduledFlights"] * 10
            traffic_results.append({
                "Outcome": "Mean arrival delay",
                "Change per 10 scheduled flights (min)": coef,
                "95% CI (min)": f"{ci.iloc[0]:.2f} to {ci.iloc[1]:.2f}",
                "p-value": delay_fit.pvalues["ScheduledFlights"],
            })
        else:
            st.info("Not enough date/hour cells to test arrival delay in this selection.")

        taxi_operated = inferential_operated[inferential_operated["Direction"].eq("Departure")]
        taxi_cells = (
            taxi_operated.dropna(subset=["DFWHour", "HourlyFlights", "TaxiOut"])
            .groupby(["FlightDate", "DFWHour"])
            .agg(
                ScheduledFlights=("HourlyFlights", "first"),
                Flights=("TaxiOut", "size"),
                MeanTaxiOut=("TaxiOut", "mean"),
            )
            .reset_index()
        )
        taxi_cells["Year"] = taxi_cells["FlightDate"].dt.year
        taxi_cells["Month"] = taxi_cells["FlightDate"].dt.month
        taxi_fit = traffic_fit(taxi_cells, "MeanTaxiOut")
        if taxi_fit is not None:
            coef = taxi_fit.params["ScheduledFlights"] * 10
            ci = taxi_fit.conf_int().loc["ScheduledFlights"] * 10
            traffic_results.append({
                "Outcome": "DFW departure taxi-out",
                "Change per 10 scheduled flights (min)": coef,
                "95% CI (min)": f"{ci.iloc[0]:.2f} to {ci.iloc[1]:.2f}",
                "p-value": taxi_fit.pvalues["ScheduledFlights"],
            })
        elif direction == "Arrival":
            st.info("Taxi-out at DFW is measured only for departures; no DFW departure records are selected.")
        else:
            st.info("Not enough date/hour cells to test DFW departure taxi-out in this selection.")

        if traffic_results:
            traffic_table = pd.DataFrame(traffic_results)
            traffic_table["Result"] = traffic_table["p-value"].map(
                lambda p: "Significant at 5%" if p < .05 else "Not significant at 5%"
            )
            st.dataframe(
                traffic_table.style.format({
                    "Change per 10 scheduled flights (min)": "{:+.2f}",
                    "p-value": "{:.3g}",
                }),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "A positive coefficient means higher same-hour traffic is associated with longer delays or taxi-out. "
                "Traffic counts cover all flights in the loaded DFW data, while outcome records follow the sidebar filters."
            )

        st.subheader("2. Did American’s on-time performance change after April 2026?")
        st.write(
            "An interrupted time-series regression tests for a level change in American’s daily 15+-minute "
            "late-arrival share at the April 1, 2026 cutoff. It controls for a linear time trend, calendar month "
            "and day of week, with seven-day HAC standard errors."
        )
        aa_operated = inferential_operated[
            inferential_operated["Reporting_Airline"].eq("AA")
        ].dropna(subset=["ArrDel15"])
        aa_daily = (
            aa_operated.groupby("FlightDate")
            .agg(LateShare=("ArrDel15", "mean"), Flights=("ArrDel15", "size"))
            .reset_index()
        )
        aa_daily["Month"] = aa_daily["FlightDate"].dt.month
        aa_daily["DayOfWeek"] = aa_daily["FlightDate"].dt.day_of_week
        aa_daily["TrendYears"] = (aa_daily["FlightDate"] - REDESIGN_DATE).dt.days / 365.25
        aa_daily["PostRedesign"] = aa_daily["FlightDate"].ge(REDESIGN_DATE).astype(int)
        aa_daily["PostTrend"] = aa_daily["TrendYears"] * aa_daily["PostRedesign"]
        pre_days = int((aa_daily["PostRedesign"] == 0).sum())
        post_days = int((aa_daily["PostRedesign"] == 1).sum())
        if pre_days >= 60 and post_days >= 30:
            redesign_fit = smf.wls(
                "LateShare ~ PostRedesign + TrendYears + PostTrend + C(Month) + C(DayOfWeek)",
                data=aa_daily,
                weights=aa_daily["Flights"],
            ).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
            change = redesign_fit.params["PostRedesign"] * 100
            ci = redesign_fit.conf_int().loc["PostRedesign"] * 100
            pvalue = redesign_fit.pvalues["PostRedesign"]
            st.metric(
                "Estimated on-time change at cutoff",
                f"{-change:+.2f} percentage points",
                help="Positive means improvement because the model's coefficient is for late arrivals.",
            )
            st.write(
                f"Late-arrival change: {change:+.2f} percentage points "
                f"(95% CI {ci.iloc[0]:+.2f} to {ci.iloc[1]:+.2f}); "
                f"p = {pvalue:.3g}. {'Statistically significant at 5%.' if pvalue < .05 else 'Not statistically significant at 5%.'}"
            )
            st.caption(
                f"Model uses {pre_days:,} pre-cutoff and {post_days:,} post-cutoff operating days. "
                "This tests a timing-associated change; the data does not record connection-bank counts, "
                "so it cannot isolate the 9-to-13-bank change from other events."
            )
        else:
            st.info(
                f"Insufficient American observations on both sides of April 1, 2026 "
                f"(found {pre_days:,} pre-cutoff and {post_days:,} post-cutoff days)."
            )

        st.subheader("3. Do late inbound flights predict late next departures on the same aircraft?")
        pair_rows = inferential_operated[
            inferential_operated["Direction"].eq("Departure")
            & inferential_operated["PrevLegDirection"].eq("Arrival")
        ].dropna(subset=["PrevLegDelay", "DepDelay", "Tail_Number", "DFWHour"])
        if len(pair_rows) >= 100:
            pair_rows = pair_rows.assign(
                PreviousInboundLate=pair_rows["PrevLegDelay"].ge(15).astype(int),
                NextDepartureLate=pair_rows["DepDelay"].ge(15).astype(int),
                Month=pair_rows["FlightDate"].dt.month,
            )
            pair_sample = pair_rows.sample(min(len(pair_rows), 100_000), random_state=42)
            propagation_fit = smf.glm(
                "NextDepartureLate ~ PreviousInboundLate + C(DFWHour) + C(Month) + C(Reporting_Airline)",
                data=pair_sample,
                family=sm.families.Binomial(),
            ).fit(cov_type="cluster", cov_kwds={"groups": pair_sample["Tail_Number"]})
            odds_ratio = float(np.exp(propagation_fit.params["PreviousInboundLate"]))
            ci = propagation_fit.conf_int().loc["PreviousInboundLate"].map(np.exp)
            pvalue = propagation_fit.pvalues["PreviousInboundLate"]
            st.write(
                f"After adjusting for scheduled DFW hour, month and airline, a late inbound was associated "
                f"with {odds_ratio:.2f}× the odds of a late next departure "
                f"(95% CI {ci.iloc[0]:.2f}–{ci.iloc[1]:.2f}; p = {pvalue:.3g}). "
                f"{'Statistically significant at 5%.' if pvalue < .05 else 'Not statistically significant at 5%.'}"
            )
            st.caption(
                f"{len(pair_rows):,} eligible same-aircraft inbound-to-departure pairs; "
                f"model fit on a reproducible sample of {len(pair_sample):,} pairs with standard errors clustered by aircraft."
            )
        else:
            st.info("Not enough same-aircraft inbound-to-departure pairs with observed delays to test propagation.")

        st.subheader("4. Is aircraft age associated with delay or cancellation?")
        st.info(
            "Not testable with these datasets: they include aircraft tail numbers but no aircraft manufacture year, "
            "build date or age field. Tail number alone is not enough to reliably determine age."
        )

        st.subheader("5. Do higher passenger load factors correspond to higher delays?")
        st.info(
            "Not testable with these datasets: they contain no passenger counts, seat capacity or load-factor field. "
            "A passenger/load-factor source would need to be joined by flight before this relationship could be tested."
        )

        st.divider()
        st.subheader("Predictive Analysis")
        st.caption(
            "Uses the sidebar filters where applicable. Forecasts are based only on the supplied history, "
            f"which currently ends in {max(files):%B %Y}; they are not guarantees."
        )

        report_bundle = load_model_bundle()
        if report_bundle is None:
            st.warning(
                "The saved flight-classification model is unavailable. Run `python scripts/train_models.py` "
                "to generate the models used for individual-flight and route predictions."
            )
        else:
            report_models, report_results, report_lookups = report_bundle
            report_model_results = report_results.get("models", {})
            report_model_keys = [
                key for key in delay_models.MODELS
                if key in report_models and key in report_model_results
            ]
            route_options = report_lookups["routes"].reset_index(drop=True)
            route_options = route_options[route_options["Reporting_Airline"].isin(pick_airlines)]
            if direction != "All":
                route_options = route_options[route_options["Direction"].eq(direction)]
            route_options = route_options.reset_index(drop=True)

            st.markdown("#### 1. Will a given DFW flight arrive 15 or more minutes late?")
            st.write(
                "Choose a recent airline/route profile and scheduled time for an individual-flight risk estimate. "
                "The model was evaluated on later held-out months; it estimates late-arrival probability, not certainty."
            )
            if not report_model_keys or route_options.empty:
                st.info("No trained classifier or matching recent routes are available for the selected filters.")
            else:
                best_model_key = max(
                    report_model_keys,
                    key=lambda key: report_model_results[key]["scores"]["ROC AUC"],
                )

                def report_route_label(index: int) -> str:
                    route = route_options.iloc[index]
                    return (
                        f"{airline_label(route['Reporting_Airline'])} — {route['Direction']} — "
                        f"{route['OtherAirport']} ({int(route['Flights']):,} recent flights)"
                    )

                with st.form("report_flight_risk_form"):
                    route_index = st.selectbox(
                        "Airline and route",
                        options=range(len(route_options)),
                        format_func=report_route_label,
                    )
                    prediction_date = st.date_input(
                        "Scheduled flight date",
                        value=pd.Timestamp.today().date(),
                        key="report_prediction_date",
                    )
                    prediction_route = route_options.iloc[route_index]
                    if prediction_route["Direction"] == "Departure":
                        scheduled_time = st.time_input(
                            "Scheduled departure time at DFW", value=time(12, 0)
                        )
                        dep_hour = dfw_hour = scheduled_time.hour
                    else:
                        origin_time, dfw_time = st.columns(2)
                        scheduled_origin_time = origin_time.time_input(
                            "Scheduled departure at origin", value=time(9, 0)
                        )
                        scheduled_dfw_arrival = dfw_time.time_input(
                            "Scheduled arrival at DFW", value=time(12, 0)
                        )
                        dep_hour = scheduled_origin_time.hour
                        dfw_hour = scheduled_dfw_arrival.hour
                    prediction_submitted = st.form_submit_button("Estimate flight risk")

                if prediction_submitted:
                    prediction_route = route_options.iloc[route_index]
                    prediction_row = {
                        "airline": prediction_route["Reporting_Airline"],
                        "direction": prediction_route["Direction"],
                        "airport": prediction_route["OtherAirport"],
                        "date": prediction_date,
                        "dep_hour": int(dep_hour),
                        "dfw_hour": int(dfw_hour),
                        "leg": 1,
                        "prev_delay": None,
                        "distance": prediction_route["Distance"],
                        "elapsed": prediction_route["CRSElapsedTime"],
                    }
                    prediction_features = delay_models.flight_rows(
                        [prediction_row], report_lookups
                    )
                    late_probability = float(
                        report_models[best_model_key].predict_proba(prediction_features)[0, 1]
                    )
                    model_threshold = float(report_model_results[best_model_key]["threshold"])
                    st.metric(
                        "Probability of arriving 15+ minutes late",
                        f"{late_probability:.1%}",
                    )
                    st.write(
                        f"Model: {delay_models.MODELS[best_model_key]} "
                        f"(held-out ROC AUC {report_model_results[best_model_key]['scores']['ROC AUC']:.3f}). "
                        f"At its validation-selected {model_threshold:.1%} threshold, "
                        f"the classification is {'likely late' if late_probability >= model_threshold else 'not classified as late'}."
                    )

                    st.markdown("#### 2. How many minutes late will a given flight arrive?")
                    st.caption(
                        "No trained delay-minutes regressor is included. This is a historical conditional-mean "
                        "baseline for the selected flight, not a model-based minutes-late prediction."
                    )
                    history = f[
                        f["Cancelled"].eq(0)
                        & f["Diverted"].eq(0)
                        & f["ArrDelay"].notna()
                    ]
                    route_match = (
                        history["Reporting_Airline"].eq(prediction_route["Reporting_Airline"])
                        & history["Direction"].eq(prediction_route["Direction"])
                        & history["OtherAirport"].eq(prediction_route["OtherAirport"])
                    )
                    month = pd.Timestamp(prediction_date).month
                    baseline_candidates = [
                        (
                            "Same airline, route, month and scheduled DFW hour",
                            route_match
                            & history["Month"].eq(month)
                            & history["DFWHour"].eq(dfw_hour),
                        ),
                        (
                            "Same airline, route and month",
                            route_match & history["Month"].eq(month),
                        ),
                        ("Same airline and route", route_match),
                        (
                            "Same airline, direction and month",
                            history["Reporting_Airline"].eq(prediction_route["Reporting_Airline"])
                            & history["Direction"].eq(prediction_route["Direction"])
                            & history["Month"].eq(month),
                        ),
                    ]
                    baseline = None
                    for baseline_label, mask in baseline_candidates:
                        sample = history.loc[mask, "ArrDelay"]
                        if len(sample) >= 30:
                            baseline = (baseline_label, sample)
                            break
                    if baseline is None and len(history) >= 30:
                        baseline = ("All selected operated flights", history["ArrDelay"])
                    if baseline is None:
                        st.info("Not enough historical arrival-delay observations for a minutes estimate.")
                    else:
                        baseline_label, sample = baseline
                        estimate = sample.mean()
                        st.metric(
                            "Historical mean arrival delay",
                            f"{estimate:+.1f} min",
                            help="Positive is late; negative is early.",
                        )
                        st.caption(
                            f"Estimate uses {len(sample):,} flights: {baseline_label}. "
                            "It is a group average, not a per-flight regression prediction."
                        )

            st.markdown("#### 3. Cancellation probability for American departures after 8:00 pm")
            aa_evening = f[
                f["Reporting_Airline"].eq("AA")
                & f["Direction"].eq("Departure")
                & f["DFWHour"].ge(20)
            ]
            if aa_evening.empty:
                st.info(
                    "No American DFW departures scheduled at or after 8:00 pm match the current filters."
                )
            else:
                aa_monthly = (
                    aa_evening.groupby("Month")
                    .agg(
                        Flights=("Cancelled", "size"),
                        Cancellations=("Cancelled", "sum"),
                    )
                    .reindex(range(1, 13))
                )
                aa_monthly = aa_monthly.dropna(subset=["Flights"]).reset_index()
                aa_monthly["MonthName"] = aa_monthly["Month"].map(
                    lambda value: pd.Timestamp(2000, int(value), 1).strftime("%b")
                )
                intervals = [
                    proportion_confint(int(row.Cancellations), int(row.Flights), method="wilson")
                    for row in aa_monthly.itertuples()
                ]
                aa_monthly["Cancellation probability"] = (
                    aa_monthly["Cancellations"] / aa_monthly["Flights"]
                )
                aa_monthly["95% lower"] = [interval[0] for interval in intervals]
                aa_monthly["95% upper"] = [interval[1] for interval in intervals]
                st.dataframe(
                    aa_monthly[[
                        "MonthName", "Flights", "Cancellation probability", "95% lower", "95% upper"
                    ]].rename(columns={"MonthName": "Month"})
                    .style.format({
                        "Flights": "{:,.0f}",
                        "Cancellation probability": "{:.1%}",
                        "95% lower": "{:.1%}",
                        "95% upper": "{:.1%}",
                    }),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Historical cancellation rates are pooled across selected years by calendar month; "
                    "intervals are Wilson 95% confidence intervals."
                )

            st.markdown("#### 4. Projected monthly DFW on-time arrival rate for 2027")
            arrival_history = f[
                f["Direction"].eq("Arrival")
                & f["Cancelled"].eq(0)
                & f["Diverted"].eq(0)
            ].dropna(subset=["ArrDel15"])
            if arrival_history.empty:
                st.info("No operated DFW arrival records are available in the selected filters.")
            else:
                yearly_monthly = (
                    arrival_history.groupby(["Year", "Month"])
                    .agg(
                        Flights=("ArrDel15", "size"),
                        OnTimeRate=("ArrDel15", lambda values: 1 - values.mean()),
                    )
                    .reset_index()
                )
                forecast_rows = []
                for month in range(1, 13):
                    observed = yearly_monthly.loc[
                        yearly_monthly["Month"].eq(month), "OnTimeRate"
                    ]
                    n_years = len(observed)
                    if n_years < 5:
                        continue
                    mean_rate = observed.mean()
                    std_rate = observed.std(ddof=1)
                    margin = 1.96 * std_rate * np.sqrt(1 + 1 / n_years)
                    forecast_rows.append({
                        "Month": pd.Timestamp(2000, month, 1).strftime("%b"),
                        "Projected on-time rate": mean_rate,
                        "95% lower": max(0.0, mean_rate - margin),
                        "95% upper": min(1.0, mean_rate + margin),
                        "Historical years": n_years,
                    })
                if forecast_rows:
                    forecast = pd.DataFrame(forecast_rows)
                    st.plotly_chart(
                        px.line(
                            forecast,
                            x="Month",
                            y="Projected on-time rate",
                            error_y=forecast["95% upper"] - forecast["Projected on-time rate"],
                            error_y_minus=forecast["Projected on-time rate"] - forecast["95% lower"],
                            markers=True,
                            title="2027 monthly on-time projection (seasonal historical baseline)",
                        ).update_yaxes(tickformat=".0%"),
                        width="stretch",
                    )
                    st.dataframe(
                        forecast.style.format({
                            "Projected on-time rate": "{:.1%}",
                            "95% lower": "{:.1%}",
                            "95% upper": "{:.1%}",
                        }),
                        hide_index=True,
                        width="stretch",
                    )
                    st.caption(
                        "Each forecast is the mean of historical on-time rates for that calendar month. "
                        "Intervals reflect year-to-year variation and do not account for future schedule, "
                        "weather, capacity or policy changes; this is a seasonal baseline, not a trend extrapolation."
                    )
                else:
                    st.info("At least five historical observations per calendar month are needed for a projection.")

            st.markdown("#### 5. Route reliability tiers for 2026–2027")
            if not report_model_keys or route_options.empty:
                st.info("Route tiers require a saved classifier and recent route profiles for the selected filters.")
            else:
                tier_rows = []
                tier_model = report_models[best_model_key]
                for route in route_options.itertuples(index=False):
                    future_rows = []
                    for month in range(1, 13):
                        future_rows.append({
                            "airline": route.Reporting_Airline,
                            "direction": route.Direction,
                            "airport": route.OtherAirport,
                            "date": pd.Timestamp(2027, month, 15),
                            "dep_hour": 12 if route.Direction == "Departure" else 9,
                            "dfw_hour": 12,
                            "leg": 1,
                            "prev_delay": None,
                            "distance": route.Distance,
                            "elapsed": route.CRSElapsedTime,
                        })
                    future_features = delay_models.flight_rows(future_rows, report_lookups)
                    late_rate = float(tier_model.predict_proba(future_features)[:, 1].mean())
                    tier = (
                        "High" if late_rate < .10 else
                        "Moderate" if late_rate < .20 else
                        "Low" if late_rate < .30 else
                        "Poor"
                    )
                    tier_rows.append({
                        "Reporting_Airline": route.Reporting_Airline,
                        "Direction": route.Direction,
                        "OtherAirport": route.OtherAirport,
                        "Predicted 2027 late-arrival rate": late_rate,
                        "Reliability tier": tier,
                    })
                tiers = pd.DataFrame(tier_rows)
                actual_2026 = f[
                    f["Year"].eq(2026)
                    & f["Cancelled"].eq(0)
                    & f["Diverted"].eq(0)
                ].groupby(
                    ["Reporting_Airline", "Direction", "OtherAirport"]
                ).agg(
                    Flights2026=("ArrDel15", "size"),
                    LateRate2026=("ArrDel15", "mean"),
                ).reset_index()
                tiers = tiers.merge(
                    actual_2026,
                    on=["Reporting_Airline", "Direction", "OtherAirport"],
                    how="left",
                )
                tiers["Route"] = tiers.apply(
                    lambda row: (
                        f"{airline_label(row['Reporting_Airline'])} — {row['Direction']} — "
                        f"{row['OtherAirport']}"
                    ),
                    axis=1,
                )
                st.dataframe(
                    tiers[[
                        "Route", "Flights2026", "LateRate2026",
                        "Predicted 2027 late-arrival rate", "Reliability tier",
                    ]].rename(columns={
                        "Flights2026": "2026 flights",
                        "LateRate2026": "2026 observed late rate",
                    }).sort_values("Predicted 2027 late-arrival rate")
                    .style.format({
                        "2026 flights": "{:,.0f}",
                        "2026 observed late rate": "{:.1%}",
                        "Predicted 2027 late-arrival rate": "{:.1%}",
                    }),
                    hide_index=True,
                    width="stretch",
                )
                st.caption(
                    "Tiers use mean predicted late-arrival risk across 12 representative 2027 dates: "
                    "High <10%, Moderate 10–<20%, Low 20–<30%, Poor ≥30%. Forecast inputs use recent route "
                    "profiles, noon DFW schedule, first aircraft leg and no known prior-leg delay. "
                    "2026 observed rates are included where available; 2027 outcomes are not yet in the data."
                )