"""DFW Flight Explorer — Streamlit app.

Tabs: Explore (overview), Feature Lab (which features relate to delays),
Predict (estimate a flight's late-arrival risk) and Models (compare trained models).
From the project root, activate `.venv` and run:  streamlit run app/app.py
"""
import os
import re
import sys
from datetime import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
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
preset = st.sidebar.selectbox("Quick range", list(presets), help="Pick a preset, then fine-tune the dates below.")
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
tab_explore, tab_lab, tab_predict, tab_models = st.tabs(["Explore", "Feature Lab", "Predict", "Models"])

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