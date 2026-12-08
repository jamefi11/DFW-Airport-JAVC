"""Load the monthly DFW Parquet files and build the engineered features.

Shared by the Streamlit app, the training script and the notebooks, so every
place computes the features the same way.
"""
import os
import re
from pathlib import Path

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DFW_DATA_DIR", PROJECT_ROOT / "data" / "processed" / "dfw"))
MODELS_DIR = Path(os.environ.get("DFW_MODELS_DIR", PROJECT_ROOT / "models"))
REDESIGN_DATE = pd.Timestamp(2026, 4, 1)  # American's DFW schedule redesign (April 2026; day approximate)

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


def file_month(name: str) -> pd.Timestamp | None:
    """'..._2024_7.parquet' -> Timestamp('2024-07-01'); None if the name has no year_month."""
    m = re.search(r"_(\d{4})_(\d{1,2})\.parquet$", name)
    return pd.Timestamp(int(m.group(1)), int(m.group(2)), 1) if m else None


def list_files(data_dir: Path = DATA_DIR) -> dict[pd.Timestamp, str]:
    """Monthly files keyed by the first day of their month, oldest first."""
    found = {file_month(p.name): p.name for p in Path(data_dir).glob("*.parquet")}
    return dict(sorted((k, v) for k, v in found.items() if k is not None))


def hhmm(s: pd.Series) -> pd.Series:
    """Scheduled times like '0905', 905 or 905.0 -> 905 as a number."""
    return pd.to_numeric(s.astype(str).str.replace(r"\.0$", "", regex=True), errors="coerce")


def near_holiday(dates: pd.Series) -> pd.Series:
    """True when a date is within 3 days of a U.S. federal holiday."""
    dates = pd.to_datetime(dates)
    hol = USFederalHolidayCalendar().holidays(dates.min() - pd.Timedelta(days=3), dates.max() + pd.Timedelta(days=3))
    near = {h + pd.Timedelta(days=k) for h in hol for k in range(-3, 4)}
    return dates.isin(near)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add readable columns and the engineered features to raw BTS rows."""
    df = df.copy()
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
    df["HolidayWindow"] = near_holiday(df["FlightDate"])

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


def load_months(files, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Read the given monthly files and build the features."""
    df = pd.concat((pd.read_parquet(Path(data_dir) / f) for f in files), ignore_index=True)
    return add_features(df)


def load_range(start: str, end: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load all months from start to end, e.g. load_range('2023-01', '2026-09')."""
    lo, hi = pd.Period(start, "M"), pd.Period(end, "M")
    files = [n for m, n in list_files(data_dir).items() if lo <= m.to_period("M") <= hi]
    if not files:
        raise FileNotFoundError(f"No monthly files between {start} and {end} in {data_dir}")
    return load_months(files, data_dir)
