"""Research pipeline: production-faithful samples (HRRR as issued, ~7h availability lag), CRPS scoring."""
import numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

D = "/home/user/drdave-teaching/opim5512-notebooks/Module4/data/"
S = "/tmp/claude-0/-home-user/3879b7a7-1d52-5efb-b555-f15da83959a5/scratchpad/"
WX = ["temp_f", "dewpoint_f", "rel_humidity_pct", "wind_speed_mph", "cloud_cover_pct", "solar_wm2"]
HOLIDAYS = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
THANKS = [d for d in HOLIDAYS if d.month == 11 and d.day >= 22 and d.dayofweek == 3]
HOLIDAYS2 = HOLIDAYS.append(pd.DatetimeIndex([d + pd.Timedelta(days=1) for d in THANKS])).sort_values()   # + Black Friday
LB, H = 168, 24


def calendar_features(hours_utc, holidays=None):
    local = pd.DatetimeIndex(hours_utc).tz_convert("America/New_York")
    out = pd.DataFrame(index=pd.DatetimeIndex(hours_utc))
    out["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * local.dayofweek / 7)
    out["dow_cos"] = np.cos(2 * np.pi * local.dayofweek / 7)
    out["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    out["is_weekend"] = (local.dayofweek >= 5).astype(float)
    out["is_holiday"] = local.tz_localize(None).normalize().isin(HOLIDAYS if holidays is None else holidays).astype(float)
    return out


def load_all():
    df = pd.read_csv(S + "data/hist.csv", parse_dates=["hour_utc"]).set_index("hour_utc").sort_index()
    df = df.reindex(pd.date_range(df.index.min(), df.index.max(), freq="h"))
    hr = pd.read_csv(D + "bdl_hrrr_asissued_2023_2026.csv.gz", parse_dates=["init_utc", "hour_utc"])
    return df, hr


def build(df, hr, lag_hours=7, run_offset=0):
    """Every issue hour T: past 168h load, next 24h HRRR weather from the newest run with init <= T - lag
    (run_offset=1 -> the run before that), calendar, and y. Returns dict of arrays (unscaled)."""
    hours = df.index
    load = df["load_mw"].values.astype("float64")
    n = len(hours)
    inits = np.array(sorted(hr["init_utc"].dt.tz_convert(None).unique())).astype("datetime64[ns]")
    init_idx = {pd.Timestamp(t).tz_localize("UTC"): i for i, t in enumerate(inits)}
    W = np.full((len(inits), 49, len(WX)), np.nan)
    ii = hr["init_utc"].map(init_idx).values
    W[ii, hr["lead_hours"].values] = hr[WX].values
    cal = calendar_features(hours).values.astype("float32")
    cal2 = calendar_features(hours, HOLIDAYS2).values.astype("float32")
    pos = {t: i for i, t in enumerate(hours)}
    T_idx = np.arange(LB, n - H)          # issue hour index
    T = hours[T_idx]
    # newest available run
    avail = T - pd.Timedelta(hours=lag_hours)
    k = np.searchsorted(inits, avail.tz_convert(None).values.astype("datetime64[ns]"), side="right") - 1 - run_offset
    ok = k >= 0
    T_idx, T, k = T_idx[ok], T[ok], k[ok]
    lead0 = ((T.tz_convert(None).values.astype("datetime64[ns]") - inits[k]) / np.timedelta64(1, "h")).astype(int) + 1   # lead of T+1
    leads = lead0[:, None] + np.arange(H)[None, :]
    ok = leads[:, -1] <= 48
    T_idx, T, k, leads = T_idx[ok], T[ok], k[ok], leads[ok]
    fw = W[k[:, None], leads]                                             # (N,24,6)
    past = np.stack([load[T_idx - LB + j] for j in range(LB)], 1)         # T-168..T-1
    fut_i = T_idx[:, None] + 1 + np.arange(H)[None, :]
    y = load[fut_i]
    past_cal = cal[T_idx[:, None] - LB + np.arange(LB)[None, :]]
    fut_cal = cal[fut_i]
    good = ~(np.isnan(past).any(1) | np.isnan(y).any(1) | np.isnan(fw).any((1, 2)))
    past_cal2 = cal2[T_idx[:, None] - LB + np.arange(LB)[None, :]]
    fut_cal2 = cal2[fut_i]
    out = dict(T=T[good], past=past[good], y=y[good], fw=fw[good], past_cal=past_cal[good], fut_cal=fut_cal[good],
               past_cal2=past_cal2[good], fut_cal2=fut_cal2[good],
               lead=leads[good])
    return out


def crps(a, lo, mid, hi):
    w = hi - lo
    out = np.clip(lo - a, 0, None) + np.clip(a - hi, 0, None)
    return (0.5 * np.abs(a - mid) + 0.1 * w + out) / 1.5


def skill(scores, base):
    s = [1 - np.nanmean(scores[:, a:b]) / np.nanmean(base[:, a:b]) for a, b in [(0, 6), (6, 12), (12, 18), (18, 24)]]
    return float(np.mean(s))


def persistence(d, df):
    """same hour yesterday for each target hour (hour T itself for lead 24, like the leaderboard)"""
    load = df["load_mw"]
    tgt = d["T"].values[:, None] + (np.arange(1, H + 1) * np.timedelta64(1, "h"))[None, :]
    return load.reindex(pd.DatetimeIndex(tgt.ravel(), tz="UTC") - pd.Timedelta(hours=24)).values.reshape(-1, H)
