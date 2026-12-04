import os; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import json, numpy as np, pandas as pd, keras, lab
df, hr = lab.load_all()
m = keras.models.load_model("ens_tr24/model.keras", compile=False); c = json.load(open("ens_tr24/model_card.json"))
LM, LS = c["load_mean"], c["load_std"]; WM = np.array([c["weather_mean"][k] for k in lab.WX]); WS = np.array([c["weather_std"][k] for k in lab.WX])
def feats(d):
    p = (d["past"] - LM) / LS; j24 = np.r_[144 + np.arange(1, 24), 144]
    return [np.concatenate([p[:, :, None], d["past_cal"][:, :, :4]], -1).astype("float32"),
            np.concatenate([(d["fw"] - WM) / WS, d["fut_cal"], p[:, j24][:, :, None], p[:, 1:25][:, :, None], np.repeat(p[:, -1:, None], 24, 1)], -1).astype("float32")]
U = lambda s: pd.Timestamp(s, tz="UTC")
runs = []
for off in (0, 1, 2):
    d = lab.build(df, hr, run_offset=off)
    msk = (d["T"] >= U("2025-01-01")) & ((d["T"] + pd.Timedelta(hours=24)) < U("2026-01-01"))
    runs.append({k: v[msk] for k, v in d.items()})
common = runs[0]["T"].intersection(runs[1]["T"]).intersection(runs[2]["T"])
runs = [{k: v[np.isin(r["T"], common)] for k, v in r.items()} for r in runs]
y = runs[0]["y"]; base = np.abs(lab.persistence(runs[0], df) - y)
preds = [np.sort(m.predict(feats(r), verbose=0, batch_size=2048) * LS + LM, -1) for r in runs]
# overcast hours: OBSERVED cloud cover >= 90% at the target hour (what this week looked like)
tgt = pd.DatetimeIndex((runs[0]["T"].tz_convert(None).values[:, None] + (np.arange(1, 25) * np.timedelta64(1, "h"))[None, :]).ravel(), tz="UTC")
cloud = df["cloud_cover_pct"].reindex(tgt).values.reshape(-1, 24)
sunerr = runs[0]["fw"][:, :, 5]   # HRRR solar forecast (newest run)
far = np.zeros_like(y, bool); far[:, 12:] = True
masks = {"all hours, all leads": np.ones_like(y, bool), "far ahead (13-24 h)": far,
         "far ahead, overcast": far & (cloud >= 90),
         "far ahead, overcast but HRRR said sunny (>150 W/m2)": far & (cloud >= 90) & (sunerr > 150)}
def crps(lo, mid, hi, w):
    l, h = mid - w * (mid - lo), mid + w * (hi - mid)
    return (0.5 * np.abs(y - mid) + 0.1 * (h - l) + np.clip(l - y, 0, None) + np.clip(y - h, 0, None)) / 1.5, (y >= l) & (y <= h), mid
p0 = preds[0]; single = crps(p0[..., 0], p0[..., 1], p0[..., 2], 1.1)
pile = np.concatenate(preds, -1); q = np.quantile(pile, [0.1, 0.5, 0.9], axis=-1, method="hazen")
pooled = crps(q[0], q[1], q[2], 1.2)
single145 = crps(p0[..., 0], p0[..., 1], p0[..., 2], 1.45)
for W in (1.0, 1.1, 1.2):
    pz = crps(q[0], q[1], q[2], W); print("pooled widen", W, "all", round(pz[0].mean(),1), "inside", round(pz[1].mean()*100), "| far ahead", round(pz[0][far].mean(),1))
for name, mk in list(masks.items())[:0]:
    print(f"{name:52s} hours {mk.sum():6d}")
    for lab_, (s, ins, mid) in [("single run, widen 1.1 (before Fri)", single), ("single run, widen 1.45", single145), ("pooled 3 runs, widen 1.2 (now)", pooled)]:
        print(f"     {lab_:36s} CRPS {s[mk].mean():6.1f} | miss {np.abs(y-mid)[mk].mean():6.1f} | inside {ins[mk].mean()*100:4.0f}%")
