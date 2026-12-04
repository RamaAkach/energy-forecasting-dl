"""Experiment runner. python exp.py NAME key=value ...  -> trains on 2023-24, early-stops on 2025, prints scores."""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, keras, tensorflow as tf
from keras import layers
import lab

CFG = dict(name="base", seed=1, units=64, conv=32, cell="GRU", epochs=40, patience=5, batch=256, lr=1e-3,
           solar="hrrr", lags=1, skip=1, aug_runs=1, dec_layers=1, dropout=0.0, train_end="2025-01-01",
           valid_end="2026-01-01", q="0.1,0.5,0.9", past_wx=0, save="", wx="hrrr", threads=2, anchor=0, fs=1, air=0)
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    CFG[k] = type(CFG[k])(v) if not isinstance(CFG[k], str) else v
tf.config.threading.set_intra_op_parallelism_threads(CFG["threads"]); tf.config.threading.set_inter_op_parallelism_threads(1)
Q = np.array([float(x) for x in CFG["q"].split(",")], dtype="float32")

df, hr = lab.load_all()
cache = lab.S + "cache_%d.npz"
def get(off):
    f = cache % off
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True); d = {k: z[k] for k in z.files}; d["T"] = pd.DatetimeIndex(d["T"], tz="UTC"); return d
    d = lab.build(df, hr, run_offset=off)
    np.savez(f, **{k: (v.values.astype("datetime64[ns]") if k == "T" else v) for k, v in d.items()})
    return d
d0 = get(0)
d1 = get(1) if CFG["aug_runs"] else None
if CFG["wx"] == "obs":      # ORACLE diagnostic: the weather that actually happened (solar stays HRRR)
    for d in [d0, d1]:
        if d is None: continue
        tgt = pd.DatetimeIndex((d["T"].tz_convert(None).values[:, None] + (np.arange(1, 25) * np.timedelta64(1, "h"))[None, :]).ravel(), tz="UTC")
        d["fw"][:, :, :5] = df[lab.WX[:5]].reindex(tgt).values.reshape(-1, 24, 5)

def solar_proxy(T, cloud):
    """the cloud function's solar_proxy: clear-sky sunlight x (1 - 0.75 cloud^3.4), per target hour"""
    tgt = pd.DatetimeIndex((T.tz_convert(None).values[:, None] + (np.arange(1, 25) * np.timedelta64(1, "h"))[None, :]).ravel(), tz="UTC")
    hour = tgt.hour.values + tgt.minute.values / 60
    g = 2 * np.pi / 365 * (tgt.day_of_year.values - 1 + (hour - 12) / 24)
    decl = 0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g) - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g)
    eqt = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g) - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    ha = np.radians((hour * 60 + eqt + 4 * -72.6832) / 4 - 180); lat = np.radians(41.9389)
    cz = np.clip(np.sin(lat)*np.sin(decl) + np.cos(lat)*np.cos(decl)*np.cos(ha), 0, None)
    clear = 1098 * cz * np.exp(-0.057 / np.maximum(cz, 1e-3)) * (cz > 0)
    return (clear * (1 - 0.75 * np.clip(cloud.ravel() / 100, 0, 1) ** 3.4)).reshape(-1, 24)
for d in [d0, d1]:
    if d is not None: d["hsolar"] = d["fw"][:, :, 5].copy()     # HRRR's own sunlight, kept for the problem-case metric
if CFG["solar"] == "proxy":
    for d in [d0, d1]:
        if d is not None: d["fw"][:, :, 5] = solar_proxy(d["T"], d["fw"][:, :, 4])
elif CFG["solar"] == "both":
    for d in [d0, d1]:
        if d is not None: d["fw"] = np.concatenate([d["fw"], solar_proxy(d["T"], d["fw"][:, :, 4])[:, :, None]], -1)
train_end = pd.Timestamp(CFG["train_end"], tz="UTC"); valid_end = pd.Timestamp(CFG["valid_end"], tz="UTC")
tr_hours = df.index < train_end
LM, LS = float(df.loc[tr_hours, "load_mw"].mean()), float(df.loc[tr_hours, "load_mw"].std())
wxcols = lab.WX + (["solar_proxy"] if CFG["solar"] == "both" else [])
nw = len(wxcols)
trmask0 = (d0["T"] + pd.Timedelta(hours=24)) < train_end
WM = d0["fw"][trmask0][:, :, :nw].reshape(-1, nw).mean(0); WS = d0["fw"][trmask0][:, :, :nw].reshape(-1, nw).std(0)


AIR = pd.read_csv(lab.S + "data/airports_hourly.csv", parse_dates=["hour_utc"]).set_index("hour_utc")


def feats(d):
    p = (d["past"] - LM) / LS
    j24 = np.r_[144 + np.arange(1, 24), 144]
    j168 = np.arange(1, 25)
    if CFG["fs"] == 2:     # v2: past day-off flag; Black Friday is a holiday; day-off flags for the two anchors
        pc = d["past_cal2"]; off = np.maximum(pc[:, :, 6], pc[:, :, 7])
        past = np.concatenate([p[:, :, None], pc[:, :, :4], off[:, :, None]], -1).astype("float32")
        parts = [(d["fw"][:, :, :nw] - WM) / WS, d["fut_cal2"], p[:, j24][:, :, None], p[:, j168][:, :, None],
                 np.repeat(p[:, -1:, None], 24, 1), off[:, j24][:, :, None], off[:, j168][:, :, None]]
        return past, np.concatenate(parts, -1).astype("float32"), ((d["y"] - LM) / LS).astype("float32")
    past = np.concatenate([p[:, :, None], d["past_cal"][:, :, :4]], -1).astype("float32")   # load, hour, dow
    fw = (d["fw"][:, :, :nw] - WM) / WS
    parts = [fw, d["fut_cal"]]
    if CFG["lags"]:
        parts += [p[:, j24][:, :, None], p[:, j168][:, :, None], np.repeat(p[:, -1:, None], 24, 1)]
    if CFG["air"]:
        # airport "forecasts" = what happened at the airports + the error HRRR made at Bradley for that hour and run
        # (correlated, realistic forecast error). Missing -> Bradley's own forecast (the 5512 fallback).
        tgt = pd.DatetimeIndex((d["T"].tz_convert(None).values[:, None] + (np.arange(1, 25) * np.timedelta64(1, "h"))[None, :]).ravel(), tz="UTC")
        ob = AIR.reindex(tgt); bt = df["temp_f"].reindex(tgt).values.reshape(-1, 24); bd = df["dewpoint_f"].reindex(tgt).values.reshape(-1, 24)
        et = d["fw"][:, :, 0] - bt; ed = d["fw"][:, :, 1] - bd
        cols = []
        for c, e, fb in [("ct_temp", et, 0), ("ct_dew", ed, 1), ("jfk_temp", et, 0), ("bos_temp", et, 0)]:
            v = ob[c].values.reshape(-1, 24) + e
            v = np.where(np.isnan(v), d["fw"][:, :, fb], v)
            cols.append(((v - WM[fb]) / WS[fb])[:, :, None])
        parts += cols
    fut = np.concatenate(parts, -1).astype("float32")
    return past, fut, ((d["y"] - LM) / LS).astype("float32")


def split(d, lo, hi):
    T = d["T"]; m = (T >= lo) & ((T + pd.Timedelta(hours=24)) < hi)
    return {k: (v[m] if k != "T" else v[m]) for k, v in d.items()}

lo0 = pd.Timestamp("2000-01-01", tz="UTC")
tr = split(d0, lo0, train_end); va = split(d0, train_end, valid_end); te = split(d0, valid_end, pd.Timestamp("2030-01-01", tz="UTC"))
Xp, Xf, Y = feats(tr)
if CFG["aug_runs"]:
    tr1 = split(d1, lo0, train_end); a, b, c = feats(tr1)
    Xp, Xf, Y = np.concatenate([Xp, a]), np.concatenate([Xf, b]), np.concatenate([Y, c])
Vp, Vf, VY = feats(va)


def pinball(y_true, y_pred):
    e = keras.ops.expand_dims(y_true, -1) - y_pred
    return keras.ops.mean(keras.ops.maximum(Q * e, (Q - 1) * e))


def build_model(seed):
    keras.utils.set_random_seed(seed)
    Cell = layers.GRU if CFG["cell"] == "GRU" else layers.LSTM
    pin = keras.Input((Xp.shape[1], Xp.shape[2]), name="past")
    fin = keras.Input((Xf.shape[1], Xf.shape[2]), name="future")
    x = pin
    if CFG["conv"]:
        x = layers.Conv1D(CFG["conv"], 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling1D(2)(x)
    h = Cell(CFG["units"], dropout=CFG["dropout"])(x)
    z = layers.Concatenate()([fin, layers.RepeatVector(Xf.shape[1])(h)])
    for _ in range(CFG["dec_layers"]):
        z = Cell(CFG["units"], return_sequences=True, dropout=CFG["dropout"])(z)
    z = layers.TimeDistributed(layers.Dense(32, activation="relu"))(z)
    out = layers.TimeDistributed(layers.Dense(len(Q)))(z)
    if CFG["skip"] == 1:
        out = layers.Add()([out, layers.TimeDistributed(layers.Dense(len(Q)))(fin)])
    elif CFG["skip"] == 2:      # residual: frozen selector copies the lag column (yesterday / 2 days for lead 24) to all quantiles
        col = Xf.shape[2] - 3 + CFG["anchor"]
        sel = layers.Dense(len(Q), use_bias=False, trainable=False, name="anchor")
        anc = sel(fin)
        kern = np.zeros((Xf.shape[2], len(Q)), dtype="float32"); kern[col, :] = 1.0
        sel.set_weights([kern])
        out = layers.Add()([out, anc])
    m = keras.Model([pin, fin], out)
    m.compile(optimizer=keras.optimizers.Adam(CFG["lr"]), loss=pinball)
    return m


def scores(m, d, widen=1.0, tag=""):
    p, f, _ = feats(d)
    pr = np.sort(m.predict([p, f], verbose=0, batch_size=1024) * LS + LM, -1)
    lo, mid, hi = pr[..., 0], pr[..., len(Q) // 2], pr[..., -1]
    lo, hi = mid - widen * (mid - lo), mid + widen * (hi - mid)
    a = d["y"]; base = np.abs(lab.persistence(d, df) - a)
    c = lab.crps(a, lo, mid, hi)
    return dict(tag=tag, mae=round(float(np.abs(a - mid).mean()), 1), crps=round(float(c.mean()), 1),
                inside=round(float(((a >= lo) & (a <= hi)).mean() * 100), 1), skill=round(lab.skill(c, base), 3),
                mae_skill=round(lab.skill(np.abs(a - mid), base), 3)), (lo, mid, hi)


t0 = time.time()
m = build_model(CFG["seed"])
es = keras.callbacks.EarlyStopping(patience=CFG["patience"], restore_best_weights=True)
hist = m.fit([Xp, Xf], Y, validation_data=([Vp, Vf], VY), epochs=CFG["epochs"], batch_size=CFG["batch"],
             callbacks=[es], verbose=0, shuffle=True)
ep = int(np.argmin(hist.history["val_loss"]) + 1)
# calibrate widen on validation
best = None
for w in np.arange(0.8, 2.01, 0.05):
    s, _ = scores(m, va, w)
    if s["inside"] >= 80 and (best is None or s["crps"] < best[1]["crps"]):
        best = (round(float(w), 2), s)
w = best[0] if best else 2.0
sv, _ = scores(m, va, 1.0, "valid w1")
svw, _ = scores(m, va, w, f"valid w{w}")
st, _ = scores(m, te, w, f"test w{w}")
# Nov15-Dec15 season of 2025 (validation) only
nd = split(va, pd.Timestamp("2025-11-15", tz="UTC"), pd.Timestamp("2025-12-16", tz="UTC"))
sn, _ = scores(m, nd, w, "valid Nov15-Dec15")
def blocks(d, w, tag):
    s, (lo, mid, hi) = scores(m, d, w, tag)
    a = d["y"]; base = np.abs(lab.persistence(d, df) - a)
    s["mae_blk"] = [round(float(np.abs(a - mid)[:, i:i + 6].mean())) for i in (0, 6, 12, 18)]
    s["base_blk"] = [round(float(np.nanmean(base[:, i:i + 6]))) for i in (0, 6, 12, 18)]
    return s
tgt_dow = (va["T"] + pd.Timedelta(hours=12)).tz_convert("America/New_York").dayofweek
calm = {k: (v[(tgt_dow >= 1) & (tgt_dow <= 4)]) for k, v in va.items()}
def problem_case(d, w):
    """far-ahead hours (13-24 h) that were overcast (observed cloud >= 90%) but HRRR forecast sun (> 150 W/m2)"""
    s_, (lo, mid, hi) = scores(m, d, w, "")
    tgt = pd.DatetimeIndex((d["T"].tz_convert(None).values[:, None] + (np.arange(1, 25) * np.timedelta64(1, "h"))[None, :]).ravel(), tz="UTC")
    cloud = df["cloud_cover_pct"].reindex(tgt).values.reshape(-1, 24)
    mk = np.zeros_like(d["y"], bool); mk[:, 12:] = True; mk &= (cloud >= 90) & (d["hsolar"] > 150)
    a = d["y"]; c = lab.crps(a, lo, mid, hi)
    return dict(tag="problem case", hours=int(mk.sum()), crps=round(float(c[mk].mean()), 1), mae=round(float(np.abs(a - mid)[mk].mean()), 1))
res = dict(cfg=CFG, epochs=ep, secs=round(time.time() - t0), params=m.count_params(), rows=[sv, svw, sn, st, blocks(va, w, "valid blocks"), blocks(calm, w, "valid Tue-Fri"),
            blocks(split(d0, pd.Timestamp("2026-08-15", tz="UTC"), pd.Timestamp("2026-10-17", tz="UTC")), w, "recent Aug15-Oct15 2026"),
            blocks(split(va, pd.Timestamp("2025-11-30T05:00", tz="UTC"), pd.Timestamp("2025-12-06T05:00", tz="UTC")), w, "post-Thanksgiving Mon-Fri 2025"),
            problem_case(va, w), problem_case(te, w)])
print(json.dumps(res))
with open(lab.S + "results.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
if CFG["save"]:
    m.save(lab.S + CFG["save"] + ".keras")
    json.dump(dict(LM=LM, LS=LS, WM=WM.tolist(), WS=WS.tolist(), widen=w, cfg=CFG), open(lab.S + CFG["save"] + ".json", "w"))
