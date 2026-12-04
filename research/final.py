"""Train the production ensemble: K GRU encoder-decoders on every hour through the end of the data, fixed epochs,
averaged inside ONE keras.Model. Writes OUT/model.keras + OUT/model_card.json.
python final.py out=DIR members=5 epochs=14 units=128 widen=1.3 train_end=2030-01-01"""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, keras, tensorflow as tf
from keras import layers
import lab

CFG = dict(out="final", members=5, epochs=14, units=128, conv=32, batch=256, lr=1e-3, widen=1.3, skip=1,
           train_end="2030-01-01", threads=4, seed0=100, test_mae=0.0, note="")
for a in sys.argv[1:]:
    k, v = a.split("=", 1)
    CFG[k] = type(CFG[k])(v) if not isinstance(CFG[k], str) else v
tf.config.threading.set_intra_op_parallelism_threads(CFG["threads"])
Q = [0.1, 0.5, 0.9]
QA = np.array(Q, dtype="float32")
OUT = lab.S + CFG["out"] + "/"
os.makedirs(OUT, exist_ok=True)

df, hr = lab.load_all()
train_end = pd.Timestamp(CFG["train_end"], tz="UTC")
parts = [lab.build(df, hr, run_offset=0), lab.build(df, hr, run_offset=1)]
tr_hours = df.index < train_end
LM, LS = float(df.loc[tr_hours, "load_mw"].mean()), float(df.loc[tr_hours, "load_mw"].std())
WXC = lab.WX
m0 = (parts[0]["T"] + pd.Timedelta(hours=24)) < train_end
flat = parts[0]["fw"][m0].reshape(-1, len(WXC))
WM, WS = flat.mean(0), flat.std(0)
card = {"model_type": "keras_gru_ensemble", "feature_set": "rama_v1", "lookback_hours": 168, "horizon_hours": 24,
        "weather_columns": WXC, "load_mean": LM, "load_std": LS,
        "weather_mean": {c: float(WM[i]) for i, c in enumerate(WXC)},
        "weather_std": {c: float(WS[i]) for i, c in enumerate(WXC)}}


def feats(d):
    """Same numbers as make_inputs_rama_v1 in the cloud function, for every sample at once."""
    p = (d["past"] - LM) / LS
    past = np.concatenate([p[:, :, None], d["past_cal"][:, :, :4]], -1)
    fw = (d["fw"] - WM) / WS
    j24 = np.r_[144 + np.arange(1, 24), 144]
    fut = np.concatenate([fw, d["fut_cal"], p[:, j24][:, :, None], p[:, np.arange(1, 25)][:, :, None],
                          np.repeat(p[:, -1:, None], 24, 1)], -1)
    return past.astype("float32"), fut.astype("float32"), ((d["y"] - LM) / LS).astype("float32")


Xp, Xf, Y = [], [], []
for d in parts:
    m = (d["T"] + pd.Timedelta(hours=24)) < train_end
    a, b, c = feats({k: v[m] for k, v in d.items()})
    Xp.append(a); Xf.append(b); Y.append(c)
Xp, Xf, Y = np.concatenate(Xp), np.concatenate(Xf), np.concatenate(Y)
print("training samples", Xp.shape, Xf.shape, Y.shape, flush=True)


def pinball(y_true, y_pred):
    e = keras.ops.expand_dims(y_true, -1) - y_pred
    return keras.ops.mean(keras.ops.maximum(QA * e, (QA - 1) * e))


def member(i, pin, fin):
    """One network: Conv1D + GRU read the past week; a GRU walks the next 24 hours with that summary; Dense heads give
    the 10th, 50th and 90th percentile; a linear skip from the future inputs (weather, calendar, load anchors)."""
    x = layers.Conv1D(CFG["conv"], 3, padding="same", activation="relu", name=f"m{i}_conv")(pin)
    x = layers.MaxPooling1D(2, name=f"m{i}_pool")(x)
    h = layers.GRU(CFG["units"], name=f"m{i}_gru_past")(x)
    z = layers.Concatenate(name=f"m{i}_concat")([fin, layers.RepeatVector(24, name=f"m{i}_repeat")(h)])
    z = layers.GRU(CFG["units"], return_sequences=True, name=f"m{i}_gru_future")(z)
    z = layers.TimeDistributed(layers.Dense(32, activation="relu"), name=f"m{i}_dense")(z)
    out = layers.TimeDistributed(layers.Dense(len(Q)), name=f"m{i}_quantiles")(z)
    skip = layers.TimeDistributed(layers.Dense(len(Q)), name=f"m{i}_skip")(fin)
    return layers.Add(name=f"m{i}_add")([out, skip])


pin = keras.Input((Xp.shape[1], Xp.shape[2]), name="past")
fin = keras.Input((Xf.shape[1], Xf.shape[2]), name="future")
outs = []
t0 = time.time()
for i in range(CFG["members"]):
    keras.utils.set_random_seed(CFG["seed0"] + i)
    o = member(i, pin, fin)
    net = keras.Model([pin, fin], o, name=f"net{i}")
    net.compile(optimizer=keras.optimizers.Adam(CFG["lr"]), loss=pinball)
    net.fit([Xp, Xf], Y, epochs=CFG["epochs"], batch_size=CFG["batch"], verbose=0, shuffle=True)
    print(f"member {i} trained, {time.time() - t0:.0f}s", flush=True)
    outs.append(o)
avg = layers.Average(name="ensemble_average")(outs) if len(outs) > 1 else outs[0]
ens = keras.Model([pin, fin], avg, name="rama_llama_ensemble")
ens.save(OUT + "model.keras")
card.update({"range_method": "lstm_quantiles", "quantiles": Q, "range_widen": CFG["widen"], "weather": "hrrr",
             "members": CFG["members"], "epochs": CFG["epochs"], "units": CFG["units"],
             "trained_through_utc": str(df.index[tr_hours].max()), "test_mae_mw": CFG["test_mae"],
             "trained_at": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "note": CFG["note"]})
json.dump(card, open(OUT + "model_card.json", "w"), indent=1)
# ---- evaluation on everything after train_end (only when there is something after it) ----
def evaluate(name, lo_t, hi_t, widths=(1.0,)):
    d = parts[0]
    m = (d["T"] >= lo_t) & ((d["T"] + pd.Timedelta(hours=24)) < hi_t)
    if m.sum() == 0:
        return []
    sub = {k: v[m] for k, v in d.items()}
    a, b, _ = feats(sub)
    pr = np.sort(ens.predict([a, b], verbose=0, batch_size=1024) * LS + LM, -1)
    lo, mid, hi = pr[..., 0], pr[..., 1], pr[..., 2]
    y = sub["y"]; base = np.abs(lab.persistence(sub, df) - y)
    rows = []
    for w in widths:
        l2, h2 = mid - w * (mid - lo), mid + w * (hi - mid)
        c = lab.crps(y, l2, mid, h2)
        rows.append(dict(period=name, widen=round(float(w), 2), n=int(m.sum()), mae=round(float(np.abs(y - mid).mean()), 1),
                         crps=round(float(c.mean()), 1), inside=round(float(((y >= l2) & (y <= h2)).mean() * 100), 1),
                         skill=round(lab.skill(c, base), 3), base_mae=round(float(np.nanmean(base)), 1)))
    return rows
U = lambda s: pd.Timestamp(s, tz="UTC")
ev = []
W = np.round(np.arange(0.9, 1.81, 0.05), 2)
for name, a_, b_ in [("year after train_end", train_end, train_end + pd.Timedelta(days=365)),
                     ("Nov15-Dec15 2025", U("2025-11-15"), U("2025-12-16")),
                     ("recent Aug15-Oct15 2026", U("2026-08-15"), U("2026-10-17")),
                     ("2026 Jan-Oct", U("2026-01-01"), U("2026-10-17"))]:
    if a_ >= train_end:
        ev += evaluate(name, a_, b_, W)
for r in ev:
    print(json.dumps(r))
json.dump(ev, open(OUT + "eval.json", "w"), indent=1)
# reload check exactly like the cloud (safe mode, no compile)
re = keras.models.load_model(OUT + "model.keras", compile=False)
ok = np.allclose(re.predict([Xp[:64], Xf[:64]], verbose=0), ens.predict([Xp[:64], Xf[:64]], verbose=0), atol=1e-4)
print("saved", OUT, "reload ok:", ok, "params", ens.count_params(), flush=True)
