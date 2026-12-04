"""Charts of my live week, drawn only from the leaderboard's own numbers (report/data/live_week.json: my hourly
low/expected/high/actual from the leaderboard's hour-by-hour charts, saved Mon, Tue, Wed and Fri; and my skill row)."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12})

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data", "live_week.json")))
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]

fig, axes = plt.subplots(2, 1, figsize=(10, 7.4), sharex=True)
for ax, lead, title in zip(axes, ["1", "24"], ["Forecast made 1 hour ahead", "Forecast made 24 hours ahead"]):
    rows = D["series"][lead]
    keys = [f"{d} {h}" for d in DAYS for h in range(24) if f"{d} {h}" in rows]
    x = np.arange(len(keys))
    y, lo, mid, hi = np.array([rows[k] for k in keys]).T
    out = (y < lo) | (y > hi)
    crps = (0.5 * abs(y - mid) + 0.1 * (hi - lo) + np.clip(lo - y, 0, None) + np.clip(y - hi, 0, None)) / 1.5
    ax.fill_between(x, lo, hi, color="#9ecae1", alpha=0.6, label="my 80% range (low to high)")
    ax.plot(x, mid, color="#2171b5", lw=1.5, label="my expected value")
    ax.plot(x, y, color="black", lw=1.8, label="actual load")
    ax.scatter(x[out], y[out], color="#d62728", s=16, zorder=3, label="actual outside my range")
    ax.set_title(f"{title}: CRPS {crps.mean():.1f} MW, avg miss {abs(y - mid).mean():.0f} MW, "
                 f"{100 * (~out).mean():.0f}% inside", loc="left")
    ax.set_ylabel("MW")
    ax.grid(alpha=0.25)
    for i, d in enumerate(DAYS):
        ax.axvline(i * 24, color="grey", lw=0.6, ls=":")
ticks = [i * 24 + 12 for i in range(len(DAYS))]
axes[1].set_xticks(ticks, [f"{d} {n}" for d, n in zip(DAYS, ["Nov 30", "Dec 1", "Dec 2", "Dec 3", "Dec 4"])])
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
fig.suptitle("My live grading window, Mon Nov 30 to Fri Dec 4 (hourly numbers from the leaderboard)", fontsize=14)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(os.path.join(HERE, "figures", "live_week.png"), dpi=250)

# the race: my CRPS skill on the grading-window tab each time I saved it
race = D["race"]
labels = [r["updated"].split(",")[0] + "\n" + r["updated"].split(",")[1].strip().split(" (")[0] for r in race]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for key, name, style in [("me", "Rama llama (me)", dict(color="#2171b5", lw=2.5, marker="o")),
                         ("first", "#1 student", dict(color="#31a354", lw=1.5, marker="s")),
                         ("median", "class median range", dict(color="grey", lw=1.5, ls="--", marker="^")),
                         ("iso", "ISO New England", dict(color="#e6550d", lw=1.5, ls=":", marker="d"))]:
    ax.plot(range(len(race)), [r[key] for r in race], label=name, **style)
for i, r in enumerate(race):
    ax.annotate(f"#{r['rank']}", (i, r["me"]), textcoords="offset points", xytext=(0, -18), ha="center",
                fontsize=13, color="#2171b5", fontweight="bold")
ax.set_xticks(range(len(race)), labels, fontsize=11)
ax.set_ylabel("CRPS skill so far (%)")
ax.set_title("My CRPS skill and rank as the week went on", loc="left")
ax.grid(alpha=0.25)
ax.legend(fontsize=11, frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "figures", "live_race.png"), dpi=250)
print("saved figures/live_week.png and figures/live_race.png")
