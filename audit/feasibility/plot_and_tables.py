"""Figures and key-time table from the output of replay_heavy.py (Figs. 4 and 5, Table 12).

Reads <dir>/heavy_lift_dt1_per_step.csv and <dir>/summary.json written by replay_heavy.py.
Writes fig_grip_detail.(png|pdf), fig_six_muscles.(png|pdf), key_times.csv, key_times.txt.

Usage: python -I plot_and_tables.py <replay output directory>
"""
import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = os.path.abspath(sys.argv[1])
S = json.load(open(os.path.join(D, "summary.json")))["constant_heavy_dt1"]
rows = list(csv.DictReader(open(os.path.join(D, "heavy_lift_dt1_per_step.csv"))))
MUSCLES = ["shoulder", "ankle", "knee", "elbow", "trunk", "grip"]
NUM = ("MR", "MA", "MF", "h", "psi1", "b_ECBF", "b_CBF", "C_nom", "C")
data = {m: {k: [] for k in ("t",) + NUM} for m in MUSCLES}
for r in rows:
    m = r["muscle"]
    data[m]["t"].append(int(r["t_s"]))
    for k in NUM:
        data[m][k].append(float(r[k]) if r[k] != "" else float("nan"))

# palette: reference slots 1 and 2 (validated, light mode); chrome from the reference palette
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": BASE, "axes.linewidth": 0.8,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
                     "legend.frameon": False, "savefig.facecolor": "white"})


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(0, 480)


def events(ax, m):
    """Thin guide lines at the three event times, the same on every panel."""
    s = S[m]
    for key in ("first_infeasible_t", "first_psi1_negative_t", "first_above_ceiling_t"):
        if s[key] is not None:
            ax.axvline(s[key], color=GRID, linewidth=0.8, zorder=0)


def dot(ax, t, y, color, text, dx, dy, ha="left"):
    """Event marker on the curve where the event happens, with a short label."""
    ax.plot([t], [y], "o", color=color, markersize=5, markeredgecolor="white", markeredgewidth=1.2, zorder=5)
    ax.annotate(text, (t, y), xytext=(t + dx, y + dy), color=INK2, fontsize=6.5, ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6, shrinkA=0, shrinkB=3))


# ---------------------------------------------------------------- figure 1: grip in detail
g = data["grip"]
fig, axes = plt.subplots(3, 1, figsize=(3.5, 5.0), sharex=True, constrained_layout=True)
ax = axes[0]
style(ax)
ax.axhline(0.45, color=INK2, linewidth=0.8)
ax.text(478, 0.465, "ceiling 0.45", color=INK2, fontsize=6.5, ha="right", va="bottom")
ax.plot(g["t"], g["MF"], color=BLUE, linewidth=1.5, label="fatigue MF")
ax.plot(g["t"], g["MA"], color=ORANGE, linewidth=1.5, label="activation MA")
ax.text(g["t"][-1] + 4, g["MF"][-1], "MF", color=INK, fontsize=7, va="center")
ax.text(g["t"][-1] + 4, g["MA"][-1] + 0.03, "MA", color=INK, fontsize=7, va="center")
ax.set_ylim(0, 0.8)
ax.set_ylabel("fraction of motor units")
ax.set_title("(a) Grip: fatigue and activation")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5, handlelength=1.5)
events(ax, "grip")
tc = int(S["grip"]["first_above_ceiling_t"])
dot(ax, tc, g["MF"][g["t"].index(tc)], BLUE, f"MF passes the ceiling, {tc} s", 40, -0.17)

ax = axes[1]
style(ax)
ax.axhline(0, color=BASE, linewidth=0.8)
ax.plot(g["t"][:-1], g["psi1"][:-1], color=BLUE, linewidth=1.5)
ax.set_ylabel("ψ₁ (per s)")
ax.set_title("(b) Barrier quantity ψ₁ = ḣ + α₁h")
events(ax, "grip")
tp = int(S["grip"]["first_psi1_negative_t"])
dot(ax, tp, g["psi1"][g["t"].index(tp)], BLUE, f"ψ₁ turns negative, {tp} s", 40, 0.008)

ax = axes[2]
style(ax)
ax.axhline(0, color=BASE, linewidth=0.8)
ax.plot(g["t"][:-1], g["b_ECBF"][:-1], color=BLUE, linewidth=1.5, label="ECBF bound on the drive")
ax.plot(g["t"][:-1], g["C"][:-1], color=ORANGE, linewidth=1.5, label="filtered drive, C")
ax.set_ylabel("drive (per s)")
ax.set_xlabel("time (s)")
ax.set_title("(c) ECBF bound and filtered drive")
ax.legend(loc="upper right", fontsize=6.5, handlelength=1.5)
events(ax, "grip")
ti = int(S["grip"]["first_infeasible_t"])
dot(ax, ti, g["b_ECBF"][g["t"].index(ti)], BLUE, f"bound turns negative, {ti} s;\ndrive set to zero from here", 40, 0.045)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(D, f"fig_grip_detail.{ext}"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- figure 2: six muscles
fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.6), sharex=True, sharey=True, constrained_layout=True)
for ax, m in zip(axes.flat, MUSCLES):
    d, s = data[m], S[m]
    style(ax)
    ax.axhline(s["ceiling"], color=INK2, linewidth=0.8)
    ax.plot(d["t"], d["MF"], color=BLUE, linewidth=1.5)
    ax.set_ylim(0, 0.9)
    ax.set_title(f"{m.capitalize()}  (ceiling {s['ceiling']:.2f})")
    if s["first_infeasible_t"] is None:
        ax.text(10, 0.86, "bound never negative;\nceiling never reached", color=INK2, fontsize=6.5, va="top")
    else:
        t1, t2 = s["first_infeasible_t"], s["first_above_ceiling_t"]
        for t in (t1, t2):
            ax.axvline(t, color=INK2, linewidth=0.6, zorder=1)
        ax.text(t1 + 4, 0.88, f"bound < 0\n{t1:.0f} s", color=INK2, fontsize=6, va="top", ha="left")
        ax.text(t2 + 4, 0.03, f"MF > ceiling\n{t2:.0f} s", color=INK2, fontsize=6, va="bottom", ha="left")
for ax in axes[1]:
    ax.set_xlabel("time (s)")
for ax in axes[:, 0]:
    ax.set_ylabel("fatigue MF")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(D, f"fig_six_muscles.{ext}"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- key-time table
KEYS = (("start", lambda s: 0), ("bound first < 0", lambda s: s["first_infeasible_t"]),
        ("psi1 first < 0", lambda s: s["first_psi1_negative_t"]),
        ("MF first > ceiling", lambda s: s["first_above_ceiling_t"]), ("MF peak", lambda s: s["peak_t"]),
        ("last step", lambda s: 479))
out = []
for m in MUSCLES:
    s = S[m]
    for name, f in KEYS:
        t = f(s)
        if t is None:
            continue
        i = data[m]["t"].index(int(t))
        out.append(dict(muscle=m, event=name, t_s=int(t), **{k: data[m][k][i] for k in NUM}))
with open(os.path.join(D, "key_times.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["muscle", "event", "t_s", *NUM])
    w.writeheader()
    w.writerows(out)
with open(os.path.join(D, "key_times.txt"), "w") as fh:
    fh.write("Constant heavy lifting, one worker, filter on, dt = 1 s. Values before the step at time t.\n")
    fh.write(f"{'muscle':9s} {'event':19s} {'t':>4s} {'MA':>7s} {'MF':>7s} {'h':>8s} {'psi1':>9s} {'b_ECBF':>9s} "
             f"{'b_CBF':>8s} {'C_nom':>7s} {'C':>7s}\n")
    for r in out:
        fh.write(f"{r['muscle']:9s} {r['event']:19s} {r['t_s']:4d} {r['MA']:7.4f} {r['MF']:7.4f} {r['h']:8.4f} "
                 f"{r['psi1']:9.5f} {r['b_ECBF']:9.5f} {r['b_CBF']:8.4f} {r['C_nom']:7.4f} {r['C']:7.4f}\n")
print(open(os.path.join(D, "key_times.txt")).read())
