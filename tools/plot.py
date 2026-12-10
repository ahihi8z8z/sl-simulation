import argparse
import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator

# the paper's figures: file name, results column, axis label
KPIS = [("wait", "wait_s", "Mean Queue Wait (s)"), ("latency", "latency_s", "Startup Latency (s)"),
        ("ram", "ram_gbs_per_req", "RAM Per Request (GB·s)")]
# case, label, line and marker as in the paper
CASES = [("2-state ON", "2-states ON", dict(color="tab:blue", ls="--", marker="s")),
         ("2-state OFF", "2-states OFF", dict(color="tab:orange", ls=":", marker="^")),
         ("3-state WC", "3-states WC", dict(color="tab:green", ls="-.", marker="x")),
         ("3-state WM", "3-states WM", dict(color="tab:purple", ls="--", marker="D")),
         ("4-state", "4-states", dict(color="tab:red", ls="-", marker="o", lw=3, ms=10, mfc="none", mew=2.5))]
FRONT_MARKERS = {"2-state ON": "s", "2-state OFF": "v", "3-state WC": "^", "3-state WM": "D", "4-state": "o"}


def save(fig, out, name):
    os.makedirs(os.path.dirname(os.path.join(out, name)), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def mean_rows(rows):
    """One row per (app, case, rate, theta3, theta4): the mean over seeds."""
    groups = {}
    for r in rows:
        groups.setdefault((r["app"], r["case"], r["rate"], r["theta3"], r["theta4"]), []).append(r)
    cols = [c for _, c, _ in KPIS]
    return [dict(app=k[0], case=k[1], rate=k[2], theta3=k[3], theta4=k[4],
                 **{c: sum(r[c] for r in g) / len(g) for c in cols}) for k, g in groups.items()]


def theta_sweep(rows, out, app, case, theta, rates):
    """KPIs against one backward rate, a line per arrival rate (Fig. "Backward Rate Impacts on KPIs")."""
    sub = "3" if theta == "theta3" else "4"
    for name, col, label in KPIS:
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
        for rate, ls in zip(rates, ("-", "-.", ":")):
            pts = sorted((r[theta], r[col]) for r in rows if (r["app"], r["case"], r["rate"]) == (app, case, rate))
            best = min(pts, key=lambda p: p[1])[0]
            ax.plot(*zip(*pts), color="green", ls=ls, lw=4,
                    label=rf"$\lambda$ = {rate:g}, best $\theta_{sub}$ = {best:.2g}")
        ax.set_xscale("log")
        ax.set_xlabel(rf"$\theta_{sub}$ Value", fontsize=16)
        ax.set_ylabel(label, fontsize=16)
        ax.tick_params(labelsize=14)
        ax.grid(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=14, labelspacing=0.2, handlelength=4)
        save(fig, out, f"3D-{app}-{'wc' if sub == '3' else 'wm'}/{name}")


def best_ram(rows, app):
    """Per case and arrival rate, the run with the lowest RAM per request over the swept backward rates."""
    best = {}
    for r in rows:
        if r["app"] == app:
            k = (r["case"], r["rate"])
            if k not in best or r["ram_gbs_per_req"] < best[k]["ram_gbs_per_req"]:
                best[k] = r
    return best


def rate_sweep(rows, out, app):
    """KPIs against the arrival rate at the most RAM-efficient backward rates (Fig. "Number of States ...")."""
    best = best_ram(rows, app)
    rates = sorted({k[1] for k in best})
    for name, col, label in KPIS:
        fig, ax = plt.subplots(figsize=(4.4, 4.0))
        for case, text, style in CASES:
            ax.plot(rates, [best[case, r][col] for r in rates], label=text, **{"lw": 2, "ms": 7, **style})
        ax.set_xscale("log", base=2)
        ax.set_xticks(rates)
        ax.set_xlabel(r"Arrival rate  ($\lambda$)", fontsize=16)
        ax.set_ylabel(label, fontsize=16)
        ax.tick_params(labelsize=14)
        ax.grid(True)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=14,
                  labelspacing=0.2, columnspacing=1.0)
        save(fig, out, f"{app}-app/{name}")
    return best


FLOOR = 0.01  # s: below this the latency is a handful of residual colds per 100k requests — the points
# collapse onto one "≤ 0.01" representative per case, so the tail does not stretch the log axis.


def front(points):
    """The non-dominated (ram, latency) points, by rising RAM."""
    out = []
    for ram, lat in sorted(points):
        if not out or lat < out[-1][1]:
            out.append((ram, lat))
    return out


def thin(pts, x_bounds, y_bounds, gap=0.04):
    """Markers at least `gap` apart in the displayed linear-x/log-y frame, endpoints always kept —
    sl-sim-lite statesweep's _thin_markers. The full staircase is still drawn, only markers go."""
    if len(pts) <= 2:
        return pts
    (xlo, xhi), (ylo, yhi) = x_bounds, y_bounds
    sx, sy = (xhi - xlo) or 1.0, (math.log(yhi) - math.log(ylo)) or 1.0
    disp = [((x - xlo) / sx, (math.log(y) - math.log(ylo)) / sy) for x, y in pts]
    keep = [0]
    for i in range(1, len(pts) - 1):
        if math.hypot(disp[i][0] - disp[keep[-1]][0], disp[i][1] - disp[keep[-1]][1]) >= gap:
            keep.append(i)
    keep.append(len(pts) - 1)
    return [pts[i] for i in keep]


def pareto(rows, out, app, rate):
    """Latency-RAM Pareto front of every case at one arrival rate (Fig. "Pareto fronts")."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    fronts = {case: front([(r["ram_gbs_per_req"], max(r["latency_s"], FLOOR)) for r in rows
                           if (r["app"], r["case"], r["rate"]) == (app, case, rate)])
              for case, _, _ in CASES}
    xs = [x for pts in fronts.values() for x, _ in pts]
    ys = [y for pts in fronts.values() for _, y in pts]
    xb, yb = (min(xs), max(xs)), (min(ys), max(ys))
    for case, text, style in CASES:
        pts = thin(fronts[case], xb, yb)
        if len(pts) > 1:
            ax.step(*zip(*pts), where="post", color=style["color"], lw=1.5)
        ax.scatter(*zip(*pts), marker=FRONT_MARKERS[case], color=style["color"],
                   edgecolor="black", linewidth=0.5, s=45, zorder=3, label=text)
    ax.set_yscale("log")
    # as sl-sim-lite's _plain_log_y_ticks: geometric ticks between the extremes, plain decimal labels
    lo, hi = yb
    ax.set_yticks([lo * (hi / lo) ** (i / 4) for i in range(5)])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("RAM Per Request (GB·s)", fontsize=13)
    ax.set_ylabel("Latency (s)", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=10)
    save(fig, out, f"pareto/{app}")


def main():
    ap = argparse.ArgumentParser(description="The paper's evaluation figures from tools/sweep results.")
    ap.add_argument("--dir", default="sweep/results")
    args = ap.parse_args()
    with open(os.path.join(args.dir, "results.csv")) as f:
        raw = [{k: v if k in ("app", "case") else float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    for r in raw:  # the old conventions: startup latency without the queue wait, total allocated RAM
        r["latency_s"] -= r["wait_s"]
    rows = mean_rows(raw)
    out = os.path.join(args.dir, "figures")
    for app in sorted({r["app"] for r in rows}):
        if app == "yolo_x":
            theta_sweep(rows, out, app, "3-state WM", "theta4", (0.5, 2.0, 8.0))  # the paper: 2, 8, 32 on 60 containers
        else:
            theta_sweep(rows, out, app, "3-state WM", "theta4", (0.0625, 0.125, 0.25))
        best = rate_sweep(rows, out, app)
        pareto(rows, out, app, 0.25)  # the paper: 1 req/s on 60 containers
        with open(os.path.join(args.dir, f"best_ram_{app}.csv"), "w", newline="") as f:  # the plotted points
            w = csv.writer(f)
            w.writerow(["case", "rate", "theta3", "theta4", "wait_s", "latency_s", "ram_gbs"])
            for (case, rate), r in sorted(best.items()):
                w.writerow([case, rate, r["theta3"], r["theta4"], r["wait_s"], r["latency_s"], r["ram_gbs_per_req"]])
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
