"""Chart specs -> matplotlib figures. A spec holds its own (already aggregated) data,
so a chart can be re-drawn after editing without going back to the dataset."""

import numpy as np
from matplotlib.figure import Figure
from scipy import stats

PALETTE = ["#3E6FB0", "#E07B39", "#4E9A5B", "#C44E52", "#8172B3", "#937860",
           "#D16BA5", "#7F7F7F", "#BCBD22", "#17BECF"]
COLORS = {"Blue": "#3E6FB0", "Orange": "#E07B39", "Green": "#4E9A5B", "Red": "#C44E52",
          "Purple": "#8172B3", "Brown": "#937860", "Grey": "#7F7F7F", "Teal": "#17BECF"}
CHART_TYPES = ["Bar", "Clustered bar", "Line", "Pie", "Histogram", "Scatter", "Boxplot",
               "Error bar"]


failures = []   # charts that could not be drawn for an unknown reason (looked at by the tests)


def has_data(spec):
    """False when there is nothing to draw, e.g. every value is missing."""
    def any_finite(vals):
        v = np.asarray(list(vals), dtype=float)
        return bool(np.isfinite(v).any())
    t = spec["type"]
    if t in ("bar", "line", "pie"):
        ok = bool(spec["cats"]) and any(any_finite(vals) for _, vals in spec["series"])
        return ok and (t != "pie" or float(np.nansum(np.asarray(spec["series"][0][1], dtype=float))) > 0)
    if t in ("hist", "qq"):
        return any_finite(spec["values"])
    if t in ("scatter", "box"):
        return any(any_finite(g[1]) for g in spec["groups"])
    if t == "errorbar":
        return any_finite(spec["means"])
    return True


def render(spec, size=(6.4, 4.3)):
    """Figure for a chart specification; a figure with a short message if there is nothing to draw."""
    try:
        if has_data(spec):
            return _render(spec, size)
        text = "There are no valid data to plot."
    except Exception as e:  # noqa: BLE001 - a chart must not stop the rest of the output
        failures.append(e)
        text = f"This chart could not be drawn with these data.\n({type(e).__name__}: {e})"
    fig = Figure(figsize=size, dpi=100)
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=10, color="#555555", wrap=True)
    return fig


def _render(spec, size):
    fig = Figure(figsize=size, dpi=100)
    ax = fig.add_subplot(111)
    t = spec["type"]
    color = spec.get("color") or PALETTE[0]
    labels_on = spec.get("data_labels", False)

    if t in ("bar", "line"):
        cats = [str(c) for c in spec["cats"]]
        series = spec["series"]
        x = np.arange(len(cats))
        if t == "bar":
            k = len(series)
            w = 0.8 / k
            for i, (name, vals) in enumerate(series):
                col = color if k == 1 else PALETTE[i % len(PALETTE)]
                bars = ax.bar(x - 0.4 + w * (i + 0.5), vals, w * 0.95, label=name, color=col)
                if labels_on:
                    ax.bar_label(bars, fmt="%.4g", fontsize=8)
        else:
            for i, (name, vals) in enumerate(series):
                col = color if len(series) == 1 else PALETTE[i % len(PALETTE)]
                ax.plot(x, vals, marker="o", color=col, label=name)
                if labels_on:
                    for xi, v in zip(x, vals):
                        ax.annotate(f"{v:.4g}", (xi, v), textcoords="offset points",
                                    xytext=(0, 5), ha="center", fontsize=8)
        rot = 30 if max((len(c) for c in cats), default=0) * len(cats) > 60 else 0
        ax.set_xticks(x, cats, rotation=rot, ha="right" if rot else "center")
        if len(series) > 1:
            ax.legend(title=spec.get("legend_title"), fontsize=8)
    elif t == "pie":
        vals = np.asarray(spec["series"][0][1], dtype=float)
        ax.pie(vals, labels=[str(c) for c in spec["cats"]], autopct="%1.1f%%",
               colors=PALETTE, startangle=90, counterclock=False,
               wedgeprops={"edgecolor": "white"})
        ax.axis("equal")
    elif t == "hist":
        vals = np.asarray(spec["values"], dtype=float)
        n, bins, _ = ax.hist(vals, bins=spec.get("bins") or "auto", color=color,
                             edgecolor="white")
        mean, sd = vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0
        if spec.get("normal") and sd > 0:
            xs = np.linspace(bins[0], bins[-1], 200)
            ax.plot(xs, stats.norm.pdf(xs, mean, sd) * len(vals) * (bins[1] - bins[0]),
                    color="black", lw=1.2)
        ax.text(0.98, 0.97, f"Mean = {mean:.2f}\nStd. Dev. = {sd:.3f}\nN = {len(vals)}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#ccc"})
        ax.set_ylabel(spec.get("ylabel") or "Frequency")
    elif t == "scatter":
        groups = spec["groups"]
        for i, (name, xs, ys) in enumerate(groups):
            col = color if len(groups) == 1 else PALETTE[i % len(PALETTE)]
            ax.scatter(xs, ys, s=18, alpha=0.75, color=col, label=name)
        if spec.get("fit"):
            xs = np.concatenate([np.asarray(g[1], float) for g in groups])
            ys = np.concatenate([np.asarray(g[2], float) for g in groups])
            if len(xs) > 2 and np.ptp(xs) > 0:
                b, a = np.polyfit(xs, ys, 1)
                r2 = np.corrcoef(xs, ys)[0, 1] ** 2
                gx = np.linspace(xs.min(), xs.max(), 50)
                ax.plot(gx, a + b * gx, color="black", lw=1)
                ax.text(0.02, 0.97, f"y = {a:.3g} + {b:.3g}x\nR² = {r2:.3f}",
                        transform=ax.transAxes, va="top", fontsize=8)
        if spec.get("refline") is not None:
            ax.axhline(spec["refline"], color="grey", lw=0.8, ls="--")
        if len(groups) > 1:
            ax.legend(title=spec.get("legend_title"), fontsize=8)
    elif t == "box":
        names = [str(g[0]) for g in spec["groups"]]
        data = [np.asarray(g[1], float) for g in spec["groups"]]
        bp = ax.boxplot(data, tick_labels=names, whis=1.5, patch_artist=True,
                        medianprops={"color": "black"},
                        flierprops={"marker": "o", "markersize": 4})
        for b in bp["boxes"]:
            b.set_facecolor(color)
            b.set_alpha(0.75)
    elif t == "errorbar":
        cats = [str(c) for c in spec["cats"]]
        m = np.asarray(spec["means"], float)
        lo, hi = np.asarray(spec["lo"], float), np.asarray(spec["hi"], float)
        x = np.arange(len(cats))
        ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="o", color=color, capsize=6, lw=1.5)
        ax.set_xticks(x, cats)
        ax.set_xlim(-0.6, len(cats) - 0.4)
    elif t == "qq":
        vals = np.sort(np.asarray(spec["values"], float))
        n = len(vals)
        p = (np.arange(1, n + 1) - 0.375) / (n + 0.25)       # Blom plotting positions
        expected = stats.norm.ppf(p)
        ax.scatter(vals, expected, s=14, color=color)
        if n > 1 and vals.std() > 0:
            z = (vals - vals.mean()) / vals.std(ddof=1)
            ax.plot(vals, z, color="black", lw=1)
        ax.set_ylabel(spec.get("ylabel") or "Expected Normal")

    elif t == "lines":
        if spec.get("points"):
            px, py = spec["points"]
            ax.scatter(px, py, s=14, color="#555555", label="Observed", zorder=3)
        for i, s in enumerate(spec["series"]):
            c = PALETTE[i % len(PALETTE)] if len(spec["series"]) > 1 or spec.get("points") else color
            if s.get("step"):
                xs, ys = list(s["x"]), list(s["y"])
                if s.get("xmax") is not None and xs and s["xmax"] > xs[-1]:
                    xs.append(s["xmax"])
                    ys.append(ys[-1])
                ax.step(xs, ys, where="post", color=c, lw=1.6, label=s.get("name"))
            else:
                ax.plot(s["x"], s["y"], color=c, lw=1.6, label=s.get("name"),
                        marker="o" if s.get("marker") else None, ms=4)
            if s.get("marks") and len(s["marks"][0]):
                ax.plot(s["marks"][0], s["marks"][1], "+", color=c, ms=8, mew=1.4)
        if spec.get("diag"):
            ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls="--")
        if any(s.get("marker") for s in spec["series"]):
            from matplotlib.ticker import MaxNLocator
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if spec.get("hline") is not None:
            ax.axhline(spec["hline"], color="grey", lw=0.8, ls="--")
        if spec.get("square"):
            ax.set_xlim(-0.01, 1.01)
            ax.set_ylim(-0.01, 1.01)
            ax.set_aspect("equal")
        if len(spec["series"]) > 1 or spec.get("points"):
            ax.legend(fontsize=8, frameon=False)
    elif t == "biplot":
        for (labs, xs, ys), col, mk, nm in ((spec["rows"], color, "o", spec["names"][0]),
                                            (spec["cols"], "#d62728", "^", spec["names"][1])):
            ax.scatter(xs, ys, color=col, marker=mk, label=nm, zorder=3)
            for l, x, y in zip(labs, xs, ys):
                ax.annotate(str(l), (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
        ax.axhline(0, color="grey", lw=0.6)
        ax.axvline(0, color="grey", lw=0.6)
        ax.legend(fontsize=8)
    elif t == "forest":
        labels = spec["labels"]
        n = len(labels)
        ys = np.arange(n)[::-1].astype(float)
        est, lo, hi = (np.asarray(spec[k], float) for k in ("est", "lo", "hi"))
        if spec.get("exp"):
            est, lo, hi = np.exp(est), np.exp(lo), np.exp(hi)
            ax.set_xscale("log")
        wts = spec.get("weights") or [None] * n
        for i in range(n - 1):
            ax.plot([lo[i], hi[i]], [ys[i]] * 2, color=color, lw=1.2)
            sz = 20 + 3 * (wts[i] or 0)
            ax.scatter([est[i]], [ys[i]], s=sz, marker="s", color=color, zorder=3)
        k = n - 1
        dy = 0.35
        ax.fill([lo[k], est[k], hi[k], est[k]], [ys[k], ys[k] + dy, ys[k], ys[k] - dy], color="#d62728", zorder=3)
        ref = spec.get("ref", 0.0)
        ax.axvline(np.exp(ref) if spec.get("exp") else ref, color="grey", lw=0.8, ls="--")
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=7 if n > 15 else 8)
        ax.set_ylim(-1, n)
    elif t == "control":
        xs = np.arange(len(spec["y"]))
        y = np.asarray(spec["y"], float)
        ax.plot(xs, y, color=color, lw=1.2, marker="o", ms=3.5, label="Value", zorder=3)
        fl = spec.get("flag") or []
        if fl:
            ax.scatter(xs[fl], y[fl], s=36, color="#d62728", zorder=4, label="Rule violation")
        ax.step(xs, spec["center"], where="mid", color="#2ca02c", lw=1.1, label="Center")
        sg = spec.get("sigmas", 3)
        ax.step(xs, spec["ucl"], where="mid", color="#d62728", lw=1.0, ls="--", label=f"UCL ({sg:g} sigma)")
        ax.step(xs, spec["lcl"], where="mid", color="#d62728", lw=1.0, ls="--", label=f"LCL ({sg:g} sigma)")
        labels = spec.get("x") or []
        step = max(1, len(xs) // 20)
        ax.set_xticks(xs[::step])
        ax.set_xticklabels([labels[i] for i in xs[::step]] if labels else xs[::step] + 1,
                           rotation=45 if len(xs) > 12 else 0, fontsize=7, ha="right" if len(xs) > 12 else "center")
        ax.legend(fontsize=7, frameon=False, loc="best")
    elif t == "acf":
        lags = np.asarray(spec["lags"], float)
        ax.bar(lags, spec["values"], width=0.35, color=color)
        ax.plot(lags, spec["upper"], color="black", lw=0.8, ls="--", label="Confidence limits")
        ax.plot(lags, spec["lower"], color="black", lw=0.8, ls="--")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_ylim(-1.05, 1.05)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(fontsize=8, frameon=False)
    elif t == "dendrogram":
        from scipy.cluster.hierarchy import dendrogram
        Z = np.asarray(spec["linkage"], float)
        labels = spec.get("labels")
        dendrogram(Z, labels=labels, orientation="right", ax=ax, color_threshold=0,
                   above_threshold_color=color, leaf_font_size=4 if len(labels or []) > 80 else 6 if len(labels or []) > 40 else 8)
        ax.set_xlabel("Rescaled Distance Cluster Combine" if spec.get("rescale") else (spec.get("ylabel") or "Distance"))
        spec = dict(spec, xlabel=None, ylabel=None)

    ax.set_title(spec.get("title", ""), fontsize=11)
    if spec.get("xlabel") is not None and t != "pie":
        ax.set_xlabel(spec.get("xlabel"))
    if spec.get("ylabel") and t not in ("pie", "hist", "qq"):
        ax.set_ylabel(spec["ylabel"])
    if spec.get("grid") and t != "pie":
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig
