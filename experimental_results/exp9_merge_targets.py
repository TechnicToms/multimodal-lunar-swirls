"""Merge exp9 group-importance results across multiple targets.

Produces:
  - merged_importance_stack.png : one row per target, shared colormap & axes
  - merged_agreement_map.png    : patches where all targets agree on the dominant LOO group
  - merged_contrast_bars.png    : in-swirl - off-swirl deviation contrast per group, grouped by target

Run after exp9_anomaly_group.py has been executed for each target of interest.
Edit TARGET_PATHS and GROUPING if your layout differs.
"""
import os
import sys
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exp9_anomaly_group import OKABE_ITO  # keep palette in sync with single-target plot

# 'combined' => 4 groups (clearer), 'fine' => 6 groups.
GROUPING = "combined"

TARGET_PATHS = {
    "wac": f"tb_logs/experiments/exp9_anomaly_group/target_wac/{GROUPING}/group_anomaly_results.pt",
    "brightness_temperature": f"tb_logs/experiments/exp9_anomaly_group/target-brightness-temperature/{GROUPING}/group_anomaly_results.pt",
    "sc-pol": f"tb_logs/experiments/exp9_anomaly_group/target-sc-pol/{GROUPING}/group_anomaly_results.pt",
}

OUTPUT_DIR = f"tb_logs/experiments/exp9_anomaly_group/merged_{GROUPING}"
ANOMALY_PERCENTILE = 90.0  # highlight top (100 - p)% points


def _derive_groups(data):
    """Recover the group names stored in a results dict."""
    suffix = "_deviation"
    names = [k[len("loo_"):-len(suffix)]
             for k in data if k.startswith("loo_") and k.endswith(suffix)
             and not k.endswith("_z" + suffix)]
    # Deduplicate, preserve order
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _extract(data):
    groups = _derive_groups(data)
    valid_mask = ~torch.isnan(data['coords'][:, 0, 0, 0])
    coords = data['coords'][valid_mask]
    loo = torch.stack([data[f"loo_{g}_deviation"][valid_mask] for g in groups], dim=0)
    lons = coords[..., 0].flatten().numpy()
    lats = coords[..., 1].flatten().numpy()
    best = loo.argmax(dim=0).flatten().numpy()
    maxd = loo.max(dim=0).values.flatten().numpy()
    return groups, lons, lats, best, maxd


def _scatter_importance(ax, lons, lats, best, maxd, n_groups, cmap, title,
                        anomaly_percentile=ANOMALY_PERCENTILE):
    thresh = np.nanpercentile(maxd, anomaly_percentile)
    strong = maxd >= thresh
    ax.scatter(lons[~strong], lats[~strong], c=best[~strong], cmap=cmap,
               s=0.5, alpha=0.15, vmin=-0.5, vmax=n_groups - 0.5, rasterized=True)
    sc = ax.scatter(lons[strong], lats[strong], c=best[strong], cmap=cmap,
                    s=8, alpha=0.9, edgecolors='black', linewidths=0.25,
                    vmin=-0.5, vmax=n_groups - 0.5, rasterized=True)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 60)
    ax.set_ylabel("Lat (°)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.2)
    return sc


def _plot_contrast_bars(summaries, output_path):
    """Grouped bars of in-swirl vs off-swirl deviation contrast per group, per target.

    summaries: dict[target -> parsed group_summary.json]
    Two panels (LOO, LOI). X axis = union of groups; bars = one per target.
    Missing group for a target => no bar drawn (gap).
    """
    targets = list(summaries.keys())
    all_groups = []
    for s in summaries.values():
        for g in s['groups']:
            if g not in all_groups:
                all_groups.append(g)

    modes = ['loo', 'loi']
    fig, axes = plt.subplots(1, 2, figsize=(6 + 1.5 * len(all_groups), 5),
                             sharey=False)

    palette = OKABE_ITO[:len(targets)]
    x = np.arange(len(all_groups))
    bw = 0.8 / max(len(targets), 1)

    for ax, mode in zip(axes, modes):
        for ti, target in enumerate(targets):
            vals = []
            for g in all_groups:
                entry = summaries[target]['groups'].get(g)
                vals.append(entry[mode]['deviation_contrast'] if entry else np.nan)
            offsets = x + (ti - (len(targets) - 1) / 2) * bw
            ax.bar(offsets, vals, width=bw, color=palette[ti],
                   edgecolor='black', linewidth=0.4, label=target)
        ax.axhline(0, color='black', linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(all_groups, rotation=20, ha='right')
        ax.set_title(f"{mode.upper()} Δ(in-swirl − off-swirl)", fontsize=11)
        ax.set_ylabel("deviation contrast")
        ax.grid(True, axis='y', alpha=0.25)

    axes[0].legend(loc='best', fontsize=9, frameon=True)
    fig.suptitle("Cross-target group importance contrast (exp9)", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def _export_contrast_bars_tikz(summaries, mode, output_path):
    """Write a pgfplots ybar figure for one mode (loo or loi).

    Emits a standalone `tikzpicture` block suitable for \\input inside a
    subfigure. Required preamble (documented at top of the .tex):
        \\usepackage{pgfplots}
        \\pgfplotsset{compat=1.17}
    """
    targets = list(summaries.keys())
    all_groups = []
    for s in summaries.values():
        for g in s['groups']:
            if g not in all_groups:
                all_groups.append(g)

    palette = OKABE_ITO[:len(targets)]

    def _hex_to_rgb_tuple(hex_str):
        h = hex_str.lstrip('#')
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    color_defs = []
    for i, hex_c in enumerate(palette):
        r, g, b = _hex_to_rgb_tuple(hex_c)
        color_defs.append(f"\\definecolor{{exp9c{i}}}{{RGB}}{{{r},{g},{b}}}")

    tex_groups = [g.replace('_', r'\_') for g in all_groups]
    symbolic = ",".join(tex_groups)

    plots = []
    for ti, target in enumerate(targets):
        coords = []
        for g, tg in zip(all_groups, tex_groups):
            entry = summaries[target]['groups'].get(g)
            if entry is None:
                continue
            coords.append(f"({tg},{entry[mode]['deviation_contrast']:.4f})")
        legend = target.replace('_', r'\_')
        plots.append(
            f"\\addplot+[ybar,fill=exp9c{ti},draw=black,"
            f"line width=0.3pt] coordinates {{{' '.join(coords)}}};\n"
            f"\\addlegendentry{{{legend}}}"
        )

    title = f"{mode.upper()} $\\Delta$(in-swirl $-$ off-swirl)"
    bar_width = "8pt"
    body = "\n".join(plots)
    colors = "\n".join(color_defs)

    content = (
        "% pgfplots preamble requires:\n"
        "%   \\usepackage{pgfplots}\n"
        "%   \\pgfplotsset{compat=1.17}\n"
        f"{colors}\n"
        "\\begin{tikzpicture}\n"
        "\\begin{axis}[\n"
        "    ybar,\n"
        f"    bar width={bar_width},\n"
        "    width=0.9\\linewidth,\n"
        "    height=6cm,\n"
        f"    title={{{title}}},\n"
        f"    symbolic x coords={{{symbolic}}},\n"
        "    xtick=data,\n"
        "    ylabel={deviation contrast},\n"
        "    enlarge x limits=0.25,\n"
        "    ymajorgrids=true,\n"
        "    grid style={dashed,gray!30},\n"
        "    legend style={font=\\small,at={(0.98,0.98)},anchor=north east},\n"
        "    tick label style={font=\\small},\n"
        "    label style={font=\\small},\n"
        "    axis line style={-},\n"
        "    every axis plot/.append style={fill opacity=0.9},\n"
        "    extra y ticks={0},\n"
        "    extra y tick labels={},\n"
        "    extra y tick style={grid=major,grid style={solid,black}},\n"
        "]\n"
        f"{body}\n"
        "\\end{axis}\n"
        "\\end{tikzpicture}\n"
    )
    with open(output_path, 'w') as f:
        f.write(content)


def _load_summaries():
    summaries = {}
    for target, pt_path in TARGET_PATHS.items():
        summary_path = os.path.join(os.path.dirname(pt_path), "group_summary.json")
        if not os.path.exists(summary_path):
            print(f"[skip summary] {target}: {summary_path} not found")
            continue
        with open(summary_path) as f:
            summaries[target] = json.load(f)
    return summaries


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    extracted = {}
    for target, path in TARGET_PATHS.items():
        if not os.path.exists(path):
            print(f"[skip] {target}: {path} not found")
            continue
        extracted[target] = _extract(torch.load(path, weights_only=False))
        print(f"[loaded] {target}: {len(extracted[target][1])} patches, groups={extracted[target][0]}")

    if not extracted:
        print("No results loaded. Check TARGET_PATHS.")
        return

    summaries = _load_summaries()
    if summaries:
        bars_out = os.path.join(OUTPUT_DIR, "merged_contrast_bars.png")
        _plot_contrast_bars(summaries, bars_out)
        print(f"[saved] {bars_out}")
        for mode in ('loo', 'loi'):
            tex_out = os.path.join(OUTPUT_DIR, f"merged_contrast_bars_{mode}.tex")
            _export_contrast_bars_tikz(summaries, mode, tex_out)
            print(f"[saved] {tex_out}")

    # Build a consistent group -> color index across targets
    all_groups = []
    for (groups, *_) in extracted.values():
        for g in groups:
            if g not in all_groups:
                all_groups.append(g)
    if len(all_groups) > len(OKABE_ITO):
        raise ValueError(f"{len(all_groups)} groups exceeds palette size {len(OKABE_ITO)}")
    cmap = mcolors.ListedColormap(OKABE_ITO[:len(all_groups)])
    g2i = {g: i for i, g in enumerate(all_groups)}

    # === Plot 1: stacked per-target maps ========================================
    n = len(extracted)
    fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n), sharex=True)
    if n == 1:
        axes = [axes]
    last_sc = None
    for ax, (target, (groups, lons, lats, best, maxd)) in zip(axes, extracted.items()):
        remap = np.array([g2i[g] for g in groups])
        last_sc = _scatter_importance(ax, lons, lats, remap[best], maxd,
                                      len(all_groups), cmap,
                                      title=f"{target}  (highlighted: top "
                                            f"{100 - ANOMALY_PERCENTILE:.0f}% |Δloss|)")
    axes[-1].set_xlabel("Longitude (°)")

    fig.subplots_adjust(right=0.88, hspace=0.22)
    cbar_ax = fig.add_axes([0.9, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(last_sc, cax=cbar_ax, ticks=range(len(all_groups)))
    cbar.ax.set_yticklabels(all_groups)
    cbar.set_label("Most impactful group (LOO)")
    fig.suptitle(f"Group importance across targets ({GROUPING})", y=0.995, fontsize=13)
    out = os.path.join(OUTPUT_DIR, "merged_importance_stack.png")
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[saved] {out}")

    # === Plot 2: cross-target agreement map =====================================
    if len(extracted) >= 2:
        targets = list(extracted.keys())
        best_lists, length_ref = [], None
        for t in targets:
            groups, lons, lats, best, _ = extracted[t]
            remap = np.array([g2i[g] for g in groups])
            best_lists.append(remap[best])
            length_ref = length_ref or len(best)
        lengths = [len(b) for b in best_lists]
        if len(set(lengths)) != 1:
            print(f"[warn] patch counts differ across targets: {dict(zip(targets, lengths))} — "
                  f"skipping agreement map")
            return

        stacked = np.stack(best_lists, axis=0)  # [T, N]
        agree = np.all(stacked == stacked[0:1], axis=0)
        _, lons, lats, _, _ = extracted[targets[0]]
        consensus = stacked[0]

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.scatter(lons[~agree], lats[~agree], c='lightgray',
                   s=0.5, alpha=0.3, rasterized=True, label='disagree')
        sc = ax.scatter(lons[agree], lats[agree], c=consensus[agree], cmap=cmap,
                        s=6, alpha=0.9, edgecolors='black', linewidths=0.2,
                        vmin=-0.5, vmax=len(all_groups) - 0.5, rasterized=True)
        cbar = plt.colorbar(sc, ticks=range(len(all_groups)))
        cbar.ax.set_yticklabels(all_groups)
        cbar.set_label("Agreed dominant group")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-60, 60)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        frac = agree.mean()
        ax.set_title(f"Cross-target agreement on dominant group  "
                     f"(targets: {', '.join(targets)}; {frac:.1%} patches agree)")
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        out = os.path.join(OUTPUT_DIR, "merged_agreement_map.png")
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"[saved] {out}")


if __name__ == "__main__":
    main()
