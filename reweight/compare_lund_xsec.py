"""
Compare a generator LUND file with the measured cross sections it was
weighted to -- the 3-D (Q2, W, M) comparison cell by cell, and the 1-D
projections onto Q2, W and each pair mass.

    python compare_lund_xsec.py \\
        --lund ../local_runs/events_iter1.lund \\
        --target 2212,-2212 ../xsec4d_Mppbar_pooled_iter0.npz \\
        --target 2212,2212  ../xsec4d_Mpp_iter0.npz \\
        --slow-target 2212 ../pslow_xsec_iter0.npz \\
        --weight ../pair_weight_iter0.root \\
        --unweighted ../gen_truth_12293_2M.root \\
        --out ../compare/iter1

writes

    <out>_3d_<pair>.pdf     page per Q2 bin, panel per W bin, M on x, ratio
                            underneath (plot_xsec_closure.draw_closure), in
                            the same normalized counts as the 1-D page
    <out>_1d.pdf            one page: Q2, W, and M for every target, each
                            with the measured cross section (with its
                            errors), the weighted LUND, the unweighted LUND
                            if given, and a ratio panel. NORMALIZED COUNTS:
                            every curve is divided by its own integral over
                            the live cells, so the y axis is the fraction of
                            entries per bin and only shapes are compared
                            (--y counts shows the LUND's raw counts instead,
                            with the cross section scaled to them).

Every histogram is filled the way the measurement was: M of EVERY (A, B)
pair in the event -- two entries per event for p pbar -- on the target's
own grid, and only entries inside the grid count. The LUND is scaled to
the target once, over the cells the weight allows (the <name>_fitted mask
in --weight, else every cell with generated events), so relative
normalization between bins is part of what is compared. Errors on the
ratio combine the generator's statistics with the target's.

Q2 and W are projections of the FIRST target (both targets come from the
same events, so their Q2 and W marginals agree up to the pooling factor);
--unweighted is drawn scaled to the same integral, to show what the
weighting did.

4-D targets, (Q2, W, M, -t') with -t' that of the particle the pair leaves
out (build_pair_weight.py), add

    <out>_tp_<pair>.pdf     the same pages with -t' on x, M summed out

while the _3d pages show M with -t' summed out, and the 1-D page gets a
-t' panel. Both sums run over EVERY cell: a bin is hatched when less than
half of its cross section sits in cells the builder fitted (the rest got the
pass-through factor and follow the proposal, not the data). The
normalization still uses the fitted cells only, and the 1-D panels draw the
fitted-only cross section dashed.

The slower-particle target (build_pair_weight.py --slow-target) is checked
the same way, since it is one more factor in every event's weight:

    --slow-target 2212 ../pslow_xsec_iter0.npz

the truth-level target the builder was given (from the joint acceptance's
per-event weights, like the pair targets). A reco-level target (an R.npz
given, '--slow-target 2212 D.npz R.npz --proposal ../gen.root') is compared
through what the builder fitted: (D / R) x the proposal's own truth
histogram, so --proposal must be the builder's --gen sample. It writes

    <out>_3d_slowp.pdf      page per Q2 bin, panel per W bin, |p| of the
                            slower particle on x
    <out>_1d.pdf, page 2    Q2, W and |p_slow| projections; the Q2 and W
                            panels also draw the first pair target's cross
                            section scaled to the same integral, so a
                            disagreement between the targets' (Q2, W)
                            shapes -- which no weighting can satisfy at
                            once -- is visible next to the closure.

The slow target has its own scale (it is not in cross-section units).

Also written:

    <out>_fine.pdf          the shapes in equal-width bins (--fine-bins,
                            default 60): Q2 and W per event, M per pair, -t'
                            of the rest per target, |p_slow|; then -t' per
                            W bin for each 4-D target
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages              # noqa: E402

from truth_ntuple import (load_truth, pair_masses, pair_entries, parse_pids,  # noqa: E402
                          pair_label, slow_momenta)
from plot_xsec_closure import load_xsec, load_weight_mask, draw_closure   # noqa: E402

RED, BLUE, GREY = "#c0392b", "#1f3f8b", "0.55"
M_PROTON = 0.93827208816


def pair_points(a, pids, ndim):
    """(Q2, W, M_AB) of every (A, B) pair, one row per pair -- or
    (Q2, W, M_AB, -t') for ndim 4, -t' that of the rest of the event."""
    cols = [np.asarray(a["Q2"], float), np.asarray(a["W"], float)]
    if ndim == 4:
        ev, m, tp, _ = pair_entries(a, *pids, a.get("target_mass", M_PROTON))
        pts = np.column_stack([c[ev] for c in cols] + [m, tp])
    else:
        ev, m, _ = pair_masses(a, *pids)
        pts = np.column_stack([c[ev] for c in cols] + [m])
    return pts[np.isfinite(pts).all(axis=1)]


def pair_hist(a, pids, edges, pts=None):
    """pair_points histogrammed on `edges` (3-D or 4-D)."""
    pts = pair_points(a, pids, len(edges)) if pts is None else pts
    H, _ = np.histogramdd(pts, bins=edges)
    return H


def tex_label(pids):
    return "$M(" + pair_label(*pids).replace("pbar", r"\bar{p}") + ")$"


def slow_points(a, pid):
    """(Q2, W, |p| of the slower `pid`), one row per event -- what the
    builder's slow_p_weight factor is fitted on."""
    ev, p, _ = slow_momenta(a, pid)
    pts = np.column_stack([np.asarray(a["Q2"], float)[ev], np.asarray(a["W"], float)[ev], p])
    return pts[np.isfinite(pts).all(axis=1)]


def slow_hist(a, pid, edges, pts=None):
    pts = slow_points(a, pid) if pts is None else pts
    return np.histogramdd(pts, bins=edges)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lund", required=True, help="the weighted generator run")
    ap.add_argument("--target", action="append", nargs=2, required=True,
                    metavar=("PIDS", "NPZ"),
                    help="'<pidA,pidB> <xsec npz>', repeatable; 3-D (Q2, W, M) "
                         "or 4-D (Q2, W, M, -t')")
    ap.add_argument("--weight", default=None,
                    help="pair_weight.root the run used: its <name>_fitted masks "
                         "decide which cells enter the normalization and are hatched")
    ap.add_argument("--unweighted", default=None,
                    help="an unweighted LUND to overlay on the 1-D projections")
    ap.add_argument("--slow-target", nargs="+", default=None, metavar="ARG",
                    help="'<pid> <S.npz> [<R.npz>]': the slower-particle target, as "
                         "given to build_pair_weight.py --slow-target")
    ap.add_argument("--proposal", default=None,
                    help="the builder's --gen sample (LUND or truth ntuple): needed "
                         "for a reco-level --slow-target, whose truth-level form is "
                         "(D / R) x this sample's histogram")
    ap.add_argument("--out", default="../compare", help="output prefix")
    ap.add_argument("--norm", choices=("global", "panel"), default="global")
    ap.add_argument("--ncol", type=int, default=3)
    ap.add_argument("--panel-size", default="5.2,4.6",
                    help='"w,h" in inches of one W panel of the 3-D pages')
    ap.add_argument("--ratio-gap", type=float, default=0.22,
                    help="gap between each spectrum and its ratio panel "
                         "(matplotlib hspace, default 0.22)")
    ap.add_argument("--ratio-range", default="0.8,1.2")
    ap.add_argument("--units", choices=("integral", "density"), default=None,
                    help="how to read the npz values; default what the file records")
    ap.add_argument("--fine-bins", type=int, default=60,
                    help="equal-width bins per axis for <out>_fine.pdf, the "
                         "distributions' shapes (default 60; 0 = skip)")
    ap.add_argument("--y", choices=("norm", "counts"), default="norm",
                    help="1-D y axis: norm (default) -- each curve divided by its "
                         "integral over the live cells; counts -- LUND entries per "
                         "bin, cross section scaled to the same total")
    args = ap.parse_args()
    r_lo, r_hi = (float(v) for v in args.ratio_range.split(","))

    gen = load_truth(args.lund, final_state=True)
    unw = load_truth(args.unweighted, final_state=True) if args.unweighted else None

    targets = []
    for spec, path in args.target:
        pids = parse_pids(spec)
        D, E, edges = load_xsec(path, args.units, measured=True, dims=(3, 4))
        P = pair_points(gen, pids, len(edges))
        PU = pair_points(unw, pids, len(edges)) if unw is not None else None
        G = pair_hist(gen, pids, edges, P)
        U = pair_hist(unw, pids, edges, PU) if unw is not None else None
        name = f"w_pair_{pids[0]}_{pids[1]}"
        if args.weight:
            live = load_weight_mask(args.weight, name + "_fitted", D.shape)
        else:
            live = G > 0
        scale = G[live].sum() / D[live].sum()
        tag = pair_label(*pids).replace(" ", "")
        print(f"[{tag}] {path}: {int(G.sum())} LUND entries on the grid, "
              f"{int(live.sum())}/{D.size} live cells, scale LUND/xsec = {scale:.4g}")
        targets.append(dict(pids=pids, D=D, E=E, edges=edges, G=G, U=U, live=live,
                            scale=scale, tag=tag, path=path, P=P, PU=PU))

    # ---- one common scale: LUND entries per target unit, from the single-
    # ---- entry target (or the first, if none is single-entry) ----
    ref = next((t for t in targets if t["pids"][0] == t["pids"][1]), targets[0])
    scale = ref["G"][ref["live"]].sum() / ref["D"][ref["live"]].sum()
    ydiv = ref["G"][ref["live"]].sum() if args.y == "norm" else None
    print(f"[scale] {scale:.4g} LUND entries per {os.path.basename(ref['path'])} unit, "
          f"from {ref['tag']} over its live cells")
    for t in targets:
        d = t["D"][t["live"]].sum(); g = t["G"][t["live"]].sum() / scale
        print(f"[norm] {t['tag']}: xsec integral over live cells {d:.4g}, LUND {g:.4g} "
              f"-> LUND/xsec = {g/d:.3f}")
    if len(targets) >= 2:
        a, b = targets[0], targets[1]
        rx_ = a["D"][a["live"]].sum() / b["D"][b["live"]].sum()
        rg_ = a["G"][a["live"]].sum() / b["G"][b["live"]].sum()
        print(f"[norm] {a['tag']} / {b['tag']} integral ratio: cross section {rx_:.3f}, "
              f"LUND {rg_:.3f}  (2 by construction, minus each map's dead cells)")

    same_grid = (len(targets) >= 2 and all(
        np.allclose(e1, e2) for e1, e2 in zip(targets[0]["edges"], targets[1]["edges"])))
    ynorm = args.y == "norm"

    def view(t, drop):
        """(D, E, G, live, edges) on (Q2, W, x): as is for a 3-D target; for a
        4-D one with axis `drop` summed out over EVERY cell, and a bin counted
        as fitted (not hatched) when at least half of its cross section sits
        in cells the builder fitted."""
        if drop is None:
            return t["D"], t["E"], t["G"], t["live"], t["edges"]
        D = t["D"].sum(axis=drop)
        fitted = np.where(t["live"], t["D"], 0.0).sum(axis=drop)
        with np.errstate(divide="ignore", invalid="ignore"):
            live = np.where(D > 0, fitted / D >= 0.5, t["live"].any(axis=drop))
        return (D, np.sqrt((t["E"] ** 2).sum(axis=drop)), t["G"].sum(axis=drop), live,
                [e for a, e in enumerate(t["edges"]) if a != drop])

    # ---- cell by cell: one PDF per target and x variable (M; -t' for a 4-D
    # ---- target); the second target overlaid on the first ----
    for i, t in enumerate(targets):
        o = targets[1] if (i == 0 and same_grid) else None
        four = t["D"].ndim == 4
        pages = [("3d", 3 if four else None, tex_label(t["pids"]), "GeV", True)]
        if four:
            pages.append(("tp", 2, r"$-t'$ of the rest", "GeV$^2$", False))
        for kind, drop, xlab, unit, edge in pages:
            D, E, G, live, edges = view(t, drop)
            ov = None
            if o is not None:
                oD, oE, oG, olive, _ = view(o, drop)
                ov = dict(D=oD, E=oE, G=oG, live=olive,
                          label=tex_label(o["pids"]) + " cross section")
            out = f"{args.out}_{kind}_{t['tag']}.pdf"
            rms, med = draw_closure(D, E, G, edges, live, out,
                                    norm=args.norm, ncol=args.ncol, ratio_range=(r_lo, r_hi),
                                    tgt="cross section", m_label=xlab,
                                    pair=t["pids"], ynorm=ynorm, scale=scale, ydiv=ydiv,
                                    overlay=ov, x_unit=unit, kin_edge=edge,
                                    panel_size=tuple(float(v) for v in args.panel_size.split(",")),
                                    ratio_gap=args.ratio_gap,
                                    title=f"Weighted LUND, {tex_label(t['pids'])}"
                                          + (f"  (+ {tex_label(o['pids'])} overlaid)" if ov else ""))
            print(f"[{kind}] {out}: rms pull {rms:.2f}, median |LUND/xsec - 1| = {med:.3f}")

    # ---- the slower-particle target: its truth-level form, the LUND on its
    # ---- grid, and the cell-by-cell pages (its own scale) ----
    slow = None
    if args.slow_target:
        spec = args.slow_target
        if len(spec) not in (2, 3):
            raise SystemExit("--slow-target takes '<pid> <S.npz> [<R.npz>]'")
        pid = int(spec[0])
        D, E, edges = load_xsec(spec[1], args.units, measured=True, dims=(3,))
        T, TE = D, E
        if len(spec) == 3:
            if not args.proposal:
                raise SystemExit("a reco-level --slow-target (with R.npz) needs --proposal, "
                                 "the builder's --gen sample")
            R, _, r_edges = load_xsec(spec[2], args.units, measured=True, dims=(3,))
            if any(not np.allclose(a, b) for a, b in zip(r_edges, edges)):
                raise SystemExit(f"{spec[2]}: edges differ from {spec[1]}")
            G0 = slow_hist(load_truth(args.proposal, final_state=True), pid, edges)
            ok = (R > 0) & (D > 0) & (G0 > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                T = np.where(ok, D / R * G0, 0.0)
                TE = np.where(ok, T * np.sqrt((E / D) ** 2 + 1.0 / R + 1.0 / G0), 0.0)
            print(f"[slow] reco-level target: (D / R) x {os.path.basename(args.proposal)}'s "
                  f"truth histogram on {int(ok.sum())} cells")
        SP = slow_points(gen, pid)
        SPU = slow_points(unw, pid) if unw is not None else None
        G = slow_hist(gen, pid, edges, SP)
        U = slow_hist(unw, pid, edges, SPU) if unw is not None else None
        live = (load_weight_mask(args.weight, f"w_slowp_{pid}_fitted", D.shape)
                if args.weight else G > 0)
        s_scale = G[live].sum() / T[live].sum()
        s_ydiv = G[live].sum() if args.y == "norm" else None
        slow = dict(pid=pid, D=T, E=TE, edges=edges, G=G, U=U, live=live, scale=s_scale,
                    P=SP, PU=SPU,
                    label=f"slower {pair_label(pid, pid).split()[0]}")
        out = f"{args.out}_3d_slowp.pdf"
        rms, med = draw_closure(T, TE, G, edges, live, out,
                                norm=args.norm, ncol=args.ncol, ratio_range=(r_lo, r_hi),
                                tgt="target", m_label=f"$|p|$ of the {slow['label']}",
                                pair=None, ynorm=ynorm, scale=s_scale, ydiv=s_ydiv,
                                x_unit="GeV", kin_edge=False,
                                panel_size=tuple(float(v) for v in args.panel_size.split(",")),
                                ratio_gap=args.ratio_gap,
                                title=f"Weighted LUND, $|p|$ of the {slow['label']}")
        print(f"[3d] {out}: rms pull {rms:.2f}, median |LUND/target - 1| = {med:.3f}")

    # ---- 1-D projections, every target in every panel, common scale ----
    def proj(t, axis, arr, fitted_only=False):
        keep = np.where(t["live"], arr, 0.0) if fitted_only else arr
        return keep.sum(axis=tuple(a for a in range(keep.ndim) if a != axis))

    yf = (1.0 / ydiv) if ynorm else 1.0          # LUND counts -> y units

    def series(t, axis):
        T = proj(t, axis, t["D"]) * scale * yf
        TE = np.sqrt(proj(t, axis, t["E"] ** 2)) * scale * yf
        TF = proj(t, axis, t["D"], fitted_only=True) * scale * yf
        g = proj(t, axis, t["G"])
        G = (g * yf, g * yf ** 2)
        U = None
        if t["U"] is not None:
            u = proj(t, axis, t["U"]); U = u * (G[0].sum() / max(u.sum(), 1e-300))
        return T, TE, TF, G, U

    ylabel = ("entries / bin  (norm. to " + tex_label(ref["pids"]) + ")"
              if ynorm else "LUND entries / bin")
    styles = [dict(tc=RED, gc=BLUE, fmt="o", mfc=BLUE), dict(tc="#d35400", gc="#1e8449", fmt="s", mfc="none")]
    axes_spec = [(0, r"$Q^2$ [GeV$^2$]", r"$Q^2$"), (1, "$W$ [GeV]", "$W$"), (2, "$M$ [GeV]", "pair mass")]
    if all(t["D"].ndim == 4 for t in targets):
        axes_spec.append((3, r"$-t'$ [GeV$^2$]", r"$-t'$ of the rest of the event"))
    ncol = 2
    nrow = int(np.ceil((len(axes_spec) + 1) / ncol))
    fig = plt.figure(figsize=(6.4 * ncol, 4.3 * nrow))
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    outer = GridSpec(nrow, ncol, figure=fig, hspace=0.38, wspace=0.28)
    for ip, (axis, xl, title) in enumerate(axes_spec):
        r, c = divmod(ip, ncol)
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[r, c],
                                        height_ratios=[3, 1.15], hspace=args.ratio_gap)
        ax = fig.add_subplot(inner[0]); rx = fig.add_subplot(inner[1], sharex=ax)
        rx.axhline(1.0, color="0.3", lw=1.0)
        pulls = []
        for t, st in zip(targets, styles):
            edges = t["edges"][axis]; cc = 0.5 * (edges[:-1] + edges[1:])
            T, TE, TF, G, U = series(t, axis)
            unfit = 1.0 - TF.sum() / max(T.sum(), 1e-300)
            lab = tex_label(t["pids"]) + (" pooled" if t["pids"][0] != t["pids"][1] else "")
            if U is not None:
                ax.step(edges, np.r_[U, U[-1]], where="post", color=GREY, lw=1.0, ls=":",
                        label=f"unweighted LUND, {lab} (scaled)")
            ax.fill_between(cc, T, step="mid", color=st["tc"], alpha=0.10)
            ax.errorbar(cc, T, yerr=TE, fmt="none", ecolor=st["tc"], elinewidth=1, capsize=2)
            ax.step(cc, T, where="mid", color=st["tc"], lw=1.6, label=f"cross section, {lab}")
            if unfit > 1e-3:
                ax.step(cc, TF, where="mid", color=st["tc"], lw=1.0, ls="--",
                        label=f"fitted cells only, {lab}")
            ax.errorbar(cc, G[0], yerr=np.sqrt(G[1]), fmt=st["fmt"], ms=3.4, color=st["gc"],
                        mfc=st["mfc"], label=f"weighted LUND, {lab}")
            ok = T > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                rr = np.where(ok, G[0] / T, np.nan)
                re = np.where(ok, np.sqrt(G[1] + TE ** 2) / T, np.nan)
            rx.errorbar(cc, rr, yerr=re, fmt=st["fmt"], ms=3, color=st["gc"], mfc=st["mfc"])
            pull = ((G[0] - T) / np.sqrt(G[1] + TE ** 2))[ok]
            pulls.append(f"{lab}: rms pull {np.sqrt((pull ** 2).mean()):.2f}"
                         + (f", {unfit:.0%} unfitted" if unfit > 1e-3 else ""))
            ax.set_xlim(edges[0], edges[-1])
        ax.set_title(title, fontsize=10); ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_ylim(0, None); ax.tick_params(labelsize=8, labelbottom=False)
        if ip == 0:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
        rx.set_ylim(r_lo, r_hi); rx.set_ylabel("LUND / xsec", fontsize=8)
        rx.set_xlabel(xl, fontsize=9); rx.tick_params(labelsize=8)
        rx.text(0.02, 0.78, "   ".join(pulls), transform=rx.transAxes, fontsize=7)
    if len(targets) >= 2:
        r, c = divmod(len(axes_spec), ncol)
        axt = fig.add_subplot(outer[r, c]); axt.axis("off")
        # axt.text(0.0, 0.95, "Relative normalization (one LUND scale for every target)\n\n"
        #          f"{tex_label(a['pids'])} pooled / {tex_label(b['pids'])}, integrals over live cells:\n\n"
        #          f"    cross section   {rx_:.3f}\n    weighted LUND   {rg_:.3f}\n\n"
        #          "2 by construction (two pairings per event vs one),\n"
        #          "minus what each map's dead / pass-through cells hold.",
        #          transform=axt.transAxes, fontsize=9.5, va="top", family="monospace")
    fig.suptitle(f"Generated vs Measured cross sections -- 1-D projections", fontsize=11, y=0.995)
    out1 = f"{args.out}_1d.pdf"
    with PdfPages(out1) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
        if slow is not None:
            pdf.savefig(slow_1d_page(slow, targets[0], args, ynorm, r_lo, r_hi), bbox_inches="tight")
            plt.close("all")
    print(f"[1d] {out1}" + (" (page 2: the slower-particle target)" if slow is not None else ""))

    if args.fine_bins > 0:
        out_f = f"{args.out}_fine.pdf"
        figs = fine_pages(gen, unw, targets, slow, args.fine_bins)
        with PdfPages(out_f) as pdf:
            for fig in figs:
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
        print(f"[fine] {out_f} ({args.fine_bins} equal-width bins; pages 2+: -t' per W bin)")


def slow_1d_page(s, pair_t, args, ynorm, r_lo, r_hi):
    """Q2, W and |p_slow| projections of the slower-particle target, the
    weighted LUND (and the unweighted one, scaled), with a ratio panel. The Q2
    and W panels also draw the first pair target's cross section scaled to the
    slow target's integral: the two targets' (Q2, W) shapes side by side."""
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    yf = 1.0 / s["G"][s["live"]].sum() if ynorm else 1.0

    def proj(arr, axis, mask=None):
        a = arr if mask is None else np.where(mask, arr, 0.0)
        return a.sum(axis=tuple(x for x in range(a.ndim) if x != axis))

    fig = plt.figure(figsize=(12.8, 8.6))
    outer = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)
    spec = [(0, r"$Q^2$ [GeV$^2$]", r"$Q^2$"), (1, "$W$ [GeV]", "$W$"),
            (2, rf"$|p|$ of the {s['label']} [GeV]", rf"$|p|$ of the {s['label']}")]
    lab = s["label"]
    for ip, (axis, xl, title) in enumerate(spec):
        inner = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[divmod(ip, 2)],
                                        height_ratios=[3, 1.15], hspace=args.ratio_gap)
        ax = fig.add_subplot(inner[0]); rx = fig.add_subplot(inner[1], sharex=ax)
        edges = s["edges"][axis]; cc = 0.5 * (edges[:-1] + edges[1:])
        T = proj(s["D"], axis) * s["scale"] * yf
        TE = np.sqrt(proj(s["E"] ** 2, axis)) * s["scale"] * yf
        TF = proj(s["D"], axis, s["live"]) * s["scale"] * yf
        g = proj(s["G"], axis); G0, G1 = g * yf, g * yf ** 2
        if s["U"] is not None:
            u = proj(s["U"], axis); u = u * (G0.sum() / max(u.sum(), 1e-300))
            ax.step(edges, np.r_[u, u[-1]], where="post", color=GREY, lw=1.0, ls=":",
                    label="unweighted LUND (scaled)")
        if axis < 2 and np.allclose(pair_t["edges"][axis], edges):
            p = proj(pair_t["D"], axis)
            p = p * (T.sum() / max(p.sum(), 1e-300))
            ax.step(cc, p, where="mid", color="0.35", lw=1.2, ls="-.",
                    label=f"{tex_label(pair_t['pids'])} cross section, same integral")
        ax.fill_between(cc, T, step="mid", color=RED, alpha=0.10)
        ax.errorbar(cc, T, yerr=TE, fmt="none", ecolor=RED, elinewidth=1, capsize=2)
        ax.step(cc, T, where="mid", color=RED, lw=1.6, label=f"target, {lab}")
        unfit = 1.0 - TF.sum() / max(T.sum(), 1e-300)
        if unfit > 1e-3:
            ax.step(cc, TF, where="mid", color=RED, lw=1.0, ls="--", label="fitted cells only")
        ax.errorbar(cc, G0, yerr=np.sqrt(G1), fmt="o", ms=3.4, color=BLUE, label="weighted LUND")
        rx.axhline(1.0, color="0.3", lw=1.0)
        ok = T > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.where(ok, G0 / T, np.nan)
            re = np.where(ok, np.sqrt(G1 + TE ** 2) / T, np.nan)
        rx.errorbar(cc, rr, yerr=re, fmt="o", ms=3, color=BLUE)
        pull = ((G0 - T) / np.sqrt(G1 + TE ** 2))[ok]
        rx.text(0.02, 0.78, f"{lab}: rms pull {np.sqrt((pull ** 2).mean()):.2f}"
                + (f", {unfit:.0%} unfitted" if unfit > 1e-3 else ""),
                transform=rx.transAxes, fontsize=7)
        ax.set_xlim(edges[0], edges[-1]); ax.set_ylim(0, None)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylabel("entries / bin  (norm.)" if ynorm else "LUND entries / bin", fontsize=8.5)
        ax.tick_params(labelsize=8, labelbottom=False)
        if ip == 0:
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
        rx.set_ylim(r_lo, r_hi); rx.set_ylabel("LUND / target", fontsize=8)
        rx.set_xlabel(xl, fontsize=9); rx.tick_params(labelsize=8)
    fig.add_subplot(outer[1, 1]).axis("off")
    fig.suptitle(f"Generated vs the {lab} target -- 1-D projections", fontsize=11, y=0.995)
    return fig

def fine_pages(gen, unw, targets, slow, nfine):
    """Distribution shapes in equal-width bins, each a density (per unit x) of
    unit area, so the unequal (quantile) target bins no longer distort them.
    Points: the generated events (each accepted event counts once); thin
    steps: the target's per-bin integral / bin width; dotted: the --unweighted
    run (the proposal), if given. Faint lines: target bin edges -- a weight
    read per bin (Q2, W in hybrid mode) can step there, an interpolated one
    (M, -t', |p|) is continuous.

    Page 1: Q2 and W per EVENT (reaction kinematics, one entry per event, the
    single-entry target's projection), M per pair, -t' of the rest for each
    target in its own panel (pooled p pbar: the other proton; pp: the pbar),
    |p_slow| per event. Pages 2+: -t' of the rest per W bin of the target
    grid, summed over Q2 and M, one page per 4-D target -- the shape a
    projection over all W smears out."""
    from matplotlib.gridspec import GridSpec

    def inside(pts, edges):
        ok = np.ones(len(pts), bool)
        for d, e in enumerate(edges):
            ok &= (pts[:, d] >= e[0]) & (pts[:, d] < e[-1])
        return ok

    def density(x, fe):
        h = np.histogram(x, bins=fe)[0].astype(float)
        n = max(h.sum(), 1.0)
        return h / np.diff(fe) / n, np.sqrt(h) / np.diff(fe) / n

    def target_density(D, ce, axis, sel=None):
        A = D if sel is None else D[sel]
        T = A.sum(axis=tuple(a for a in range(A.ndim) if a != axis))
        return T / np.diff(ce) / max(T.sum(), 1e-300)

    def draw(ax, ce, x_gen, x_unw, Td, lab, st, nb):
        fe = np.linspace(ce[0], ce[-1], nb + 1)
        for e in ce[1:-1]:
            ax.axvline(e, color="0.88", lw=0.7, zorder=0)
        if x_unw is not None:
            u, _ = density(x_unw, fe)
            ax.stairs(u, fe, color=GREY, lw=1.0, ls=":", label="unweighted (proposal)")
        ax.stairs(Td, ce, color=st["tc"], lw=1.0, alpha=0.7, label=f"target, {lab}")
        g, ge = density(x_gen, fe)
        ax.errorbar(0.5 * (fe[:-1] + fe[1:]), g, yerr=ge, fmt=st["fmt"], ms=2.6,
                    color=st["gc"], mfc=st["mfc"], elinewidth=0.8, label=f"generated, {lab}")
        ax.set_xlim(ce[0], ce[-1]); ax.set_ylim(0, None)
        ax.tick_params(labelsize=8)

    def pair_name(t):
        return tex_label(t["pids"]) + (" pooled" if t["pids"][0] != t["pids"][1] else "")

    def rest_name(t):
        a, b = t["pids"]
        if a != b:
            return "the other proton" if a == 2212 or b == 2212 else "the rest"
        return r"the $\bar{p}$" if a == 2212 else "the rest"

    styles = [dict(tc=RED, gc=BLUE, fmt="o", mfc=BLUE),
              dict(tc="#d35400", gc="#1e8449", fmt="s", mfc="none")]
    figs = []

    # ---- page 1 ----
    ev_t = next((t for t in targets if t["pids"][0] == t["pids"][1]), targets[0])
    qe, we = ev_t["edges"][0], ev_t["edges"][1]

    def event_qw(a):
        q, w = np.asarray(a["Q2"], float), np.asarray(a["W"], float)
        ok = (q >= qe[0]) & (q < qe[-1]) & (w >= we[0]) & (w < we[-1])
        return q[ok], w[ok]

    gq, gw = event_qw(gen)
    uq, uw = event_qw(unw) if unw is not None else (None, None)
    four = [t for t in targets if t["D"].ndim == 4]
    panels = [("ev", 0), ("ev", 1), ("mass", None)] + [("tp", t) for t in four]
    if slow is not None:
        panels.append(("slow", None))
    ncol = 2
    nrow = int(np.ceil(len(panels) / ncol))
    fig = plt.figure(figsize=(6.4 * ncol, 3.6 * nrow))
    grid = GridSpec(nrow, ncol, figure=fig, hspace=0.45, wspace=0.26)
    for ip, (kind, arg) in enumerate(panels):
        ax = fig.add_subplot(grid[divmod(ip, ncol)])
        if kind == "ev":
            ce = ev_t["edges"][arg]
            draw(ax, ce, gq if arg == 0 else gw, None if unw is None else (uq if arg == 0 else uw),
                 target_density(ev_t["D"], ce, arg), "per event", styles[0], nfine)
            ax.set_title(r"$Q^2$ (per event)" if arg == 0 else "$W$ (per event)", fontsize=10, loc="left")
            ax.set_xlabel(r"$Q^2$ [GeV$^2$]" if arg == 0 else "$W$ [GeV]", fontsize=9)
        elif kind == "mass":
            for t, st in zip(targets, styles):
                ce = t["edges"][2]
                draw(ax, ce, t["P"][inside(t["P"], t["edges"]), 2],
                     None if t.get("PU") is None else t["PU"][inside(t["PU"], t["edges"]), 2],
                     target_density(t["D"], ce, 2), pair_name(t), st, nfine)
            ax.set_title("pair mass (per pair)", fontsize=10, loc="left")
            ax.set_xlabel("$M$ [GeV]", fontsize=9)
        elif kind == "tp":
            t = arg; st = styles[0] if t is targets[0] else styles[1]
            ce = t["edges"][3]
            draw(ax, ce, t["P"][inside(t["P"], t["edges"]), 3],
                 None if t.get("PU") is None else t["PU"][inside(t["PU"], t["edges"]), 3],
                 target_density(t["D"], ce, 3), pair_name(t), st, nfine)
            ax.set_title(f"$-t'$ of {rest_name(t)}, from {pair_name(t)} (all $W$)",
                         fontsize=10, loc="left")
            ax.set_xlabel(r"$-t'$ [GeV$^2$]", fontsize=9)
        else:
            ce = slow["edges"][2]
            draw(ax, ce, slow["P"][inside(slow["P"], slow["edges"]), 2],
                 None if slow.get("PU") is None else slow["PU"][inside(slow["PU"], slow["edges"]), 2],
                 target_density(slow["D"], ce, 2), slow["label"], styles[0], nfine)
            ax.set_title(rf"$|p|$ of the {slow['label']} (per event)", fontsize=10, loc="left")
            ax.set_xlabel("$|p|$ [GeV]", fontsize=9)
        ax.set_ylabel("density, unit area", fontsize=8.5)
        ax.legend(fontsize=6.5, loc="upper right", framealpha=0.9)
    fig.suptitle(f"Distribution shapes, {nfine} equal-width bins (faint lines: target bin edges)",
                 fontsize=11, y=0.995)
    figs.append(fig)

    # ---- pages 2+: -t' per W bin ----
    for t, st in zip(targets, styles):
        if t["D"].ndim != 4:
            continue
        ce, wedges = t["edges"][3], t["edges"][1]
        P = t["P"][inside(t["P"], t["edges"])]
        PU = None if t.get("PU") is None else t["PU"][inside(t["PU"], t["edges"])]
        nw = len(wedges) - 1
        nrow = int(np.ceil(nw / 2))
        fig = plt.figure(figsize=(12.8, 2.9 * nrow))
        grid = GridSpec(nrow, 2, figure=fig, hspace=0.55, wspace=0.22)
        for j in range(nw):
            ax = fig.add_subplot(grid[divmod(j, 2)])
            sel = (P[:, 1] >= wedges[j]) & (P[:, 1] < wedges[j + 1])
            selu = None if PU is None else (PU[:, 1] >= wedges[j]) & (PU[:, 1] < wedges[j + 1])
            draw(ax, ce, P[sel, 3], None if PU is None else PU[selu, 3],
                 target_density(t["D"], ce, 3, (slice(None), slice(j, j + 1))), pair_name(t), st, 40)
            ax.set_title(f"$W$ {wedges[j]:.2f}-{wedges[j+1]:.2f} GeV", fontsize=9, loc="left")
            ax.set_xlabel(r"$-t'$ [GeV$^2$]", fontsize=8)
            if j == 0:
                ax.legend(fontsize=6.5, loc="upper right", framealpha=0.9)
        fig.suptitle(f"$-t'$ of {rest_name(t)} from {pair_name(t)}, per $W$ bin (summed over "
                     r"$Q^2$ and $M$), 40 equal-width bins, unit area per panel",
                     fontsize=11, y=0.995)
        figs.append(fig)
    return figs


if __name__ == "__main__":
    main()
