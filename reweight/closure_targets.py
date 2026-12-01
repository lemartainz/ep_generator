"""
Closure of a WEIGHTED generator run against the targets its surfaces were
built from (build_pair_weight.py), for 4-D (Q2, W, M, -t') pair targets and
the 3-D (Q2, W, |p_slow|) slower-particle target alike.

Two comparisons, so a failure can be placed:

  generated vs PREDICTED -- the surfaces applied to the builder's own --gen
      sample (read back exactly as --stage1-from does: same interpolation,
      same pass-through and zero factors). This tests the GENERATOR: drawing
      from the same proposal it must reproduce that weighted histogram in
      every cell -- fitted, pass-through or empty alike -- up to statistics.
      Pulls far from 1 here mean the card, the surface lookup or the accept
      step is wrong, not the fit.

  generated vs TARGET -- what was asked for: D for a truth-level target,
      (D / R) x the --gen sample's own histogram for a reco-level one (the
      builder's construction). Only the cells the builder FITTED (the
      <name>_fitted mask in the surfaces file) are expected to close, and
      only as well as the fit did (its [closure] lines); pass-through cells
      are delivered uncorrected and are reported apart.

Each comparison uses ONE scale per target (the absolute rate is not the
generator's business): over the fitted cells for the target, over every
in-grid cell for the prediction. Pull = (G - s X) / sqrt(s X + s^2 var X),
with X's own error (the target's, or the prediction's sum of w^2) folded in.

    python closure_targets.py \\
        --gen ../local_runs/gen_truth_iter1_*.root \\
        --weights ../pair_weight_iter0.root \\
        --proposal ../gen_truth_12293_2M.root --min-gen 100 --mode hybrid \\
        --target 2212,-2212 ../xsec4d_Mppbar_pooled_iter0.npz \\
        --target 2212,2212  ../xsec4d_Mpp_iter0.npz \\
        --slow-target 2212 ../pslow_xsec_iter0.npz \\
        --out ../local_runs/closure_iter1.pdf

--proposal, --min-gen, --min-rec and --mode must be what the builder ran
with. Without --weights the prediction is the UNWEIGHTED proposal, which
checks the machinery itself: an unweighted run of the same card must close
against it.
"""

import argparse
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_pair_weight as bpw                                    # noqa: E402
from build_xsec_weight3d import read_prev_th3                      # noqa: E402
from truth_ntuple import load_truth                                # noqa: E402

import matplotlib                                                  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages               # noqa: E402

AX_LABEL = {"Q2": r"$Q^2$ [GeV$^2$]", "W": r"$W$ [GeV]", "M": r"$M$ [GeV]",
            "-t'": r"$-t'$ [GeV$^2$]", "|p_slow|": r"$|p_{slow}|$ [GeV]"}
C_GEN, C_TGT, C_PRED = "#1f3b73", "#c8553d", "#7a7a7a"


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def load_many(paths, tree):
    parts = [load_truth(p, tree, final_state=True) for p in paths]
    keys = set.intersection(*(set(p) for p in parts))
    out = {k: np.concatenate([np.atleast_1d(p[k]) for p in parts]) for k in keys}
    print(f"[gen] {len(paths)} file(s): {len(out['Q2']):,} events")
    return out


def make_targets(args, sample, quiet):
    """The builder's own Target objects on `sample` (its binning, -t', pass-through)."""
    sink = contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    kw = dict(interp=args.mode[1], m_target=bpw.M_PROTON)
    with sink:
        ts = [bpw.Target(s, sample, None, args.min_gen, args.min_rec, **kw)
              for s in args.target]
        ts += [bpw.Target(s, sample, None, args.min_gen, args.min_rec, kind="slow", **kw)
               for s in args.slow_target]
    return ts


def read_surfaces(path, targets):
    """Fitted factors and fitted masks, read back as --stage1-from does."""
    for t in targets:
        rd = bpw.read_prev_thn if t.ndim == 4 else read_prev_th3
        t.u[:t.ncell] = rd(path, t.name, t.edges).ravel()
        t.u[t.OUT_M] = bpw.read_prev_outside(path, t.name)
        t.mask_fitted = rd(path, t.name + "_fitted", t.edges) > 0.5


def truth_target(t):
    """Per-cell target and error on every non-empty cell: D, or (D / R) x G0."""
    if t.R is None:
        return t.D.copy(), t.E.copy()
    ok = (t.R > 0) & (t.G0 > 0) & (t.D > 0)
    T = np.where(ok, np.divide(t.D, t.R, out=np.zeros_like(t.D), where=t.R > 0) * t.G0, 0.0)
    rel2 = np.zeros_like(T)
    rel2[ok] = (t.E[ok] / t.D[ok]) ** 2 + 1.0 / t.R[ok] + 1.0 / t.G0[ok]
    return T, T * np.sqrt(rel2)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
def compare(G, X, X_var, scale_mask):
    """One scale over scale_mask; expected counts, pull and ratio per cell."""
    s = G[scale_mask].sum() / max(X[scale_mask].sum(), 1e-300)
    exp = s * X
    var = exp + s * s * X_var
    pull = np.divide(G - exp, np.sqrt(var), out=np.zeros_like(G), where=var > 0)
    return s, exp, pull


def summarize(G, exp, pull, cls, min_exp=25.0):
    """chi2/cell, rms pull, median |G/exp - 1| and shares over a cell class."""
    live = cls & ((exp > 0) | (G > 0))
    if not live.any():
        return None
    p = pull[live]
    big = live & (exp >= min_exp)
    return dict(n=int(live.sum()), chi2=float((p ** 2).mean()), rms=float(np.sqrt((p ** 2).mean())),
                maxp=float(np.abs(p).max()),
                med=float(np.median(np.abs(G[big] / exp[big] - 1))) if big.any() else np.nan,
                n_big=int(big.sum()), gshare=float(G[live].sum()), eshare=float(exp[live].sum()))


def fmt(row, total_g, total_e):
    if row is None:
        return "--"
    return (f"{row['n']:5d} cells  chi2/cell {row['chi2']:6.2f}  rms pull {row['rms']:5.2f}  "
            f"max|pull| {row['maxp']:5.1f}  med|G/exp-1| {row['med']:.3f} ({row['n_big']} cells "
            f">= 25)  G share {row['gshare'] / total_g:6.1%} vs expected {row['eshare'] / total_e:6.1%}")


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def project(A, mask, keep):
    a = np.where(mask, A, 0.0)
    other = tuple(i for i in range(A.ndim) if i not in keep)
    return a.sum(axis=other)


def ratio_points(ax, x, G, exp, color, label=None, ms=3):
    ok = exp > 0
    r = np.divide(G, exp, out=np.full_like(G, np.nan), where=ok)
    e = np.divide(np.sqrt(np.maximum(G, 0)), exp, out=np.full_like(G, np.nan), where=ok)
    ax.errorbar(x[ok], r[ok], yerr=e[ok], fmt="o", ms=ms, color=color, label=label, lw=1)


def page_projections(pdf, t, G, expT, expP, fitted, live, title):
    nax = t.ndim
    fig, axs = plt.subplots(2, nax, figsize=(4.2 * nax, 6.0), sharex="col",
                            gridspec_kw=dict(height_ratios=(3, 1.3), hspace=0.06))
    for d in range(nax):
        e = t.edges[d]
        x = 0.5 * (e[:-1] + e[1:])
        g = project(G, fitted, (d,))
        tt = project(expT, fitted, (d,))
        pp = project(expP, fitted, (d,)) if expP is not None else None
        a, r = axs[0, d], axs[1, d]
        a.stairs(tt, e, color=C_TGT, lw=1.6, label="target (scaled)")
        if pp is not None:
            a.stairs(pp, e, color=C_PRED, lw=1.2, ls="--", label="predicted (surfaces x proposal)")
        a.errorbar(x, g, yerr=np.sqrt(g), fmt="o", ms=3.5, color=C_GEN, label="generated", lw=1)
        a.set_ylim(bottom=0)
        r.axhline(1, color="k", lw=0.8)
        ratio_points(r, x, g, tt, C_TGT, "gen / target")
        if pp is not None:
            ratio_points(r, x + 0.15 * np.diff(e).min(), g, pp, C_PRED, "gen / predicted", ms=2.5)
        r.set_ylim(0.8, 1.2)
        r.set_xlabel(AX_LABEL.get(t.axis_names[d], t.axis_names[d]))
        if d == 0:
            a.set_ylabel("entries (fitted cells)")
            r.set_ylabel("ratio")
            a.legend(fontsize=8, frameon=False)
            r.legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(title, fontsize=11)
    pdf.savefig(fig)
    plt.close(fig)


def page_maps(pdf, t, G, expT, expP, pullT, pullP, fitted, live, title):
    fig, axs = plt.subplots(1, 3, figsize=(19, 6.5), gridspec_kw=dict(width_ratios=(1.7, 1, 1)))
    live = live & ((expP > 0) | (G > 0))           # cells with anything in them
    g = project(G, fitted, (0, 1))
    tt = project(expT, fitted, (0, 1))
    r = np.divide(g, tt, out=np.full_like(g, np.nan), where=tt > 0)
    qe, we = t.edges[0], t.edges[1]
    im = axs[0].pcolormesh(we, qe, r, cmap="RdBu_r", vmin=0.8, vmax=1.2)
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            if np.isfinite(r[i, j]):
                axs[0].text(0.5 * (we[j] + we[j + 1]), 0.5 * (qe[i] + qe[i + 1]), f"{r[i, j]:.2f}",
                            ha="center", va="center", fontsize=6.5, rotation=90)
    fig.colorbar(im, ax=axs[0], label="generated / target (fitted cells)")
    axs[0].set_xlabel(AX_LABEL["W"]); axs[0].set_ylabel(AX_LABEL["Q2"])
    bins = np.linspace(-5, 5, 41)
    xs = np.linspace(-5, 5, 200)
    for a, p, m, lab in ((axs[1], pullT, fitted, "generated vs target, fitted cells"),
                         (axs[2], pullP, live, "generated vs predicted, all in-grid cells")):
        if p is None:
            a.set_visible(False)
            continue
        v = p[m]
        v = v[np.isfinite(v)]
        a.hist(np.clip(v, -4.99, 4.99), bins=bins, color=C_GEN, alpha=0.75)
        a.plot(xs, len(v) * np.diff(bins)[0] * np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi),
               color="k", lw=1, label="unit Gaussian")
        a.set_title(f"{lab}\nmean {v.mean():.2f}, rms {v.std():.2f}, {len(v)} cells", fontsize=9)
        a.set_xlabel("pull (clipped at ±5)")
        a.legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    pdf.savefig(fig)
    plt.close(fig)


def pages_detail(pdf, t, G, expT, expP, fitted, axis, title, ncol=5):
    """Per Q2 bin: a panel per W bin along `axis`, fitted cells only."""
    qe, we, e = t.edges[0], t.edges[1], t.edges[axis]
    x = 0.5 * (e[:-1] + e[1:])
    g4 = project(G, fitted, (0, 1, axis))
    t4 = project(expT, fitted, (0, 1, axis))
    p4 = project(expP, fitted, (0, 1, axis)) if expP is not None else None
    for i in range(len(qe) - 1):
        cols = [j for j in range(len(we) - 1) if t4[i, j].sum() > 0]
        if not cols:
            continue
        nrow = int(np.ceil(len(cols) / ncol))
        fig = plt.figure(figsize=(3.4 * ncol, 4.0 * nrow))
        # spectrum, ratio, spacer per row, so a W title clears the ratio panel above
        gs = fig.add_gridspec(3 * nrow, ncol, height_ratios=[3, 1.2, 0.75] * nrow,
                              hspace=0.08, wspace=0.28)
        for n, j in enumerate(cols):
            rr, cc = divmod(n, ncol)
            a = fig.add_subplot(gs[3 * rr, cc])
            r = fig.add_subplot(gs[3 * rr + 1, cc], sharex=a)
            a.stairs(t4[i, j], e, color=C_TGT, lw=1.4)
            if p4 is not None:
                a.stairs(p4[i, j], e, color=C_PRED, lw=1.0, ls="--")
            a.errorbar(x, g4[i, j], yerr=np.sqrt(g4[i, j]), fmt="o", ms=2.5, color=C_GEN, lw=0.8)
            a.set_ylim(bottom=0)
            a.tick_params(labelbottom=False, labelsize=7)
            a.set_title(f"W {we[j]:.2f}-{we[j + 1]:.2f}", fontsize=8)
            r.axhline(1, color="k", lw=0.7)
            ratio_points(r, x, g4[i, j], t4[i, j], C_TGT, ms=2)
            if p4 is not None:
                ratio_points(r, x, g4[i, j], p4[i, j], C_PRED, ms=1.5)
            r.set_ylim(0.6, 1.4)
            r.tick_params(labelsize=7)
            if rr == nrow - 1:
                r.set_xlabel(AX_LABEL.get(t.axis_names[axis], t.axis_names[axis]), fontsize=8)
        fig.suptitle(f"{title}: Q$^2$ {qe[i]:.2f}-{qe[i + 1]:.2f} GeV$^2$ — points generated, "
                     "solid target, dashed predicted (fitted cells)", fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Weighted generator run vs its targets.")
    ap.add_argument("--gen", nargs="+", required=True,
                    help="the weighted run's truth ntuple(s) (.root) or LUND file(s)")
    ap.add_argument("--tree", default="truth")
    ap.add_argument("--weights", default=None,
                    help="the surfaces file the run used (build_pair_weight.py --out)")
    ap.add_argument("--proposal", required=True, help="the builder's --gen sample")
    ap.add_argument("--target", action="append", nargs="+", default=[], metavar="ARG",
                    help="as build_pair_weight.py --target")
    ap.add_argument("--slow-target", action="append", nargs="+", default=[], metavar="ARG",
                    help="as build_pair_weight.py --slow-target")
    ap.add_argument("--min-gen", type=float, default=400.0, help="as the builder ran")
    ap.add_argument("--min-rec", type=float, default=25.0, help="as the builder ran")
    ap.add_argument("--mode", type=bpw.parse_mode, default=bpw.parse_mode("interp"),
                    help="as the builder ran: interp, bin, hybrid or a per-axis list")
    ap.add_argument("--no-detail", action="store_true", help="skip the per-(Q2, W) pages")
    ap.add_argument("--out", required=True, help="output PDF")
    args = ap.parse_args()
    if not args.target and not args.slow_target:
        raise SystemExit("give at least one --target or --slow-target")

    prop = load_truth(args.proposal, args.tree, final_state=True)
    n_prop = len(prop["Q2"])
    print(f"[proposal] {args.proposal}: {n_prop:,} events")
    P_t = make_targets(args, prop, quiet=False)
    if args.weights:
        read_surfaces(args.weights, P_t)
        dead = np.zeros(n_prop, dtype=bool)
        for t in P_t:
            dead |= t.dead_events(n_prop)
        with np.errstate(divide="ignore"):
            w = bpw.event_weights(P_t, n_prop, ~dead)
        print(f"[predict] surfaces {args.weights} on the proposal: {int((w > 0).sum()):,} "
              f"events with w > 0; Kish effective N {w.sum() ** 2 / (w ** 2).sum():,.0f}")
    else:
        w = np.ones(n_prop)
        for t in P_t:
            t.mask_fitted = t.fitted
        print("[predict] no --weights: prediction = the UNWEIGHTED proposal")

    gen = load_many(args.gen, args.tree)
    G_t = make_targets(args, gen, quiet=True)
    del prop

    lines = [f"generated: {', '.join(os.path.basename(p) for p in args.gen)} "
             f"({len(gen['Q2']):,} events)",
             f"surfaces: {args.weights or '(none: unweighted prediction)'}; proposal "
             f"{os.path.basename(args.proposal)} ({n_prop:,} events), min-gen {args.min_gen:g}", ""]
    with PdfPages(args.out) as pdf:
        results = []
        for tp, tg in zip(P_t, G_t):
            G = tg.G0
            T, T_err = truth_target(tp)
            sel = tp.inside
            P = np.bincount(tp.flat[sel], weights=w[tp.ev[sel]], minlength=tp.ncell).reshape(tp.shape)
            P_var = np.bincount(tp.flat[sel], weights=w[tp.ev[sel]] ** 2,
                                minlength=tp.ncell).reshape(tp.shape)
            zero = tp.D <= 0
            fitted = tp.mask_fitted & ~zero
            free = ~zero & ~fitted
            live = np.ones_like(fitted)
            sT, expT, pullT = compare(G, T, T_err ** 2, fitted)
            sP, expP, pullP = compare(G, P, P_var, live)
            gT, eT = G.sum(), expT.sum()
            gP, eP = G.sum(), expP.sum()
            out_share = 1 - tg.inside.mean()
            lines += [f"== {tp.label} ({'reco-level: (D/R) x proposal' if tp.R is not None else 'truth-level'}"
                      f", {tp.ndim}-D, {G.sum():,.0f} generated entries in the grid, "
                      f"{out_share:.1%} outside it)",
                      "  generated vs TARGET (scale over fitted cells)",
                      "    fitted        " + fmt(summarize(G, expT, pullT, fitted), gT, eT),
                      "    pass-through  " + fmt(summarize(G, expT, pullT, free), gT, eT),
                      f"    empty in data   {int(zero.sum())} cells hold {G[zero].sum() / max(gT, 1):.2%} "
                      "of the generated entries (with surfaces, only interpolation bleed should land here)",
                      "  generated vs PREDICTED (scale over all cells) -- the generator test",
                      "    fitted        " + fmt(summarize(G, expP, pullP, fitted), gP, eP),
                      "    pass-through  " + fmt(summarize(G, expP, pullP, free), gP, eP),
                      "    empty in data " + fmt(summarize(G, expP, pullP, zero), gP, eP), ""]
            results.append((tp, G, expT, expP, pullT, pullP, fitted, live))

        print("\n".join(lines))
        fig = plt.figure(figsize=(16, 0.24 * len(lines) + 1))
        fig.text(0.01, 0.99, "\n".join(lines), va="top", family="monospace", fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        for tp, G, expT, expP, pullT, pullP, fitted, live in results:
            ttl = f"{tp.label}: {'reco-level' if tp.R is not None else 'truth-level'} target"
            page_projections(pdf, tp, G, expT, expP, fitted, live, ttl)
            page_maps(pdf, tp, G, expT, expP, pullT, pullP, fitted, live, ttl)
            if not args.no_detail:
                for axis in range(2, tp.ndim):
                    pages_detail(pdf, tp, G, expT, expP, fitted, axis, ttl)
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
