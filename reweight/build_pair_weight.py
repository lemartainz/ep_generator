"""
Build the generator's PAIR-MASS weights w(Q2, W, M_AB), one TH3D per species
pair, fitted jointly so that the accepted events reproduce several measured
pair-mass distributions at once.

Why not xsec_weight
-------------------
xsec_weight reshapes M_X, the mass of the intermediate from the first vertex.
In the generator that is exact (it reads the truth 4-vector). In DATA it is
not observable: e p -> e' p p pbar has two protons and nothing says which one
came from X, so the measured M(p pbar) is either one pairing (a guess) or
BOTH pairings pooled -- and the "true" M_X would have to be unfolded from the
pooled one by subtracting the wrong-pairing shape, which goes negative in
the tails.

The pair weights sidestep this. The generator evaluates each surface on
EVERY (A, B) pair in the final state and multiplies the factors (see
EventWeighter::acceptPairs). For `2212 -2212` that is two factors per event,
M(p1 pbar) and M(p2 pbar) -- exactly how the pooled histogram is filled --
and for `2212 2212` one, M(p1 p2). Both observables are symmetric under
p1 <-> p2, so the target is a directly measured, sideband-subtracted
distribution and no pairing is ever chosen. Together the pooled M(p pbar)
and M(p p) pin down the three-body Dalitz distribution in each (Q2, W) cell.

Why the surfaces have to be fitted together
-------------------------------------------
With several entries per event a per-bin ratio d/g is NOT the answer: the
two M(p pbar) entries of one event share one accept probability, and
M(p p) is kinematically tied to them. So the per-event weight

    w_e = u(Q2, W, m_1) * u(Q2, W, m_2) * v(Q2, W, m_pp)

is FITTED on the generator's own sample: the log-factors of every fitted
cell of every surface are the parameters, and

    chi2 = sum_s sum_cells (H_s - lambda_s T_s)^2 / sigma^2 + prior

is minimized (L-BFGS, analytic gradient), where H_s is the sample's
weighted histogram, T_s the target, lambda_s a per-surface scale (the
absolute rate is not the generator's business) and sigma combines the
target's error with the sample's own. The closure printed at the end is
the fit residual; the generator, drawing from the same proposal, inherits
it up to statistics.

A chi2 fit rather than iterative proportional fitting (raking) because the
two targets are measured with noise and are not guaranteed to be jointly
reachable by a product of per-pairing factors -- near the kinematic edge
they routinely are not, by a few sigma -- and raking then diverges (one
factor to infinity, its partner to zero, the product finite), which wrecks
the max = 1 normalization. The fit settles on the compromise the errors
justify. The weak prior (--prior) pins the one flat direction of the
product form, u -> c u, v -> v / c^2, at "least correction".

A fourth axis: -t' of the rest of the event
-------------------------------------------
A target may also be 4-D, (Q2, W, M_AB, -t'), with -t' that of everything
the pair leaves out (the scattered electron aside): for e p -> e' p p pbar
the proton a (p pbar) pair leaves out, or the pbar for the (p p) pair.
That is the t the analysis bins its acceptance in ("each pooled entry's
own t"), so it is measured for every pairing without choosing one, and the
product over pairings stays symmetric in the two protons:

    w_e = u(Q2, W, m_1, t'_2) * u(Q2, W, m_2, t'_1) * v(Q2, W, m_pp, t'_pbar)

-t' = -t - (-t_min(Q2, W, M_AB)) keeps the grid rectangular: every
(Q2, W, M) column starts at 0 instead of at an M-dependent -t_min. The
surface is written as a 4-D THnD and read by EventWeighter with a
quadrilinear lookup; -t' outside the grid is passed through like M. The
surfaces are fitted RELATIVE to the --gen run, so the weighted run must use
the same card, t_slope / u_fraction included. A slope near the data's in
that card is the cheap choice: the surfaces then only correct what is left,
and the accept rate stays high. With t_slope 0 they carry the whole t'
dependence, product of three factors, and most events are rejected.

Truth-level vs reco-level targets
---------------------------------
    --target 2212,-2212 D.npz          truth-level: the accepted TRUTH
                                       distribution is driven onto D
    --target 2212,-2212 D.npz R.npz    reco-level: R is the RECONSTRUCTED
                                       sim of the same run as --gen, on
                                       D's grid; the truth distribution is
                                       driven onto (D / R) x (its own
                                       histogram), i.e. the per-cell data /
                                       sim correction is applied at truth
                                       level. Iterate with --prev, as
                                       build_weight_func.py does, until
                                       D / R -> 1.

D and R are the npz files the analysis notebook writes (keys 'counts',
'edges', 'varnames'; 3-D, axes Q2, W, M). Negative sideband-subtracted
bins are clipped to zero. Each target may sit on its own grid.

Workflow
--------
    1. run the generator UNWEIGHTED -> events_unweighted.lund. The LUND is
       all the proposal sample this builder needs: both p pbar pairings and
       the p p mass are symmetric in the two protons, and Q2, W come from
       the electron. (A `truth_ntuple:` .root works too and is smaller and
       faster to read; it is only REQUIRED for xsec_weight, which needs the
       truth M_X.)
    2. python build_pair_weight.py \\
           --target 2212,-2212 ../subtracted_Mppbar_pooled.npz \\
           --target 2212,2212  ../subtracted_Mpp.npz \\
           --gen ../events_unweighted.lund --out ../pair_weight.root
    3. add the two `pair_weight:` lines it prints to input.txt, rerun
       -> events_pair.lund
    4. python plot_xsec_closure.py --gen ../events_pair.lund \\
           --xsec ../subtracted_Mppbar_pooled.npz --pair 2212,-2212 \\
           --weight ../pair_weight.root --weight-name w_pair_2212_-2212_fitted \\
           --out ../pair_closure_ppbar.pdf
       (and the same for 2212,2212)

Interpolated, and fitted that way
---------------------------------
By default (--mode interp) the generator reads each surface with
TH3::Interpolate -- trilinear between bin centers, clamped into the hull
of the centers -- so the weight is continuous in Q2, W and M and the
accepted events carry no steps at the cell edges. A per-bin surface would
imprint the (Q2, W) grid on every projection. Because the surfaces are
FITTED, the interpolation is part of the model: the parameters are the
factors at the bin centers, and every entry's factor in the chi2 is the
same blend of its eight surrounding nodes the generator will form. The
closure is therefore exact for the interpolated lookup, which is not the
case for a per-bin ratio read interpolated afterwards. --mode bin fits
and reads per bin; the generator's `pair_weight_mode` must match.

The mode can also be set per axis. --mode hybrid (= bin,bin,interp,interp
over Q2, W, M or |p|, -t') reads the (Q2, W) grid per bin and blends only
along M, -t' and |p|. Interpolating in W ties a wide bin at the reaction
threshold to its neighbour: phase space vanishes at threshold, so the
events of the first W bin sit above its center and take most of their
weight from the next node, and the fit cannot set that bin on its own.
Per bin in (Q2, W) that bin is free, while the M, -t' and |p| shapes the
events carry inside each cell stay continuous.

What happens outside the fitted cells
-------------------------------------
With several entries per event, "no information" and "nothing there" have
to be kept apart, because a zero on ONE pairing kills the whole event --
including its other pairing, which the data's pooled histogram still
counts. So:

    target == 0 in a cell     -> factor 0: the data says nothing lives
                                 there, and rejecting the event is right
    M outside the grid, or a  -> factor 1 (fixed, never updated): the
    cell below --min-gen /       surface has nothing to say, the entry is
    --min-rec                    passed through and only the event's OTHER
                                 factors weight it. These cells are
                                 written as unfitted (a <name>_fitted mask
                                 TH3D sits next to each surface) and the
                                 share of the target they hold is printed.
    Q2 or W outside the grid  -> factor 0: outside the analysis domain,
                                 as for xsec_weight.

The pass-through factor is stored in the TH3D's under/overflow bins along
M, so the generator reads it with the same per-bin lookup. --min-gen
defaults from --target-accuracy as in build_xsec_weight3d.py. Ratio clips
are deliberately not offered: they break the closure permanently.

A slower-particle factor: --slow-target
---------------------------------------
The pair targets fix each pair's (Q2, W, M[, -t']) but not how the two
protons of one event share the momentum transfer -- (slow, fast) against
(medium, medium) -- which then stays whatever the proposal's t_slope made it,
and the slow-proton acceptance depends on exactly that. A truth-level test
(flat proposal -> a t_slope 1.8 truth, 4-D pair targets matched exactly) left
the slower proton's |p| x1.7 off at 0.3-0.5 GeV; adding a target on the
slower proton's |p| in (Q2, W) brought it within ~10% and also fixed the
cos theta_CM edge bins the 1 GeV^2 -t' bins smear. The faster proton's |p|
barely helps.

    --slow-target 2212 S.npz [R.npz] [name]

adds one more factor per event, s(Q2, W, |p| of the slower 2212), fitted
JOINTLY with the pair surfaces (one entry per event, same chi2, same
normalization and electron-stage table) and written as a TH3D with the
pass-through factor in its |p| under/overflow bins. S.npz is a 3-D
(Q2, W, |p_slow|) histogram on the pair targets' Q2 and W edges; the
generator reads it with

    slow_p_weight: <out.root> <name> 2212

next to the pair_weight lines (it must come from the same file).

Two-stage accept: A(Q2, W) at electron time
-------------------------------------------
The product is normalized to ONE global maximum, which is what keeps the
accepted distribution right -- and every rejection after it has already
paid for the full decay chain. Normalizing each (Q2, W) cell to its own
maximum instead is fast but wrong: it rescales the cells against each other
by (global max) / (cell max). The builder therefore also writes

    A(Q2, W) = min(1, --stage1-margin x the largest event weight the sample
               realizes in that (Q2, W) cell)

as a TH2D `w_pair_stage1` into --out, and prints a `pair_weight_stage1:`
line. The generator keeps the electron with probability A as soon as Q2 and
W exist, before anything decays, and the pair stage then keeps w / A. The
two together keep w -- the global-max distribution -- while full decay
chains are built only at the per-cell rate. A cell with fewer than
--stage1-min-events sample events gets A = 1 (no early rejection on a max
it cannot see); outside the grid A = 0, where every surface is zero anyway.
An event whose w exceeds its cell's A is under-generated by A / w; the
held-out half of the sample estimates how much of the rate that costs, and
the generator counts such events. --stage1-from adds the table to surfaces
already fitted, without refitting.
"""

import argparse
import itertools
import os
import shutil
import sys
import time

import numpy as np
import ROOT
from array import array as _darr
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import xsec                                                         # noqa: E402
from build_weight_func import _archive_copy                         # noqa: E402
from build_xsec_weight3d import read_prev_th3                       # noqa: E402
from truth_ntuple import (load_truth, pair_masses, pair_entries, parse_pids,  # noqa: E402
                          pair_label, slow_momenta)

AXIS_NAMES = ("Q2", "W", "M", "-t'")
M_PROTON = 0.93827208816
STAGE1_NAME = "w_pair_stage1"


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def read_prev_outside(path, name):
    """The previous surface's pass-through factor (M under/overflow bins)."""
    tf = ROOT.TFile(path)
    h = tf.Get(name)
    if not h:
        v = 1.0
    elif h.InheritsFrom("THnBase"):
        v = float(h.GetBinContent(_darr("i", [1, 1, 0, 1])))
    else:
        v = float(h.GetBinContent(1, 1, 0))
    tf.Close()
    return v


def read_prev_thn(path, name, edges):
    """Load a previous cumulative 4-D THnD, checking the grid matches exactly."""
    if not os.path.exists(path):
        raise SystemExit(f"--prev: file not found: {path}")
    tf = ROOT.TFile(path)
    h = tf.Get(name)
    if not h or not h.InheritsFrom("THnBase") or h.GetNdimensions() != len(edges):
        tf.Close()
        raise SystemExit(f"--prev: no {len(edges)}-D THnD named '{name}' in {path}")
    for d, e in enumerate(edges):
        ax = h.GetAxis(d)
        got = np.array([ax.GetBinLowEdge(i + 1) for i in range(ax.GetNbins())]
                       + [ax.GetBinUpEdge(ax.GetNbins())])
        if len(got) != len(e) or not np.allclose(got, e):
            tf.Close()
            raise SystemExit(f"--prev: axis {AXIS_NAMES[d]} of '{name}' differs from "
                             "the current grid; reweight iterations must share binning.")
    shape = tuple(len(e) - 1 for e in edges)
    out = np.zeros(shape)
    for idx in np.ndindex(shape):
        out[idx] = h.GetBinContent(_darr("i", [i + 1 for i in idx]))
    tf.Close()
    return out


def load_hist(path, tag, units_arg=None):
    """A 3-D (Q2, W, M) or 4-D (Q2, W, M, -t') npz (counts, edges[, varnames,
    units]) -> (bin yield, edges)."""
    if not os.path.exists(path):
        raise SystemExit(f"{tag}: file not found: {path}")
    z = np.load(path, allow_pickle=True)
    for k in ("counts", "edges"):
        if k not in z:
            raise SystemExit(f"{tag} {path}: missing '{k}' (has {list(z.keys())})")
    edges = [np.asarray(e, dtype=float) for e in z["edges"]]
    if len(edges) not in (3, 4):
        raise SystemExit(f"{tag} {path}: expected a 3-D (Q2, W, M) or 4-D "
                         f"(Q2, W, M, -t') histogram, got {len(edges)}-D.")
    H = np.asarray(z["counts"], dtype=float)
    if H.shape != tuple(len(e) - 1 for e in edges):
        raise SystemExit(f"{tag} {path}: counts shape {H.shape} does not match "
                         f"edges {[len(e)-1 for e in edges]}.")
    names = ([str(v) for v in z["varnames"]] if "varnames" in z
             else list(AXIS_NAMES[:len(edges)]))
    n_neg = int((H < 0).sum())
    H = np.clip(H, 0.0, None)
    # per-bin error: the notebook's sideband propagation if present, else
    # Poisson on the (clipped) counts
    if "errors" in z and np.shape(z["errors"]) == H.shape:
        E = np.abs(np.asarray(z["errors"], dtype=float))
        err_src = "file"
    else:
        E = np.sqrt(H)
        err_src = "sqrt(N)"
    units = units_arg or (str(z["units"]) if "units" in z else None)
    print(f"[{tag}] {path}: vars={names} grid="
          f"{'x'.join(str(len(e)-1) for e in edges)} total={H.sum():.0f}"
          + (f" (clipped {n_neg} negative bins)" if n_neg else "")
          + f" errors={err_src}" + (f" units={units}" if units else ""))
    return H, E, edges, units


def cell_index(x, edges):
    """Bin index of x on `edges`, -1 outside. Mirrors Surface::inRange (strict
    at both ends) plus TAxis::FindBin."""
    i = np.searchsorted(edges, x, side="right") - 1
    ok = (x > edges[0]) & (x < edges[-1])
    return np.where(ok, i, -1)


def interp_nodes_1d(x, edges):
    """Lower node index and fraction for linear interpolation between bin
    CENTERS, clamped into the hull -- what TH3::Interpolate does per axis
    once the generator has clamped the point (PairSurface::lookup)."""
    c = 0.5 * (edges[:-1] + edges[1:])
    n = len(c)
    if n == 1:
        return np.zeros(len(x), int), np.zeros(len(x))
    xc = np.clip(x, c[0], c[-1])
    j = np.clip(np.searchsorted(c, xc, side="right") - 1, 0, n - 2)
    t = np.clip((xc - c[j]) / (c[j + 1] - c[j]), 0.0, 1.0)
    return j, t


MODE_AXES = ("Q2", "W", "M", "-t'")
MODE_ALIASES = {"interp": ("interp",) * 4, "bin": ("bin",) * 4,
                "hybrid": ("bin", "bin", "interp", "interp")}


def parse_mode(text):
    """The lookup mode, per axis in the surface order (Q2, W, M or |p|, -t'):
    'interp', 'bin', 'hybrid' (= bin,bin,interp,interp), or an explicit
    comma list of 'interp'/'bin', 4 entries (a 3-D surface uses the first
    3). Returns (the card string, tuple of 4 bools: True = interpolate)."""
    text = text.strip()
    if text in MODE_ALIASES:
        parts = MODE_ALIASES[text]
    else:
        parts = tuple(p.strip() for p in text.split(","))
        if len(parts) != 4 or any(p not in ("interp", "bin") for p in parts):
            raise argparse.ArgumentTypeError(
                f"mode {text!r}: give interp, bin, hybrid or four comma-separated "
                f"interp/bin entries for ({', '.join(MODE_AXES)})")
    card = text if text in MODE_ALIASES else ",".join(parts)
    return card, tuple(p == "interp" for p in parts)


def interp_nodes_nd(coords, edges, shape, interp_axes=None):
    """(n, 2^k) flat node indices and (n, 2^k) multilinear weights, k the
    number of interpolated axes: trilinear for (Q2, W, M) -- TH3::Interpolate
    -- and quadrilinear for (Q2, W, M, -t'), which EventWeighter's
    PairSurface forms itself with the same clamping. An axis read per bin
    (interp_axes[d] False) contributes its own cell index and no blend --
    EventWeighter's mixed lookup (PairSurface::lookupMixed)."""
    d = len(shape)
    interp_axes = (True,) * d if interp_axes is None else tuple(interp_axes[:d])
    idx, frac = [], []
    for v, e, n, on in zip(coords, edges, shape, interp_axes):
        if on:
            j, t = interp_nodes_1d(v, e)
        else:
            j = np.clip(np.searchsorted(e, v, side="right") - 1, 0, n - 1)
            t = np.zeros(len(v))
        idx.append(j)
        frac.append(t)
    nodes, lam = [], []
    for corner in itertools.product(*(((0, 1) if on else (0,)) for on in interp_axes)):
        ijk = tuple(np.minimum(i + c, n - 1) for i, c, n in zip(idx, corner, shape))
        nodes.append(np.ravel_multi_index(ijk, shape))
        weight = np.ones(len(idx[0]))
        for f, c in zip(frac, corner):
            weight = weight * (f if c else 1 - f)
        lam.append(weight)
    return np.stack(nodes, axis=1), np.stack(lam, axis=1)


def interp_nodes_3d(q2, w, m, edges, shape):
    """(n, 8) flat node indices and (n, 8) trilinear weights."""
    return interp_nodes_nd((q2, w, m), edges, shape)


class Target:
    """One pair-mass target: its grid, its data, and the sample's entries."""

    def __init__(self, spec, gen, units_arg, min_gen, min_rec, interp=True,
                 m_target=M_PROTON, kind="pair"):
        # spec = [pids, D.npz, (R.npz), (name)]; for kind 'slow' [pid, ...]
        self.kind = kind
        if kind == "slow":
            if len(spec) < 2:
                raise SystemExit("--slow-target needs at least '<pid> <S.npz>'")
            try:
                self.pid_a = self.pid_b = int(spec[0])
            except ValueError:
                raise SystemExit(f"--slow-target: bad pid {spec[0]!r}; expected e.g. 2212")
            self.label = f"slower {pair_label(self.pid_a, self.pid_a).split()[0]}"
            self.name = f"w_slowp_{self.pid_a}"
            self.axis_names = ("Q2", "W", "|p_slow|")
        else:
            if len(spec) < 2:
                raise SystemExit("--target needs at least '<pidA,pidB> <D.npz>'")
            self.pid_a, self.pid_b = parse_pids(spec[0])
            self.label = pair_label(self.pid_a, self.pid_b)
            self.name = f"w_pair_{self.pid_a}_{self.pid_b}"
            self.axis_names = AXIS_NAMES
        d_path, r_path = spec[1], None
        for tok in spec[2:]:
            if tok.endswith(".npz"):
                r_path = tok
            else:
                self.name = tok

        tag = f"{'slow-target' if kind == 'slow' else 'target'} {self.label}"
        D, E, self.edges, units = load_hist(d_path, tag, units_arg)
        self.ndim = len(self.edges)
        # A measured histogram is per-bin COUNTS (an integral); only a
        # cross-section-like density needs the bin volume folded in.
        self.D = xsec.to_bin_yield(D, self.edges, units or "integral", tag)
        self.E = xsec.to_bin_yield(E, self.edges, units or "integral", tag)
        self.shape = self.D.shape
        self.ncell = self.D.size

        self.R = None
        if r_path:
            R, _, r_edges, _ = load_hist(r_path, f"rec {self.label}")
            if len(r_edges) != self.ndim:
                raise SystemExit(f"rec {r_path}: {len(r_edges)}-D, but the target "
                                 f"{d_path} is {self.ndim}-D.")
            if any(not np.allclose(a, b) for a, b in zip(r_edges, self.edges)):
                raise SystemExit(f"rec {r_path}: bin edges differ from the "
                                 f"target {d_path}; D and R must share a grid.")
            self.R = R

        # --- the sample's entries on this grid ---
        # Every entry gets an index into the EXTENDED factor array
        # [cells..., OUT_M, OUT_QW]: in-grid entries point at their cell,
        # entries with M (or -t') outside the grid at the fixed pass-through
        # factor, Q2/W-outside entries at the fixed zero. A 4-D target's last
        # axis is -t' of the rest of the event (truth_ntuple.pair_entries).
        if kind == "slow":
            if self.ndim != 3:
                raise SystemExit(f"{tag}: the slower-particle target must be 3-D "
                                 f"(Q2, W, |p|), got {self.ndim}-D.")
            ev, m, per_event = slow_momenta(gen, self.pid_a)   # m is |p_slow| here
        elif self.ndim == 4:
            ev, m, tp, per_event = pair_entries(gen, self.pid_a, self.pid_b, m_target)
        else:
            ev, m, per_event = pair_masses(gen, self.pid_a, self.pid_b)
        if len(ev) == 0:
            raise SystemExit(f"no ({self.pid_a}, {self.pid_b}) pairs in the "
                             "generated final state -- wrong reaction?")
        self.k = int(per_event[per_event > 0].max())
        n_ev = len(gen["Q2"])
        coords = [np.asarray(gen["Q2"], float)[ev], np.asarray(gen["W"], float)[ev], m]
        if self.ndim == 4:
            coords.append(tp)
        cells = [cell_index(c, e) for c, e in zip(coords, self.edges)]
        qw_in = (cells[0] >= 0) & (cells[1] >= 0)
        inside = qw_in & np.all([c >= 0 for c in cells[2:]], axis=0)
        self.OUT_M, self.OUT_QW = self.ncell, self.ncell + 1
        flat = np.ravel_multi_index(tuple(np.clip(c, 0, None) for c in cells), self.shape)
        flat = np.where(inside, flat, np.where(qw_in, self.OUT_M, self.OUT_QW))
        self.ev, self.flat, self.inside = ev, flat, inside
        self.has_pair = per_event > 0
        # interp: True / False for every axis, or a per-axis tuple
        # (Q2, W, M or |p|, -t') from parse_mode
        axes = (bool(interp),) * 4 if isinstance(interp, (bool, np.bool_)) else tuple(interp)
        self.interp_axes = axes[:self.ndim]
        self.interp = any(self.interp_axes)
        self.mode_text = ("interp" if all(self.interp_axes) else
                          "bin" if not self.interp else
                          ",".join("interp" if a else "bin" for a in self.interp_axes))

        # The lookup each entry's factor is formed from: its own cell (bin
        # mode), or the 2^k bin-center nodes around it with multilinear
        # weights over the k interpolated axes (interp, or per axis) -- the
        # same blend the generator forms after clamping into the hull
        # (TH3::Interpolate in 3-D, PairSurface's own multilinear lookup in
        # 4-D or mixed). Out-of-grid entries keep a single node at their
        # fixed extended slot.
        if self.interp:
            nodes, lam = interp_nodes_nd(coords, self.edges, self.shape, self.interp_axes)
        else:
            nodes, lam = flat[:, None].copy(), np.ones((len(ev), 1))
        out = ~inside
        nodes[out] = flat[out, None]
        lam[out] = 0.0
        lam[out, 0] = 1.0
        self.nodes, self.lam = nodes, lam
        n_out_m = int((qw_in & ~inside).sum())
        n_out_qw = int((~qw_in).sum())
        print(f"[gen] {self.label}: {len(ev)} entries from {int(self.has_pair.sum())} "
              f"of {n_ev} events ({self.k} per event); {n_out_m} entries "
              f"({100.0*n_out_m/len(ev):.1f}%) have "
              + ("|p|" if kind == "slow" else "M or -t'" if self.ndim == 4 else "M")
              + " outside the grid -> passed "
              f"through unweighted; {n_out_qw} ({100.0*n_out_qw/len(ev):.1f}%) "
              "have Q2 or W outside -> event rejected")

        # raw sample counts per cell (unweighted): the denominator statistics
        self.G0 = np.bincount(flat[inside], minlength=self.ncell).astype(float)
        self.G0 = self.G0.reshape(self.shape)

        # --- cell classes: zero (data empty), fitted, or free (pass-through)
        self.zero = self.D <= 0
        fitted = ~self.zero
        n_lowgen = int((fitted & (self.G0 < min_gen)).sum())
        fitted &= self.G0 >= min_gen
        n_lowrec = 0
        if self.R is not None:
            n_lowrec = int((fitted & (self.R < min_rec)).sum())
            fitted &= self.R >= min_rec
        self.fitted = fitted
        free = ~self.zero & ~fitted
        print(f"[cells] {self.label}: {int(fitted.sum())} fitted, "
              f"{int(free.sum())} pass-through ({n_lowgen} below --min-gen {min_gen:g}"
              + (f", {n_lowrec} below --min-rec {min_rec:g}" if self.R is not None else "")
              + f"), {int(self.zero.sum())} empty in the data, of {self.ncell}; "
              f"{100*self.D[free].sum()/self.D.sum():.1f}% of the target sits in "
              "pass-through cells (delivered uncorrected)")

        # per-cell target for the fit and its error: D itself, or the
        # per-cell data / sim correction applied to the sample's own
        # histogram, (D / R) x G0, with the three Poisson terms combined.
        if self.R is None:
            self.T = np.where(fitted, self.D, 0.0)
            self.T_err = np.where(fitted, self.E, 0.0)
        else:
            ratio = np.divide(self.D, self.R, out=np.zeros_like(self.D),
                              where=self.R > 0)
            self.T = np.where(fitted, ratio * self.G0, 0.0)
            rel2 = np.zeros_like(self.D)
            rel2[fitted] = ((self.E[fitted] / self.D[fitted]) ** 2
                            + 1.0 / self.R[fitted] + 1.0 / self.G0[fitted])
            self.T_err = self.T * np.sqrt(rel2)
            print(f"[rec] {self.label}: reco-level target = (D / R) x truth; "
                  f"D/R over fitted cells: median {np.median(ratio[fitted]):.3f}, "
                  f"range [{ratio[fitted].min():.3f}, {ratio[fitted].max():.3f}]")

        # extended factors: 0 where the data is empty or Q2/W is outside,
        # 1 everywhere else; the fitted cells are what the fit moves
        self.u = np.concatenate([np.where(self.zero, 0.0, 1.0).ravel(), [1.0, 0.0]])
        self.fit_cells = np.nonzero(fitted.ravel())[0]
        self.param_of_cell = np.full(self.ncell + 2, -1, dtype=int)
        self.param_of_cell[self.fit_cells] = np.arange(len(self.fit_cells))

    def factors(self):
        """Per-entry factor: the blend of its nodes' current values."""
        return np.einsum("ij,ij->i", self.lam, self.u[self.nodes])

    def dead_events(self, n_ev):
        """Events this surface vetoes outright: no pair, or an entry whose
        factor is zero -- data-empty cells (all its nodes, in interp mode)
        or outside the Q2/W domain. Fixed for the whole fit, since fitted
        nodes stay positive."""
        dead = ~self.has_pair.copy()
        bad = self.factors() <= 0.0
        np.logical_or.at(dead, self.ev, bad)
        return dead

    def set_live(self, alive):
        """Restrict the entry lists to live events (all their factors > 0),
        so the fit can work in log space."""
        keep = alive[self.ev]
        self.ev, self.flat, self.inside = self.ev[keep], self.flat[keep], self.inside[keep]
        self.nodes, self.lam = self.nodes[keep], self.lam[keep]
        # entries whose CELL is fitted (they enter the chi2 through H) ...
        self.in_fit = self.param_of_cell[self.flat] >= 0
        # ... and (entry, node) pairs whose NODE is a parameter (they carry
        # the gradient -- an entry in a pass-through cell still depends on
        # the fitted nodes it interpolates from)
        self.node_param = self.param_of_cell[self.nodes]
        self.node_sel = self.node_param >= 0
        # the gradient's (entry, node) pairs, fixed for the whole fit: gathered
        # once here instead of masking the full (entries x nodes) array per call
        rows, cols = np.nonzero(self.node_sel)
        self._g_rows = rows
        self._g_par = self.node_param[rows, cols]
        self._g_lam = self.lam[rows, cols]
        self._f = None

    def log_factors(self):
        # cached: Fit.__call__ forms the event weights (this) and then the
        # gradient (grad_accumulate) at the same factor values
        self._f = self.factors()
        return np.log(self._f)

    def grad_accumulate(self, wG, n_par):
        """sum over entries of w_e G_e * d log f_i / d theta_c, per parameter:
        d log f / d theta_c = lam_c u_c / f. Only called from Fit.__call__,
        right after event_weights at the same factors (self._f)."""
        f = self._f if self._f is not None else self.factors()
        coef = (wG[self.ev] / f)[self._g_rows] * self._g_lam
        g = np.bincount(self._g_par, weights=coef, minlength=n_par)
        return g * self.u[self.fit_cells]

    def hist(self, w):
        """Current weighted histogram of the sample's in-grid entries."""
        sel = self.inside
        H = np.bincount(self.flat[sel], weights=w[self.ev[sel]], minlength=self.ncell)
        return H.reshape(self.shape)

    def grid(self):
        """The in-grid factors as a [nq, nw, nm(, nt)] array."""
        return self.u[:self.ncell].reshape(self.shape)


# ---------------------------------------------------------------------------
# raking
# ---------------------------------------------------------------------------
def event_weights(targets, n_ev, alive):
    """w_e = prod of every factor of every entry, in log space (live only)."""
    logw = np.zeros(n_ev)
    for t in targets:
        logw += np.bincount(t.ev, weights=t.log_factors(), minlength=n_ev)
    return np.where(alive, np.exp(logw), 0.0)


class Fit:
    """chi2 of the weighted sample against every target, with gradient in
    the log-factors of the fitted cells, for scipy's L-BFGS-B.

    Per surface s, with H_s the weighted histogram over the fitted cells,
    lambda_s = sum H / sum T (the absolute rate is not the generator's
    business, so the NORMALIZED histogram h = H / lambda is what is fitted)
    and a relative variance rv = T_err^2 + sum(w^2) / lambda^2 (target error
    plus the sample's own, the latter held fixed between outer rounds):

        chi2 = sum_cells (h - T)^2 / rv  +  prior * sum theta^2

    This is invariant under a common rescaling of all the weights, so the
    fit cannot lower chi2 by drifting along the flat direction of the
    product form; only the prior sees that direction. Gradient:

        d chi2 / d theta_{s,c} = sum over entries i of s of  w_e * G_e * lam_ic u_c / f_i,
        (lam_ic the entry's interpolation weight on node c, f_i its factor;
         in bin mode lam is 1 on the entry's own cell)
        G_e = sum over the event's fitted entries of (g_k - gbar) / lambda,
        g_k = 2 (h_k - T_k) / rv_k,   gbar = sum_k g_k h_k / sum_k T_k,

    the gbar term being lambda's own dependence on the weights.
    """

    def __init__(self, targets, n_ev, alive, prior):
        self.targets, self.n_ev, self.alive, self.prior = targets, n_ev, alive, prior
        self.offsets = np.cumsum([0] + [len(t.fit_cells) for t in targets])
        self.n_par = int(self.offsets[-1])
        self.rel_var = [None] * len(targets)

    def theta(self):
        return np.concatenate([np.log(t.u[t.fit_cells]) for t in self.targets])

    def set_theta(self, theta):
        for i, t in enumerate(self.targets):
            t.u[t.fit_cells] = np.exp(theta[self.offsets[i]:self.offsets[i + 1]])

    def update_sigma(self):
        """Re-estimate the sample's own variance term at the current weights."""
        w = event_weights(self.targets, self.n_ev, self.alive)
        for i, t in enumerate(self.targets):
            var_w = np.bincount(t.flat[t.inside], weights=w[t.ev[t.inside]] ** 2,
                                minlength=t.ncell).reshape(t.shape)
            H = t.hist(w)
            f = t.fitted
            lam = H[f].sum() / t.T[f].sum()
            rv = np.where(f, t.T_err ** 2 + var_w / lam ** 2, 1.0)
            self.rel_var[i] = np.maximum(rv, 1e-12 * t.T.max() ** 2 + 1e-30)

    def normalized(self, t, w):
        H = t.hist(w)
        f = t.fitted
        lam = H[f].sum() / t.T[f].sum()
        return H / lam, lam

    def __call__(self, theta):
        self.set_theta(theta)
        w = event_weights(self.targets, self.n_ev, self.alive)
        chi2 = self.prior * float(theta @ theta)
        G = np.zeros(self.n_ev)
        for i, t in enumerate(self.targets):
            h, lam = self.normalized(t, w)
            f = t.fitted
            rv = self.rel_var[i]
            res = np.where(f, h - t.T, 0.0)
            chi2 += float((res[f] ** 2 / rv[f]).sum())
            g = np.where(f, 2.0 * res / rv, 0.0)
            gbar = (g[f] * h[f]).sum() / t.T[f].sum()
            g = np.where(f, (g - gbar) / lam, 0.0)
            sel = t.in_fit
            G += np.bincount(t.ev[sel], weights=g.ravel()[t.flat[sel]], minlength=self.n_ev)
        grad = 2.0 * self.prior * theta
        wG = w * G
        for i, t in enumerate(self.targets):
            grad[self.offsets[i]:self.offsets[i + 1]] += t.grad_accumulate(wG, len(t.fit_cells))
        return chi2, grad


def _hms(s):
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class FitProgress:
    """L-BFGS callback: a progress bar per round on a terminal (redrawn in
    place), or a plain line every `every` iterations when the output goes to
    a file. 'left' assumes the round runs to --max-iter, so it is an upper
    bound: L-BFGS stops earlier once converged.

    It also ends the round once chi2 has fallen by less than `rel_tol`
    (relative) over the last `window` iterations (--rel-tol, --tol-window):
    L-BFGS-B's own ftol is per iteration and, at 1e-12, never fires on a
    chi2 of 1e4, so a converged round otherwise idles to --max-iter.
    rel_tol 0 turns this off."""

    def __init__(self, r, rounds, maxiter, rel_tol=0.0, window=10, every=25, width=24):
        self.r, self.rounds, self.maxiter = r, rounds, maxiter
        self.rel_tol, self.window = rel_tol, window
        self.every, self.width = every, width
        self.tty = sys.stdout.isatty()
        self.t0, self.it, self.hist = time.time(), 0, []
        self.converged, self.x, self.fun = False, None, None

    def __call__(self, intermediate_result):
        self.it += 1
        chi2 = float(intermediate_result.fun)
        self.hist.append(chi2)
        self.x, self.fun = np.array(intermediate_result.x, copy=True), chi2
        el = time.time() - self.t0
        per = el / self.it
        k = self.window
        back = self.hist[-k - 1] if len(self.hist) > k else self.hist[0]
        d = (chi2 - back) / max(abs(back), 1e-300)
        self.converged = self.rel_tol > 0 and len(self.hist) > k and -d < self.rel_tol
        fill = int(round(self.width * min(self.it / self.maxiter, 1.0)))
        msg = (f"[fit] round {self.r}/{self.rounds} [{'#' * fill}{'.' * (self.width - fill)}] "
               f"{self.it}/{self.maxiter} it  chi2 {chi2:.1f} ({100 * d:+.4f}% over {k} it)  "
               f"{per:.2f} s/it  {_hms(el)} elapsed, <= {_hms(per * (self.maxiter - self.it))} left")
        if self.tty:
            print("\r" + msg + "  ", end="", flush=True)
        elif self.it % self.every == 0 or self.converged:
            print(msg, flush=True)
        if self.converged:
            raise StopIteration

    def close(self):
        if self.tty and self.it:
            print(flush=True)
        return time.time() - self.t0


def fit_surfaces(targets, n_ev, prior, rounds, maxiter, bound, rel_tol=0.0, window=10):
    """Minimize the joint chi2; the surfaces are updated in place.
    Returns the event weights on the sample."""
    dead = np.zeros(n_ev, dtype=bool)
    for t in targets:
        dead |= t.dead_events(n_ev)
    alive = ~dead
    print(f"[fit] {int(alive.sum())}/{n_ev} events ({100.0*alive.mean():.1f}%) "
          "survive the data-empty / outside-domain cells")
    if not alive.any():
        raise SystemExit("no event survives; check the grids against the "
                         "generated ranges.")
    for t in targets:
        t.set_live(alive)

    fit = Fit(targets, n_ev, alive, prior)
    print(f"[fit] {fit.n_par} parameters (" + " + ".join(
        f"{len(t.fit_cells)} {t.label}" for t in targets) + f"), prior {prior:g}")
    theta = fit.theta()
    lb = np.log(bound)
    chi2_prev = None
    for r in range(1, rounds + 1):
        fit.update_sigma()
        prog = FitProgress(r, rounds, maxiter, rel_tol=rel_tol, window=window)
        res = minimize(fit, theta, jac=True, method="L-BFGS-B",
                       bounds=[(-lb, lb)] * fit.n_par, callback=prog,
                       options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-8))
        took = prog.close()
        if prog.converged:
            # stopped by the callback: keep the iterate it judged converged
            theta, chi2_r, nit = prog.x, prog.fun, prog.it
            why = f"converged: chi2 fell < {rel_tol:g} (relative) over {window} iterations"
        else:
            theta, chi2_r, nit = res.x, float(res.fun), res.nit
            why = res.message if isinstance(res.message, str) else res.message.decode()
        fit.set_theta(theta)
        ndf = max(fit.n_par, 1)
        print(f"[fit] round {r}: chi2 = {chi2_r:.1f} for {ndf} parameters "
              f"({nit} iterations in {_hms(took)}, {why})")
        if chi2_prev is not None and abs(chi2_prev - chi2_r) < 1e-3 * max(chi2_r, 1.0):
            break
        chi2_prev = chi2_r
    at_bound = int((np.abs(theta) > 0.999 * lb).sum())
    if at_bound:
        print(f"[fit] WARNING: {at_bound} factors sit at the --bound {bound:g}; "
              "those cells are not reachable from this proposal.")
    return event_weights(targets, n_ev, alive)


def closure(targets, w, fit):
    """Fit residuals per surface: how well the weighted sample matches."""
    for t, rv in zip(targets, fit.rel_var):
        h, _ = fit.normalized(t, w)
        f = t.fitted
        dev = h[f] / t.T[f] - 1.0
        pull = (h[f] - t.T[f]) / np.sqrt(rv[f])
        print(f"[closure] {t.label}: over {int(f.sum())} fitted cells "
              f"chi2/cell = {(pull**2).mean():.2f}, rms pull {np.sqrt((pull**2).mean()):.2f}, "
              f"max |pull| {np.abs(pull).max():.1f}; median |gen/target - 1| = "
              f"{np.median(np.abs(dev)):.3f}")


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def write_thn(name, title, edges, values, flow_value=None):
    """A 4-D THnD on variable edges holding `values` in its in-grid bins. With
    flow_value, every bin of an in-range (Q2, W) column whose M or -t' index
    is an under/overflow bin gets it -- the pass-through factor, read there
    by EventWeighter's per-bin lookup exactly as for the 3-D TH3D."""
    shape = values.shape
    h = ROOT.THnD(name, title, len(shape), _darr("i", shape),
                  _darr("d", [float(e[0]) for e in edges]),
                  _darr("d", [float(e[-1]) for e in edges]))
    for d, (e, label) in enumerate(zip(edges, AXIS_NAMES)):
        h.SetBinEdges(d, _darr("d", [float(v) for v in e]))
        h.GetAxis(d).SetTitle(label)
    for idx in np.ndindex(shape):
        h.SetBinContent(_darr("i", [i + 1 for i in idx]), float(values[idx]))
    if flow_value is not None:
        nm, nt = shape[2], shape[3]
        for i in range(1, shape[0] + 1):
            for j in range(1, shape[1] + 1):
                for k in range(nm + 2):
                    for l in range(nt + 2):
                        if k in (0, nm + 1) or l in (0, nt + 1):
                            h.SetBinContent(_darr("i", [i, j, k, l]), flow_value)
    return h


def write_surfaces(targets, out):
    """One TH3D (or 4-D THnD) per surface, plus a <name>_fitted 0/1 mask.

    The pass-through factor for M outside the grid goes into the
    under/overflow bins along M of every in-range (Q2, W) column, which is
    what TAxis::FindBin returns there -- so EventWeighter reads it with the
    same per-bin lookup and no special case. A 4-D surface carries it along
    -t' as well.
    """
    tf = ROOT.TFile(out, "RECREATE")
    for t in targets:
        u = t.grid()
        if t.ndim == 4:
            title = (f"w(Q2, W, M({t.label}), -t' of the rest) fitted for "
                     f"{t.mode_text}")
            write_thn(t.name, title, t.edges, u, float(t.u[t.OUT_M])).Write()
            write_thn(t.name + "_fitted", "1 = cell fitted to the target", t.edges,
                      t.fitted.astype(float)).Write()
            continue
        out_m = float(t.u[t.OUT_M])
        nx, ny, nz = u.shape
        xe, ye, ze = (_darr('d', [float(v) for v in e]) for e in t.edges)
        if t.kind == "slow":
            title = (f"w(Q^{{2}},W,|p| of the {t.label}) fitted for "
                     f"{t.mode_text};"
                     f"Q^{{2}} [GeV^{{2}}];W [GeV];|p| of the {t.label} [GeV]")
        else:
            title = (f"w(Q^{{2}},W,M_{{{t.label}}}) fitted for {t.mode_text};"
                     f"Q^{{2}} [GeV^{{2}}];W [GeV];M({t.label}) [GeV]")
        h = ROOT.TH3D(t.name, title, nx, xe, ny, ye, nz, ze)
        hm = ROOT.TH3D(t.name + "_fitted", "1 = cell fitted to the target;"
                       + title.split(";", 1)[1], nx, xe, ny, ye, nz, ze)
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    h.SetBinContent(i + 1, j + 1, k + 1, float(u[i, j, k]))
                    hm.SetBinContent(i + 1, j + 1, k + 1, float(t.fitted[i, j, k]))
                h.SetBinContent(i + 1, j + 1, 0, out_m)
                h.SetBinContent(i + 1, j + 1, nz + 1, out_m)
        h.Write()
        hm.Write()
    tf.Close()


# ---------------------------------------------------------------------------
# two-stage accept: the electron-stage factor A(Q2, W)
# ---------------------------------------------------------------------------
def stage1_table(q2, w, w_ev, edges_q2, edges_w, margin, min_events):
    """A(Q2, W) per (Q2, W) cell: margin x the largest event weight the
    sample realizes there, capped at 1 (an accept probability). 1 where the
    cell holds fewer than min_events events -- no early rejection on a max
    the sample cannot see."""
    shape = (len(edges_q2) - 1, len(edges_w) - 1)
    flat, inside = stage1_cells(q2, w, edges_q2, edges_w)
    n = np.bincount(flat[inside], minlength=shape[0] * shape[1])
    top = np.zeros(shape[0] * shape[1])
    np.maximum.at(top, flat[inside], w_ev[inside])
    A = np.where(n >= min_events, np.minimum(1.0, margin * top), 1.0)
    return A.reshape(shape)


def stage1_cells(q2, w, edges_q2, edges_w):
    """Flat (Q2, W) cell of every event and whether it is inside the grid --
    the per-bin lookup EventWeighter::stage1Factor does."""
    iq, iw = cell_index(q2, edges_q2), cell_index(w, edges_w)
    inside = (iq >= 0) & (iw >= 0)
    flat = np.ravel_multi_index((np.clip(iq, 0, None), np.clip(iw, 0, None)),
                                (len(edges_q2) - 1, len(edges_w) - 1))
    return flat, inside


def stage1_lookup(A, q2, w, edges_q2, edges_w):
    """A at every event; 0 outside the (Q2, W) grid, where every surface is
    zero too (EventWeighter's pair lookup returns 0 there)."""
    flat, inside = stage1_cells(q2, w, edges_q2, edges_w)
    return np.where(inside, A.ravel()[flat], 0.0)


def stage1_report(q2, w, w_ev, edges_q2, edges_w, margin, min_events):
    """Build the table and print what it costs and what it saves.

    Cost: an event whose w exceeds its cell's A is kept with probability A
    instead of w. Estimated on the half of the sample the table was NOT
    built from (each half in turn), as the fraction of the accepted rate
    lost, sum(w - min(w, A)) / sum(w). Saving: stage 1 keeps <A> of the
    electrons, so full decay chains per kept event drop from 1 / <w> to
    <A> / <w>."""
    A = stage1_table(q2, w, w_ev, edges_q2, edges_w, margin, min_events)
    odd = np.arange(len(w_ev)) % 2 == 1
    lost, total, n_over, n_pos = 0.0, 0.0, 0, 0
    for build in (odd, ~odd):
        test = ~build
        A_h = stage1_table(q2[build], w[build], w_ev[build], edges_q2, edges_w,
                           margin, min_events)
        a = stage1_lookup(A_h, q2[test], w[test], edges_q2, edges_w)
        wt = w_ev[test]
        lost += float(np.clip(wt - a, 0.0, None).sum())
        total += float(wt.sum())
        n_over += int((wt > a).sum())
        n_pos += int((wt > 0).sum())
    a_all = stage1_lookup(A, q2, w, edges_q2, edges_w)
    eff = float(w_ev.mean())
    keep1 = float(a_all.mean())
    n_one = int((A >= 1.0).sum())
    print(f"[stage1] A(Q2, W) on {A.shape[0]}x{A.shape[1]} cells, margin {margin:g}, "
          f"min-events {min_events}: {n_one} cells at A = 1, "
          f"median A {np.median(A):.3g}")
    print(f"[stage1] held-out halves: {n_over} of {n_pos} events with w > 0 "
          f"({100.0*n_over/max(n_pos, 1):.3f}%) exceed their cell's A; accepted rate "
          f"lost {100.0*lost/max(total, 1e-300):.4f}%")
    print(f"[stage1] electron stage keeps {keep1:.4f}; full decay chains per kept "
          f"event {1.0/max(eff, 1e-12):.1f} -> {keep1/max(eff, 1e-12):.1f} "
          f"(x{1.0/max(keep1, 1e-12):.1f} fewer)")
    return A


def write_stage1(out, A, edges_q2, edges_w, margin, min_events):
    """A(Q2, W) as a TH2D next to the surfaces it was built for."""
    tf = ROOT.TFile(out, "UPDATE")
    title = (f"electron-stage factor A = min(1, {margin:g} x largest w per cell; "
             f"1 below {min_events} events);Q^{{2}} [GeV^{{2}}];W [GeV]")
    h = ROOT.TH2D(STAGE1_NAME, title,
                  A.shape[0], _darr("d", [float(v) for v in edges_q2]),
                  A.shape[1], _darr("d", [float(v) for v in edges_w]))
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            h.SetBinContent(i + 1, j + 1, float(A[i, j]))
    h.Write("", ROOT.TObject.kOverwrite)
    tf.Close()


def main():
    ap = argparse.ArgumentParser(
        description="Fit joint pair-mass weights w(Q2, W, M_AB) to several "
                    "measured pair-mass distributions at once.")
    ap.add_argument("--target", action="append", nargs="+", required=True,
                    metavar="ARG",
                    help="'<pidA,pidB> <D.npz> [<R.npz>] [<hist name>]', "
                         "repeatable. D: the measured (sideband-subtracted) "
                         "3-D histogram of M(A B) in (Q2, W, M), or 4-D in "
                         "(Q2, W, M, -t') with -t' that of the rest of the "
                         "event (written as a THnD); R: the "
                         "reconstructed sim of the --gen run on the same grid, "
                         "for a reco-level correction. Name defaults to "
                         "w_pair_<pidA>_<pidB>.")
    ap.add_argument("--slow-target", action="append", nargs="+", default=[],
                    metavar="ARG",
                    help="'<pid> <S.npz> [<R.npz>] [<hist name>]': a 3-D "
                         "(Q2, W, |p|) target on the |p| of the SLOWER of the two "
                         "<pid> particles, fitted jointly with the pair targets "
                         "as one more factor per event (on their Q2, W edges). "
                         "Name defaults to w_slowp_<pid>; read by the generator's "
                         "slow_p_weight line.")
    ap.add_argument("--gen", required=True,
                    help="the run to correct: its LUND file, or its truth "
                         "ntuple (.root). Unweighted for iteration 0, the "
                         "previous surfaces' run with --prev.")
    ap.add_argument("--tree", default="truth", help="tree name for a .root --gen")
    ap.add_argument("--target-mass", type=float, default=None,
                    help="target mass for -t' of a 4-D target; default: the "
                         "LUND header's, else the proton's")
    ap.add_argument("--out", required=True, help="output ROOT file (all surfaces)")
    ap.add_argument("--mode", type=parse_mode, default=parse_mode("interp"),
                    help="how the generator will read the surfaces, fitted "
                         "accordingly, per axis (Q2, W, M or |p|, -t'): interp "
                         "(default) multilinear between bin centers -- "
                         "continuous; bin -- per-cell steps; hybrid = "
                         "bin,bin,interp,interp -- steps on the (Q2, W) grid, "
                         "continuous in M, -t' and |p| (a wide W bin at "
                         "threshold is not blended with its neighbour); or "
                         "any comma list of four. Set pair_weight_mode in the "
                         "card to the string the builder prints.")
    ap.add_argument("--target-units", choices=("integral", "density"), default=None,
                    help="how to read the target values; default: what the npz "
                         "records, else integral -- i.e. per-bin counts, which "
                         "is what a measured histogram is. Pass density for a "
                         "cross section quoted as dsigma/dQ2 dW dM.")
    ap.add_argument("--min-gen", type=float, default=None,
                    help="zero cells the sample visits fewer times than this. "
                         "An accuracy floor: a delivered cell with N entries has "
                         "its weight known to 1/sqrt(N). Default from "
                         "--target-accuracy.")
    ap.add_argument("--target-accuracy", type=float, default=0.05,
                    help="sets --min-gen = 1/accuracy^2 when --min-gen is not "
                         "given (default 0.05 -> 400)")
    ap.add_argument("--min-rec", type=float, default=25.0,
                    help="with an R.npz: zero cells whose reconstructed count "
                         "is below this (default 25)")
    ap.add_argument("--prior", type=float, default=1.0,
                    help="weight of the sum(log u)^2 term in the chi2 "
                         "(default 1: a factor known to 10%% is pulled toward "
                         "1 by ~1%%). It fixes the flat direction of the product "
                         "form and keeps poorly measured cells from wandering.")
    ap.add_argument("--bound", type=float, default=1e3,
                    help="hard bound on every factor, [1/bound, bound] (default 1e3)")
    ap.add_argument("--rounds", type=int, default=4,
                    help="outer rounds re-estimating the sample's own variance "
                         "term between L-BFGS runs (default 4)")
    ap.add_argument("--max-iter", type=int, default=2000,
                    help="L-BFGS iterations per round at most (default 2000)")
    ap.add_argument("--rel-tol", type=float, default=1e-5,
                    help="end a round once chi2 has fallen by less than this "
                         "fraction over the last --tol-window iterations "
                         "(default 1e-5; 0 runs every round to --max-iter)")
    ap.add_argument("--tol-window", type=int, default=10,
                    help="iterations the --rel-tol change is measured over (default 10)")
    ap.add_argument("--prev", default=None,
                    help="previous cumulative pair_weight ROOT file (same "
                         "names and grids); the new corrections are multiplied "
                         "into it so --out holds the running product")
    ap.add_argument("--archive", default=None,
                    help="directory for a versioned copy w_pair_iter<N>.root")
    ap.add_argument("--stage1-margin", type=float, default=1.2,
                    help="electron-stage factor A(Q2, W) = min(1, margin x the "
                         "largest event weight the sample realizes in the "
                         "(Q2, W) cell) (default 1.2). Larger: fewer events "
                         "above A, less speed-up. On the t18 surfaces 1.2 loses "
                         "0.07%% of the accepted rate on held-out events for a "
                         "x4.6 cut in decay chains built.")
    ap.add_argument("--stage1-min-events", type=int, default=200,
                    help="(Q2, W) cells with fewer sample events get A = 1, no "
                         "early rejection (default 200)")
    ap.add_argument("--no-stage1", action="store_true",
                    help="do not write the electron-stage table w_pair_stage1")
    ap.add_argument("--stage1-from", default=None, metavar="SURFACES.root",
                    help="skip the fit: read these already-fitted surfaces (same "
                         "--target grids, --gen and --mode they were built "
                         "with), copy them to --out and add w_pair_stage1")
    args = ap.parse_args()

    if args.min_gen is None:
        acc = max(args.target_accuracy, 1e-6)
        args.min_gen = float(np.ceil(1.0 / (acc * acc)))
        print(f"[guard] --target-accuracy {acc:g} -> --min-gen {args.min_gen:g}")

    gen = load_truth(args.gen, args.tree, final_state=True)
    n_ev = len(gen["Q2"])
    print(f"[gen] {args.gen}:{args.tree}: {n_ev} events")

    m_target = (args.target_mass if args.target_mass is not None
                else gen.get("target_mass", M_PROTON))
    mode_card, mode_axes = args.mode
    targets = [Target(spec, gen, args.target_units, args.min_gen, args.min_rec,
                      interp=mode_axes, m_target=m_target)
               for spec in args.target]
    for spec in args.slow_target:
        st = Target(spec, gen, args.target_units, args.min_gen, args.min_rec,
                    interp=mode_axes, m_target=m_target, kind="slow")
        # one (Q2, W) domain for the whole product: outside it every factor is 0
        if any(not np.allclose(a, b) for a, b in zip(st.edges[:2], targets[0].edges[:2])):
            raise SystemExit("--slow-target: its Q2 and W edges must be the pair "
                             "targets' (the electron-stage table is built on them).")
        targets.append(st)
    names = [t.name for t in targets]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate surface names {names}; give each --target "
                         "its own name.")
    q2_ev = np.asarray(gen["Q2"], float)
    W_ev = np.asarray(gen["W"], float)
    edges_q2, edges_w = targets[0].edges[0], targets[0].edges[1]

    if args.stage1_from:
        # Surfaces already fitted: read them back exactly as the generator
        # will (product normalization included) and only add the table.
        for t in targets:
            vals = (read_prev_thn(args.stage1_from, t.name, t.edges) if t.ndim == 4
                    else read_prev_th3(args.stage1_from, t.name, t.edges))
            t.u[:t.ncell] = vals.ravel()
            t.u[t.OUT_M] = read_prev_outside(args.stage1_from, t.name)
        dead = np.zeros(n_ev, dtype=bool)
        for t in targets:
            dead |= t.dead_events(n_ev)
        with np.errstate(divide="ignore"):
            w_final = event_weights(targets, n_ev, ~dead)
        print(f"[stage1-from] {args.stage1_from}: event weights on the sample "
              f"max {w_final.max():.3g}, mean {w_final.mean():.4g}")
        A = stage1_report(q2_ev, W_ev, w_final, edges_q2, edges_w,
                          args.stage1_margin, args.stage1_min_events)
        if os.path.abspath(args.out) != os.path.abspath(args.stage1_from):
            shutil.copyfile(args.stage1_from, args.out)
        write_stage1(args.out, A, edges_q2, edges_w, args.stage1_margin,
                     args.stage1_min_events)
        print(f"[write] {args.out}: surfaces of {args.stage1_from} + {STAGE1_NAME}")
        print_card(targets, args.out, mode_card, stage1=True)
        return

    w = fit_surfaces(targets, n_ev, args.prior, args.rounds, args.max_iter, args.bound,
                     rel_tol=args.rel_tol, window=args.tol_window)
    fit_state = Fit(targets, n_ev, w > 0, args.prior)
    fit_state.update_sigma()
    closure(targets, w, fit_state)

    if args.prev:
        for t in targets:
            prev = (read_prev_thn(args.prev, t.name, t.edges) if t.ndim == 4
                    else read_prev_th3(args.prev, t.name, t.edges))
            prev_out = read_prev_outside(args.prev, t.name)
            g = t.grid() * prev
            if g.max() <= 0:
                raise SystemExit(f"{t.name}: cumulative weight is all zero after --prev.")
            t.u[:t.ncell] = g.ravel()
            t.u[t.OUT_M] *= prev_out
        print(f"[prev] multiplied in {args.prev} -> cumulative surfaces")

    # Normalize each surface so the largest factor any sample entry actually
    # RECEIVES is 1 (pass-through included). Every factor the generator
    # forms is then <= 1 up to what the sample did not visit, so the product
    # is a valid accept probability. Not the largest NODE value: with
    # interpolation a node at a kinematic edge is only ever seen with a
    # small weight (every event in its cell sits on one side of its center)
    # and the fit inflates it by 1 / weight to reproduce the data there --
    # a value no event reaches, which would set the scale for nothing.
    # The generator counts pair factors above 1 (accepted outright) so a
    # region the sample missed shows up in its summary.
    for t in targets:
        realized = max(float(t.factors().max()), float(t.u[t.OUT_M]))
        node_max = float(t.u[:t.ncell].max())
        t.u /= realized
        if node_max > 1.5 * realized:
            print(f"[norm] {t.name}: largest node {node_max/realized:.1f}x the largest "
                  "realized factor -- an edge node seen only with a small "
                  "interpolation weight; normalized to the realized maximum.")
        u = t.grid()
        top = np.argsort(u.ravel())[::-1][:3]
        cells = []
        for c in top:
            ijk = np.unravel_index(c, u.shape)
            span = " ".join(f"{nm}[{e[i]:.2f},{e[i+1]:.2f}]"
                            for nm, e, i in zip(t.axis_names, t.edges, ijk))
            cells.append(f"{span} u={u[ijk]:.3f} n_gen={t.G0[ijk]:.0f}")
        print(f"[norm] {t.name}: max -> 1; pass-through factor "
              f"{t.u[t.OUT_M]:.3f}; zero-fraction {float(np.mean(u <= 0)):.3f}; "
              "cells setting the scale:\n      " + "\n      ".join(cells))

    # Then normalize the PRODUCT. The factors of one event peak on different
    # events (a pairing's M against the other proton's t', the p p mass), so
    # after the per-surface step the largest event weight can sit far below
    # 1 -- 0.002 for a 4-D fit -- and every event is rejected that much more
    # often for nothing. 1 / max(w_e) goes into a surface with one entry per
    # event, where it multiplies every product exactly once. An event the
    # sample never visited may then exceed 1; the generator accepts it
    # outright and counts it, as for a single factor above 1.
    w_ev = event_weights(targets, n_ev, w > 0)
    w_top = float(w_ev.max())
    if 0.0 < w_top < 1.0:
        t1 = next((t for t in targets if t.k == 1), targets[0])
        c = w_top ** (-1.0 / t1.k)
        t1.u *= c
        print(f"[norm] largest event weight on the sample {w_top:.3g} -> 1: "
              f"{t1.name} x{c:.4g} (pass-through factor now {t1.u[t1.OUT_M]:.3f})")

    # expected keep fraction on this sample, with the normalized surfaces
    w_final = event_weights(targets, n_ev, w > 0)
    eff = float(w_final.mean())
    print(f"[eff] mean accept probability = {eff:.4f} "
          f"(~1 kept event per {1.0/max(eff,1e-12):.1f} fully built events)")
    if eff < 0.02:
        print("[eff] that is expensive -- every rejection here has been through "
              "the full decay chain. Raise --min-gen (the cells setting the "
              "scale are listed above) or widen the proposal (mass_9999 width) "
              "where the target has support the generator rarely visits"
              + ("." if args.no_stage1 else
                 "; the electron-stage table below moves most of those "
                 "rejections before the decay."))
    A = None
    if not args.no_stage1:
        A = stage1_report(q2_ev, W_ev, w_final, edges_q2, edges_w,
                          args.stage1_margin, args.stage1_min_events)

    write_surfaces(targets, args.out)
    if A is not None:
        write_stage1(args.out, A, edges_q2, edges_w, args.stage1_margin,
                     args.stage1_min_events)
    print(f"[write] {args.out}: " + ", ".join(
        f"{t.name} ({'x'.join(str(n) for n in t.shape)})" for t in targets)
        + (f", {STAGE1_NAME} ({A.shape[0]}x{A.shape[1]})" if A is not None else ""))
    if args.archive:
        print(f"[archive] stored -> {_archive_copy(args.out, args.archive, 'pair')}")

    print_card(targets, args.out, mode_card, stage1=A is not None)


def print_card(targets, out, mode, stage1):
    print("\nAdd these lines to the generator's input card (all of them: the "
          "surfaces were fitted together):")
    for t in targets:
        if t.kind == "slow":
            print(f"    slow_p_weight: {out} {t.name} {t.pid_a}")
        else:
            print(f"    pair_weight: {out} {t.name} {t.pid_a} {t.pid_b}")
    print(f"    pair_weight_mode: {mode}")
    if stage1:
        print(f"    pair_weight_stage1: {out} {STAGE1_NAME}")


if __name__ == "__main__":
    main()
