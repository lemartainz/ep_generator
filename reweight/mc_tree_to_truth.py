"""
Write the truth ntuple build_pair_weight.py reads (--gen) from the MC tree of a
reconstructed simulation, for when the generator's LUND files are not at hand.

The sim's MC tree holds every THROWN event (not only the reconstructed ones)
with the generated 4-momenta of e, p1, p2 and pbar, i.e. the same final state
the LUND file has. This rebuilds what truth_ntuple.load_lund makes from a LUND
file -- Q2, W, Ep, theta_e from the electron against the beam and a target at
rest, and the final-state block nfs / fs_pid / fs_px,py,pz,E[8] -- and writes
it as a `truth` tree. M (the truth M_X) is not recoverable and is NaN, as for
a LUND --gen.

    python mc_tree_to_truth.py /path/eFD_SIM_iter0_12293.root \
        --out ../gen_truth_12293_2M.root --n 2000000

The sample must come from the card the surfaces are built against (for iter0:
input_ps_iter0.txt). Q2 and W are also checked against the tree's own Q2 and W
branches, which flags a wrong --ebeam.
"""

import argparse

import numpy as np

FS_CAP = 8                      # same fixed capacity as the generator's ntuple
M_E, M_P = 0.000510999, 0.938272
PARTICLES = (("e", 11, M_E), ("p1", 2212, M_P), ("p2", 2212, M_P), ("pbar", -2212, M_P))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sim", help="reconstructed-simulation ROOT file with the MC tree")
    ap.add_argument("--tree", default="MC", help="tree of thrown events (default MC)")
    ap.add_argument("--out", required=True, help="output truth ntuple (.root)")
    ap.add_argument("--n", type=int, default=None,
                    help="N thrown events (default: all from --start on)")
    ap.add_argument("--start", type=int, default=0,
                    help="first entry to read (default 0): a later block gives a sample "
                         "independent of an earlier conversion, e.g. for an out-of-sample closure")
    ap.add_argument("--ebeam", type=float, default=10.2, help="beam energy [GeV]")
    ap.add_argument("--target-mass", type=float, default=M_P, help="target mass [GeV]")
    args = ap.parse_args()

    import uproot

    t = uproot.open(args.sim)[args.tree]
    names = [f"{c}_{p}" for p, _, _ in PARTICLES for c in ("pid", "px", "py", "pz")]
    names += [b for b in ("Q2", "W") if b in t.keys()]
    stop = None if args.n is None else args.start + args.n
    a = t.arrays(names, entry_start=args.start, entry_stop=stop, library="np")
    n = len(a["px_e"])
    print(f"[mc] {args.sim}:{args.tree}: {n:,} of {t.num_entries:,} thrown events "
          f"(entries {args.start:,}-{args.start + n - 1:,})")

    fs = {k: np.zeros((n, FS_CAP)) for k in ("fs_px", "fs_py", "fs_pz", "fs_E")}
    fs_pid = np.zeros((n, FS_CAP), dtype=np.int32)
    for i, (p, pid, m) in enumerate(PARTICLES):
        bad = int(np.sum(a[f"pid_{p}"] != pid))
        if bad:
            raise SystemExit(f"{bad} events have pid_{p} != {pid}; not the e p p pbar final state")
        px, py, pz = (np.asarray(a[f"{c}_{p}"], float) for c in ("px", "py", "pz"))
        fs["fs_px"][:, i], fs["fs_py"][:, i], fs["fs_pz"][:, i] = px, py, pz
        fs["fs_E"][:, i] = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2)
        fs_pid[:, i] = pid

    # electron kinematics exactly as truth_ntuple.load_lund forms them
    ex, ey, ez, ee = (fs[k][:, 0] for k in ("fs_px", "fs_py", "fs_pz", "fs_E"))
    qE, qz = args.ebeam - ee, np.sqrt(args.ebeam ** 2 - M_E ** 2) - ez
    q2 = -(qE ** 2 - ex ** 2 - ey ** 2 - qz ** 2)
    w = np.sqrt(np.maximum((qE + args.target_mass) ** 2 - ex ** 2 - ey ** 2 - qz ** 2, 0.0))
    for k, mine in (("Q2", q2), ("W", w)):
        if k in a:
            d = np.abs(mine - np.asarray(a[k], float))
            print(f"[check] {k}: max |rebuilt - tree| = {d.max():.2e}, median {np.median(d):.2e}")

    out = {
        "Q2": q2, "W": w, "M": np.full(n, np.nan), "Ep": ee,
        "theta_e": np.degrees(np.arctan2(np.hypot(ex, ey), ez)),
        "nfs": np.full(n, len(PARTICLES), dtype=np.int32), "fs_pid": fs_pid, **fs,
    }
    with uproot.recreate(args.out) as f:
        f["truth"] = out
    print(f"[out] {args.out}: {n:,} events; Q2 {q2.min():.3f}-{q2.max():.3f}, "
          f"W {w.min():.3f}-{w.max():.3f}")


if __name__ == "__main__":
    main()
