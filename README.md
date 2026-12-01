# ROOT Electroproduction Event Generator (runEventGenerator2)

This repository contains a ROOT/C++ macro that generates electroproduction events of the form

\[
e + p \rightarrow e' + W,\quad W \rightarrow \text{final state (with optional cascaded decays)}
\]

The generator is intended for **toy Monte Carlo**, acceptance studies, and background modeling. It is not meant to be a precision cross-section generator.

---

## Features

- Uniform sampling of scattered-electron kinematics
- Construction of the hadronic system \(W\)
- Two-body decay of \(W\) with optional exponential \(t\)-slope weighting
- Recursive decay of intermediate particles
- Support for custom “placeholder” PDG codes with user-defined masses
- Optional LUND file output
- Optional ROOT diagnostic plots

---

## Repository contents

- **runEventGenerator.cpp**  
  ROOT macro containing the generator logic and the `runEventGenerator()` entry point.

- **EventWeighter.h**  
  Header-only weighting class the macro `#include`s. It owns every
  accept-reject weight surface (`weight_func`, `xsec_weight`,
  `pair_weight`): parsing their input-card keys, loading the ROOT
  histograms, and deciding whether to keep an event. The generator only
  hands over the sampled kinematics, so the weighting can be changed
  without touching the generation code. See [Weighting](#weighting).

- **input.txt**  
  Input card that controls the generator configuration.

- **reweight/**  
  Standalone weighting tools. They run separately from the generator and
  hand it a weight surface through the `weight_func:` line of the input
  card — `build_xsec_weight.py` builds one from a cross section,
  `build_weight_func.py` from measured data. See [Weighting](#weighting).

---

## Requirements

- ROOT (with `TLorentzVector`, `TH1D`, `TCanvas`, `TRandom3`, `TGenPhaseSpace`)
- A C++ compiler compatible with your ROOT build (ACLiC / Cling)

---

## Quick start

Place `runEventGenerator.cpp`, `EventWeighter.h` and `input.txt` in the
same directory.

### Interactive mode

```bash
root -l runEventGenerator.cpp
```

### Compiled (ACLiC)

```bash
root -l -b -q 'runEventGenerator.cpp+("events.lund","input.txt")'
```

The `+` compiles the macro (and `EventWeighter.h`, which ACLiC tracks as a
dependency) into `runEventGenerator_cpp.so` and reuses it until either
file changes.

If the compile fails inside the macOS SDK headers (e.g. `KernelKit requires
-fdefine_target_os_macros`, or `redefinition of 'kBitsPerByte'` from
`rootcling`), the conda ROOT compiler is older than the default SDK. Point
it at an older installed SDK:

```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX13.1.sdk \
  root -l -b -q 'runEventGenerator.cpp+("events.lund","input.txt")'
```

## Input File
The generator runs entirely through an input text file. Where each non-comment line follows the format

```
key: value(s)
```
Any lines beginning with # are ignored. 

### Required Parameters

| Key         | Description                                   | Type       |
|-------------|-----------------------------------------------|------------|
| num_events  | Number of generated events                    | int        |
| beam_energy | Electron beam energy (GeV)                    | float      |
| target_pid  | Particle ID number of target                  | int        |
| W_min       | Minimum hadronic final state invariant mass (GeV) | float   |
| Q2_range    | Range of Q^{2} (GeV^{2})                      | float float |
| theta_range | Range of scattered electron theta             | float float |
| E_range     | Range of scattered electron energy            | float float |
| t_slope     | Weighting parameter for t-slope               | float      |
| u_slope     | Slope on u' for the u-channel events (X backward, recoil forward) | float |
| u_fraction  | Probability that an event is u-channel instead of t-channel (default 0) | float in [0, 1] |
| write_lund  | Write output LUND file                         | int (0 / 1) |
| gen_plots   | Show plots                                    | int (0 / 1) |
| print_debug | Print debug information                        | int (0 / 1) |
| progress_every | Print a progress line every N good events (default every 10%) | int |
| reaction    | Wanted reaction string                         | string     |

### Optional Parameters

| Key         | Description                                   | Type       |
|-------------|-----------------------------------------------|------------|
| mass_\<pdg\> | Mass of a placeholder particle: a number (fixed), or `fixed <val>`, `gauss <val> <width>`, `uniform <val> <halfwidth>`, `BW <val> <width>`. For the X at the first vertex also `ps`: three-body phase space at each event's W, M_X drawn from p\*(W; m_recoil, M_X) · k\*(M_X; m_d1, m_d2) on [m_d1 + m_d2, W − m_recoil]. With `t_slope 0` every event is Dalitz-flat and every pair mass follows phase space, and no electron is rejected for its X mass, so the (Q², E') proposal stays flat. Needs a two-body X decay | string |
| weight_func | Weight surface `w(Q^2, E')` applied at electron-sampling time: `<root file> [<hist name>]` (name defaults to `w_Q2_Ep`) | string |
| xsec_weight | 3-D weight surface `w(Q^2, W, M_X)` applied as a second accept-reject after the decay chain: `<root file> [<hist name>]` (name defaults to `w_Q2_W_M`) | string |
| xsec_weight_mode | How to read that TH3D: `interp` (default, trilinear between bin centres) or `bin` (per-bin lookup) | string |
| dr_fraction | Probability that an event is double-Regge instead of `W -> recoil + X(-> d1 d2)` with an isotropic X decay (default 0). The X daughter `dr_top_pid` comes off the photon vertex, the recoil off the target vertex (`t_slope`, always t-channel), the other X daughter in between | float in [0, 1] |
| dr_slope    | Slope on t1' = \|t1 - t1_max\|, t1 = (q - p_top)^2, for the particle at the photon vertex | float |
| dr_top_pid  | Which X daughter sits at the photon vertex (default `-2212`, the pbar) | int |
| dr_mass     | Mass of the (top + middle) pair for the double-Regge events: `<func> <val> [<width>]`, same functions as `mass_<pdg>`, or `ps` (default: the X spec) | string |
| pair_weight | 3-D pair-mass weight `w(Q^2, W, M_AB)` evaluated on **every** `(A, B)` pair in the final state and multiplied together: `<root file> <hist name> <pidA> <pidB>`. Repeatable; all lines form one accept-reject | string |
| pair_weight_mode | How the pair_weight and slow_p_weight surfaces are read, per axis `(Q^2, W, M or \|p\|, -t')`: `interp` (default, multilinear between bin centres), `bin` (per-bin lookup), `hybrid` (= `bin,bin,interp,interp`: per bin on the `(Q^2, W)` grid, continuous in `M`, `-t'` and `\|p\|`), or any comma list of four. Must be the `--mode` the surfaces were built with; `build_pair_weight.py` prints the line | string |
| slow_p_weight | Slower-particle momentum weight `w(Q^2, W, \|p\|)` on the lab \|p\| of the slower of the two `<pid>` particles (default 2212): `<root file> <hist name> [<pid>]`. One more factor of the pair-weight product, fitted jointly with the pair surfaces by `build_pair_weight.py --slow-target` and read from the same file, in the same `pair_weight_mode`. It fixes what the pair targets leave free: how the two protons share the momentum transfer, which otherwise stays whatever the proposal's `t_slope` made it | string |
| truth_ntuple | Write a per-accepted-event truth TTree of `(Q2, W, M, Ep, theta_e)` plus the final-state 4-vectors to this ROOT file | string |

All of these are built by a **separate** script and simply loaded here;
the four weighting keys are parsed and applied by `EventWeighter.h`, not
by the generator — see [Weighting](#weighting).

## Reaction
If you want to decay multiple particles just have to separate using :
Lets say you want the reaction ep->XZ->XWY
The reaction string should be X, Z: Z, W, Y
The first two are always assumed to be some final state particle (X) and an intermediate particle (Z). The generator can handle as many intermediate particles as wanted.

## How the generator works

1. **Read inputs:** Parses `input.txt`, ignoring `#` comments, and loads kinematic ranges and options.  
2. **Sample kinematics:** Uniformly samples scattered‑electron kinematics within the provided ranges (`Q2_range`, `theta_range`, `E_range`).  
3. **Build hadronic system:** Constructs the hadronic system \(W\) from the beam/target and scattered electron, enforcing \(W_{\min}\).  
4. **Decay \(W\):** Performs two‑body decay of \(W\); optional exponential \(t\)-slope weighting can reweight events.  
5. **Cascade decays:** Recursively decays intermediate particles per the `reaction` string, supporting placeholder PDG codes.  
6. **Output/diagnostics:** Optionally writes LUND output and fills ROOT histograms/plots.

---

## Weighting

Weights are **not** built by the generator, and they are not applied by
the generator's own code either. Everything weighting-related lives in
`EventWeighter.h`, a header-only class the macro includes:

- `WeightConfig` — the input-card side. `ReadInput` holds one, and the
  card parser delegates any key it does not recognise to
  `WeightConfig::parseKey`, which owns `weight_func`, `xsec_weight`,
  `xsec_weight_mode` and `pair_weight`.
- `EventKinematics` — what a built event looks like to the weighter:
  `Q2`, `Ep`, `W`, `M_X` (from the truth 4-vector) and a pointer to the
  final-state particle list.
- `EventWeighter` — loads the ROOT histograms once and exposes two
  accept-reject stages the generator calls:

  ```cpp
  EventWeighter weighter(input.weights);
  weighter.load();
  ...
  weighter.acceptElectron(Q2, Ep, rnd);   // inside the electron sampler
  weighter.acceptEvent(kin, rnd);         // after the full decay chain
  weighter.printSummary(cout);            // rejection counts per surface
  ```

  It also keeps the per-stage rejection counters, so the generator's
  main loop is a single `if (!weighter.acceptEvent(kin, gen.rnd)) continue;`.

To add a new weight surface: give `WeightConfig` a file/name pair and a
`parseKey` branch, load it in `EventWeighter::load()`, and evaluate it in
`acceptElectron()` (if it depends only on the scattered electron) or
`acceptEvent()` (if it needs the decayed event). `runEventGenerator.cpp`
does not change.

A separate script writes a `TH2D` of accept probabilities to a ROOT file;
the weighter loads it once and evaluates it with `TH2::Interpolate` —
bilinear interpolation between bin centers, i.e. a continuous
`w(Q^2, E')` — keeping each sampled electron with probability `w`. The
handoff is one line in `input.txt`:

```
weight_func: weight_func.root w_Q2_Ep
```

Two builders write that file, and they are interchangeable from the
generator's point of view:

- **From a cross section** — `reweight/build_xsec_weight.py`. Needs
  nothing but the input card. The generator samples `Q^2` and `E'`
  uniformly, so its proposal density is flat and the accept probability is
  just the cross section rescaled to a maximum of 1.

  ```bash
  cd reweight
  python build_xsec_weight.py \
      --input-card ../input.txt \
      --formula "Gamma * exp(-2.0 * (W - 2.85))" \
      --out ../weight_func.root
  ```

  The cross section can also come from your own Python function
  (`--xsec-py file.py:func`) or a table of measured points
  (`--table xsec.csv`), and `--diff` converts one quoted in
  `dsigma/dOmega dE'`, `dsigma/dx dQ^2` or `dsigma/dW dQ^2` into the
  `dQ^2 dE'` the generator needs.

- **From data** — `reweight/build_weight_func.py`. Builds the same surface
  as a data/MC ratio, for correcting a run toward measured distributions.

### 3-D cross sections

A cross section that is 3-D in `(Q^2, W, M)` — where `M` is the invariant
mass of the intermediate `X` from the first vertex — cannot be applied at
electron-sampling time, because `M` does not exist until the intermediate
mass has been sampled and the chain decayed. It is a **third**
accept-reject stage in the main loop, configured with `xsec_weight:` and
built by `reweight/build_xsec_weight3d.py`:

```bash
# 1. unweighted run with `truth_ntuple: gen_truth.root` in the card
# 2. build the TH3D
cd reweight
python build_xsec_weight3d.py --xsec ../pseudo_xsec.npz \
    --gen gen_truth.root --out ../xsec_weight.root
# 3. add `xsec_weight: xsec_weight.root w_Q2_W_M` and rerun
```

Unlike the 2-D case the proposal density is **not** flat here, so it has to
be measured — hence `truth_ntuple:`, which records `M` from the truth
4-vector (the LUND file's two protons are interchangeable, so `M` is
ambiguous downstream). `reweight/plot_xsec_closure.py` then overlays the
generated distribution on the cross section with a ratio panel per bin.
The TH3D is read with trilinear interpolation by default
(`xsec_weight_mode: interp`), a continuous `w(Q^2, W, M)` for a smooth
cross section; `bin` switches to per-bin lookup, which matches a binned
cross section **exactly** (up to Poisson noise) — measured at rms pull
1.02 and 2.2% median deviation over all delivered cells — and is the safer
choice on a coarse grid. Ratio clipping would break that
permanently, so it is off by default; use `--min-gen` (or
`--target-accuracy`) instead, and run `--scan` to see what it costs.

See [reweight/README_reweight.md](reweight/README_reweight.md) for the
full workflow and the traps (per-bin vs interpolated lookup, denominator
statistics, proposal overlap, and cross section placed outside the
acceptance).

### Pair-mass weights: matching pooled distributions

`xsec_weight` needs `M_X`, the mass of the intermediate — exact in the
generator, **unobservable in data**: `e p → e' p p p̄` has two protons
and nothing says which one came from `X`. The measured `M(p p̄)` is either
one pairing (a guess) or both pairings **pooled**, and unfolding a "true"
`M_X` from the pooled histogram means subtracting the wrong-pairing shape,
which goes negative in the tails.

`pair_weight:` matches the pooled distributions directly. Each line names
a TH3D `w(Q^2, W, M_AB)` and a species pair; the generator evaluates it on
**every** such pair in the final state and multiplies the factors — two
for `2212 -2212` (`M(p_1 p̄)` and `M(p_2 p̄)`, exactly how the pooled
histogram is filled), one for `2212 2212` — and keeps the event with that
product. Both observables are symmetric under `p_1 ↔ p_2`, so no pairing
is ever chosen, and together they pin down the three-body Dalitz
distribution in each `(Q^2, W)` cell. The surfaces are **fitted
jointly** (a per-bin ratio is not the answer when one event enters a
histogram twice) by `reweight/build_pair_weight.py`, from the generator's
truth ntuple and the notebook's sideband-subtracted pooled histograms:

```bash
# 1. unweighted run -> events_unweighted.lund (the LUND is the proposal
#    sample; no truth ntuple needed for this stage)
cd reweight
python build_pair_weight.py \
    --target 2212,-2212 ../subtracted_Mppbar_pooled.npz \
    --target 2212,2212  ../subtracted_Mpp.npz \
    --gen ../events_unweighted.lund --out ../pair_weight.root
# 2. add BOTH lines it prints (the surfaces belong together) and rerun:
#    pair_weight: pair_weight.root w_pair_2212_-2212 2212 -2212
#    pair_weight: pair_weight.root w_pair_2212_2212  2212  2212
# 3. closure, one PDF per target
python plot_xsec_closure.py --gen ../events_pair.lund --pair 2212,-2212 \
    --target ../subtracted_Mppbar_pooled.npz \
    --weight ../pair_weight.root --weight-name w_pair_2212_-2212_fitted \
    --out ../pair_closure_ppbar.pdf
```

`--gen` accepts either the LUND file or a `truth_ntuple:` ROOT file; the
ntuple is smaller and faster to read, but only `xsec_weight` actually needs
it (for the truth `M_X`).

Verified end to end on a pseudo-data target (a known Dalitz-plane
reweighting of one generator sample, Poisson-fluctuated): the weighted
run reproduces both the pooled `M(p p̄)` and the `M(p p)` targets with rms
pull 0.5 over ~800 and ~560 cells. Use `pair_weight` **instead of**
`xsec_weight`, not with it — both reshape the `(Q^2, W)` marginal.

Inspect a surface before running with
`python reweight/plot_weight.py weight_func.root w_Q2_Ep`. Full details in
[reweight/README_reweight.md](reweight/README_reweight.md).

## Example usage

- **Toy Monte Carlo:** Generate a few events to test the generator.
- **Acceptance studies:** Generate events over a range of kinematic variables.
- **Background modeling:** Generate events to model background processes.

---

## Example input.txt

```
# basic run
num_events: 10000
beam_energy: 10.6
target_pid: 2212
W_min: 1.6
Q2_range: 1.0 6.0
theta_range: 5.0 35.0
E_range: 1.0 9.0
t_slope: 3.0
write_lund: 1
gen_plots: 1
print_debug: 0
reaction: 2212, 1000: 1000, 211, -211
```

## Reaction examples

- **Simple two‑body:**  
  `reaction: 2212, 211`  
  Produces \(W \to p \pi^+\).

- **One intermediate:**  
  `reaction: 2212, 1000: 1000, 211, -211`  
  Here `1000` is a placeholder intermediate that decays to \(\pi^+\pi^-\).

- **Two intermediates (correct format):**  
  `reaction: target, int1: int1, daughter1, int2: int2, daughter2, daughter3`  
  Example:  
  `reaction: 2212, 1000: 1000, 211, 1001: 1001, -211, 22`  
  Here `1000` decays to \(\pi^+\) and `1001`, then `1001` decays to \(\pi^-\) and \(\gamma\).

> **Note:** Placeholder PDG codes must have masses defined in the macro.

## Output

- **LUND:** Written when `write_lund: 1` (see macro for output path/name).  
- **ROOT plots:** Produced when `gen_plots: 1`.  
- **Downstream simulation:** The LUND file is intended to be passed to **GEMC/GEANT4** for detector simulation.

## Limitations

- Uniform kinematic sampling by default; supply a cross section via
  `weight_func:` to sample a physics distribution (see [Weighting](#weighting)).  
- Simple phase‑space decays; no detector effects.  
- Placeholder PDG codes require user‑defined masses.  
- No flag added to set RNG seed.  
- Detector effects are not modeled in this generator; use GEMC/GEANT4 with the LUND output.

## Troubleshooting

- **No events:** Check `W_min` vs your kinematic ranges.  
- **Bad reaction string:** Ensure proper comma/colon formatting.  
- **ROOT errors:** Verify your ROOT build matches your compiler.  
- **ACLiC fails with `KernelKit requires -fdefine_target_os_macros` /
  `redefinition of 'kTRUE'`:** the macOS Command Line Tools SDK is newer
  than the clang bundled with your ROOT (seen with conda ROOT 6.28 after
  an SDK update). Point ROOT at an older SDK that is still installed:

  ```bash
  SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX13.1.sdk root -l -b -q 'runEventGenerator.cpp+("events.lund","input.txt")'
  ```

  (`ls /Library/Developer/CommandLineTools/SDKs/` lists the candidates.)
- **`build_pair_weight.py` says the truth ntuple has no final-state
  block:** the ntuple predates the `pair_weight` stage. Re-run the
  unweighted generator with the current macro.

