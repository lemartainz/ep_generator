// ---------------------------------------------------------------------
// EventWeighter.h -- accept-reject weighting for runEventGenerator.cpp
//
// Every weight surface the generator can apply lives here, so the
// generator itself only has to ask three questions:
//
//   weighter.acceptElectron(Q2, Ep, rnd)   -- at electron-sampling time
//   weighter.acceptPairStage1(Q2, W, rnd)  -- once the electron fixes Q2, W
//   weighter.acceptEvent(kin, rnd)         -- once the decay chain exists
//
// The surfaces themselves are built OUTSIDE the generator (see reweight/)
// and handed over as ROOT histograms through the input card:
//
//   weight_func:       <root file> [<hist>]   TH2D w(Q2, E')        default w_Q2_Ep
//   xsec_weight:       <root file> [<hist>]   TH3D w(Q2, W, M_X)    default w_Q2_W_M
//   xsec_weight_mode:  interp | bin           (default interp)
//   pair_weight:       <root file> <hist> <pidA> <pidB>
//                                             TH3D w(Q2, W, M_AB), or a 4-D
//                                             THnD w(Q2, W, M_AB, -t' of the
//                                             rest), one per species pair,
//                                             repeatable
//   pair_weight_mode:  interp | bin | hybrid | <a>,<b>,<c>,<d>
//                                             per axis (Q2, W, M or |p|, -t'),
//                                             each interp or bin; hybrid =
//                                             bin,bin,interp,interp (default
//                                             interp; must match what
//                                             build_pair_weight.py --mode was
//                                             run with -- it prints the line)
//   pair_weight_stage1: <root file> [<hist>]  TH2D A(Q2, W) from the same
//                                             build, default w_pair_stage1
//   slow_p_weight:     <root file> <hist> [<pid>]
//                                             TH3D w(Q2, W, |p| of the slower
//                                             <pid>, default 2212) from the same
//                                             build, one more factor of the pair
//                                             product
//
// Each is normalized so that max(w) = 1 and the event is kept with
// probability w. pair_weight_stage1 splits the pair weights' accept in two
// (A at electron time, w / A after the decay) without changing what is kept. To add a new weight: give WeightConfig a file/name pair
// and a parseKey branch, load it in EventWeighter::load(), and evaluate it
// in acceptElectron() or acceptEvent() -- the generator does not change.
//
// Header-only so it can be #included straight into an ACLiC-compiled
// macro (root -l 'runEventGenerator.cpp+').
// ---------------------------------------------------------------------
#ifndef EVENT_WEIGHTER_H
#define EVENT_WEIGHTER_H

#include <TROOT.h>
#include <TDirectory.h>
#include <TFile.h>
#include <TH2D.h>
#include <TH3D.h>
#include <THn.h>
#include <TRandom3.h>
#include <TLorentzVector.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------
// Input-card side: which surfaces to load. Plain data, safe to copy, so
// it can sit inside the generator's ReadInput struct.
// ---------------------------------------------------------------------
struct WeightConfig {
    // Continuous weight function w(Q2, E') = data / gen (data density
    // divided by the generator's proposal density), built by
    // build_weight_func.py or build_xsec_weight.py. Evaluated with
    // TH2::Interpolate (bilinear -> continuous) on top of uniform Q2/E'
    // sampling.
    std::string weight_func_file;
    std::string weight_func_name = "w_Q2_Ep";
    // 3-D cross-section weight w(Q2, W, M_X) built by
    // build_xsec_weight3d.py. M_X is the invariant mass of the intermediate
    // X from the FIRST vertex (for `reaction: 2212, 9999: 9999, 2212, -2212`
    // that is M_ppbar). Also applied AFTER the decay chain, because M_X does
    // not exist until the intermediate mass has been sampled.
    std::string xsec_weight_file;
    std::string xsec_weight_name = "w_Q2_W_M";
    // How to read the 3-D weight: "interp" (default) trilinearly
    // interpolates between bin centers, giving a continuous w(Q2, W, M) --
    // the right choice for a cross section that is itself smooth, where a
    // per-bin step function would imprint the grid on the events. "bin"
    // looks up the bin the event falls in; it is the exact pairing for a
    // weight that is a per-bin ratio d/g against a BINNED target (the
    // accepted density is then proportional to d bin by bin), and is what
    // to use when the grid is coarse: interpolation blends neighbouring
    // bins into each event's accept probability, which on a 4x9x24 grid
    // moved the per-bin closure by ~25%.
    bool xsec_weight_interp = true;
    // Pair-mass weights w(Q2, W, M_AB), one TH3D per (pidA, pidB) species
    // pair, built jointly by build_pair_weight.py. Unlike xsec_weight, which
    // needs the TRUTH pairing (M_X), these are evaluated on EVERY (A, B)
    // pair in the final state and multiplied together: with two protons and
    // one antiproton, `2212 -2212` contributes two factors -- M(p1 pbar) and
    // M(p2 pbar) -- and `2212 2212` one. That is exactly how a POOLED data
    // histogram is filled, so the target can be the measured pooled M(p pbar)
    // and M(p p) distributions, both symmetric under p1 <-> p2, instead of a
    // "true" M_X that would have to be unfolded from them (and can go
    // negative). All pair surfaces go into ONE accept-reject. A 4-D surface
    // (THnD) adds -t' of the rest of the event -- for a (p pbar) pair the
    // proton it leaves out, for the (p p) pair the pbar -- which is just as
    // symmetric under p1 <-> p2 and is the t the analysis bins in.
    struct PairWeight {
        std::string file;
        std::string name;
        int pidA = 0;
        int pidB = 0;
    };
    std::vector<PairWeight> pair_weights;
    // How the pair surfaces are read. They are FITTED, with the lookup as
    // part of the model, so this must be the mode build_pair_weight.py was
    // run with (its --mode, default interp): a surface fitted per bin and
    // read interpolated -- or the reverse -- no longer reproduces its
    // target. interp gives a continuous w(Q2, W, M); bin imprints the grid
    // on the events as steps in Q2 and W. Per axis, in the surface order
    // (Q2, W, M or |p|, -t'): true = multilinear between bin centers on that
    // axis, false = the event's own bin. hybrid (bin, bin, interp, interp)
    // keeps the (Q2, W) grid per bin -- a wide W bin at threshold is then
    // not blended with its neighbour -- and the M, -t', |p| shapes smooth.
    bool pair_weight_axis[4] = {true, true, true, true};
    std::string pair_weight_mode_text = "interp";
    // Electron-stage factor A(Q2, W) of the pair weights, a TH2D written by
    // build_pair_weight.py into the SAME file as the surfaces: per (Q2, W)
    // cell, the largest product the builder's sample realizes there (times
    // a margin, capped at 1). The pair accept is split as A, applied before
    // anything decays, times w / A after -- the same events are kept as
    // with w alone, but the full decay chain is only built where the cell
    // can use it. Tied to the surfaces it was built from: it is ignored
    // unless it comes from the file the pair_weight lines name.
    std::string pair_stage1_file;
    std::string pair_stage1_name = "w_pair_stage1";
    // Slower-particle momentum factor w(Q2, W, |p_slow|): |p| in the lab of
    // the slower of the two final-state particles of species slow_p_pid
    // (default 2212, the slower proton). The pair surfaces fix each pair's
    // mass and -t' but not how the two protons share the momentum transfer
    // within an event -- (slow, fast) versus (medium, medium) -- which the
    // proposal's t_slope otherwise decides and the slow-proton acceptance is
    // sensitive to. Fitted JOINTLY with the pair surfaces by
    // build_pair_weight.py --slow-target and applied as one more factor of
    // the same product, so it must come from the pair surfaces' file.
    std::string slow_p_file;
    std::string slow_p_name;
    int slow_p_pid = 2212;

    // Consume one `key: value(s)` line of the input card (key already
    // stripped of its trailing colon). Returns true if the key belongs to
    // the weighting configuration, false so the caller can try its own
    // keys.
    bool parseKey(const std::string &key, std::istringstream &iss) {
        if (key == "weight_func") {
            readFileAndName(iss, weight_func_file, weight_func_name);
        } else if (key == "xsec_weight") {
            readFileAndName(iss, xsec_weight_file, xsec_weight_name);
        } else if (key == "xsec_weight_mode") {
            std::string val; iss >> val;
            xsec_weight_interp = (val != "bin");
            if (val != "interp" && val != "bin") {
                std::cerr << "WARNING: unrecognized xsec_weight_mode '" << val
                          << "'; using interp." << std::endl;
            }
        } else if (key == "pair_weight_mode") {
            std::string val; iss >> val;
            if (!parsePairMode(val)) {
                std::cerr << "WARNING: unrecognized pair_weight_mode '" << val
                          << "' (interp, bin, hybrid or four comma-separated "
                          << "interp/bin); using interp." << std::endl;
                parsePairMode("interp");
            }
        } else if (key == "pair_weight") {
            // pair_weight: file.root hist_name pidA pidB  (all four required:
            // several surfaces can live in one file, so the name is not
            // defaulted)
            PairWeight pw;
            if (!(iss >> pw.file >> pw.name >> pw.pidA >> pw.pidB)) {
                std::cerr << "WARNING: pair_weight needs '<file> <hist> "
                          << "<pidA> <pidB>'; line ignored." << std::endl;
            } else {
                // A repeated line would apply the surface twice -- w^2 per
                // event, and a keep fraction that collapses quadratically.
                bool dup = false;
                for (const auto &q : pair_weights) {
                    if (q.pidA == pw.pidA && q.pidB == pw.pidB) dup = true;
                }
                if (dup) {
                    std::cerr << "WARNING: pair_weight for (" << pw.pidA << ", "
                              << pw.pidB << ") given more than once; keeping "
                              << "the first line only." << std::endl;
                } else {
                    pair_weights.push_back(pw);
                }
            }
        } else if (key == "pair_weight_stage1") {
            readFileAndName(iss, pair_stage1_file, pair_stage1_name);
        } else if (key == "slow_p_weight") {
            // slow_p_weight: file.root hist_name [pid]
            std::string f, h;
            if (!(iss >> f >> h)) {
                std::cerr << "WARNING: slow_p_weight needs '<file> <hist> [<pid>]'; "
                          << "line ignored." << std::endl;
            } else {
                slow_p_file = f;
                slow_p_name = h;
                int pid;
                if (iss >> pid) slow_p_pid = pid;
            }
        } else {
            return false;
        }
        return true;
    }

    // interp | bin | hybrid | four comma-separated interp/bin, one per axis
    // (Q2, W, M or |p|, -t'). False (and nothing set) on anything else.
    bool parsePairMode(const std::string &val) {
        std::string spec = val;
        if (val == "interp") spec = "interp,interp,interp,interp";
        else if (val == "bin") spec = "bin,bin,bin,bin";
        else if (val == "hybrid") spec = "bin,bin,interp,interp";
        bool ax[4];
        std::istringstream ss(spec);
        std::string tok;
        int n = 0;
        while (std::getline(ss, tok, ',')) {
            if (n >= 4 || (tok != "interp" && tok != "bin")) return false;
            ax[n++] = (tok == "interp");
        }
        if (n != 4) return false;
        for (int d = 0; d < 4; ++d) pair_weight_axis[d] = ax[d];
        pair_weight_mode_text = (val == "interp" || val == "bin") ? val : spec;
        return true;
    }

private:
    // `<key>: path/to/file.root  [hist_name]` -- the name keeps its
    // default when omitted.
    static void readFileAndName(std::istringstream &iss,
                                std::string &file, std::string &name) {
        std::string fname, hname;
        iss >> fname;
        if (iss >> hname) name = hname;
        file = fname;
    }
};

// ---------------------------------------------------------------------
// What a fully built event looks like to the weighter. The generator
// fills this once per event after the decay chain; the weighter reads
// whichever members its surfaces need.
// ---------------------------------------------------------------------
struct EventKinematics {
    double Q2  = 0.0;   // -q^2 of the virtual photon [GeV^2]
    double Ep  = 0.0;   // scattered-electron energy [GeV]
    double W   = 0.0;   // hadronic invariant mass [GeV]
    double M_X = 0.0;   // invariant mass of the intermediate X from the
                        // first vertex, from the TRUTH 4-vector -- the
                        // final state holds two protons and picking the
                        // one that came from X is ambiguous downstream,
                        // while here it is exact by construction.
    double M_target = 0.93827208816;   // target mass, at rest [GeV]; -t of
                                       // the rest of an event is taken from it
    // Final-state (pdg, 4-vector) list, for surfaces that reshape
    // particle-level variables such as the proton momenta.
    const std::vector<std::pair<int, TLorentzVector>> *final_particles = nullptr;
};

// ---------------------------------------------------------------------
// The weighter. Owns the ROOT files behind the surfaces, so it is
// non-copyable; construct it once in the driver and pass it around by
// pointer/reference.
// ---------------------------------------------------------------------
class EventWeighter {
public:
    explicit EventWeighter(const WeightConfig &cfg) : cfg_(cfg) {}
    ~EventWeighter() { close(); }
    EventWeighter(const EventWeighter &) = delete;
    EventWeighter &operator=(const EventWeighter &) = delete;

    // Open every surface named in the config. A surface that fails to
    // load is reported and skipped (the run continues unweighted in that
    // variable), matching the generator's previous behaviour.
    void load() {
        // TFile::Open makes the new file the current directory; anything
        // the caller books afterwards would then be owned by it and die
        // with it. Restore gDirectory so loading is side-effect free.
        TDirectory *saved = gDirectory;

        if (!cfg_.weight_func_file.empty() &&
            q2ep_.open(cfg_.weight_func_file, cfg_.weight_func_name, "weight_func")) {
            std::cout << "Continuous weight function enabled: "
                      << cfg_.weight_func_file << ":" << cfg_.weight_func_name
                      << "  (bilinear Interpolate on Q2, E')" << std::endl;
        }
        if (!cfg_.xsec_weight_file.empty() &&
            xsec_.open(cfg_.xsec_weight_file, cfg_.xsec_weight_name, "xsec_weight")) {
            std::cout << "Cross-section weight enabled: "
                      << cfg_.xsec_weight_file << ":" << cfg_.xsec_weight_name
                      << "  (" << (cfg_.xsec_weight_interp ? "trilinear Interpolate"
                                                           : "per-bin lookup")
                      << " on Q2, W, M_X)" << std::endl;
        }
        // The pair surfaces are fitted JOINTLY (build_pair_weight.py rakes
        // them against each other on one sample), so applying a subset is
        // not "partially weighted", it is wrong. One failure drops them all.
        bool pairs_ok = true;
        for (const auto &pw : cfg_.pair_weights) {
            PairSurface ps;
            ps.pidA = pw.pidA;
            ps.pidB = pw.pidB;
            if (!ps.open(pw.file, pw.name, "pair_weight")) { pairs_ok = false; break; }
            const bool four = ps.usesRestT();
            std::cout << "Pair-mass weight enabled: " << pw.file << ":" << pw.name
                      << "  (" << modeDescription(four ? 4 : 3)
                      << " on Q2, W, M(" << pw.pidA << "," << pw.pidB << ")"
                      << (four ? ", -t' of the rest" : "")
                      << ", product over all such pairs)" << std::endl;
            pairs_.push_back(std::move(ps));
        }
        // The slower-particle factor belongs to the same joint fit: it needs
        // the pair surfaces of its own file, and if it fails to load the
        // pair product it was fitted with is incomplete -- drop them all.
        if (pairs_ok && !cfg_.slow_p_file.empty()) {
            bool same_file = false;
            for (const auto &pw : cfg_.pair_weights) {
                if (pw.file == cfg_.slow_p_file) same_file = true;
            }
            if (pairs_.empty() || !same_file) {
                std::cerr << "ERROR: slow_p_weight (" << cfg_.slow_p_file << ") must come "
                          << "from the file of the pair_weight surfaces it was fitted "
                          << "with; ALL pair weights are disabled." << std::endl;
                pairs_ok = false;
            } else {
                slow_.pidA = slow_.pidB = cfg_.slow_p_pid;
                if (!slow_.open(cfg_.slow_p_file, cfg_.slow_p_name, "slow_p_weight")
                    || slow_.usesRestT()) {
                    if (slow_.usesRestT())
                        std::cerr << "ERROR: slow_p_weight '" << cfg_.slow_p_name
                                  << "' must be a TH3D (Q2, W, |p|)." << std::endl;
                    slow_.close();
                    pairs_ok = false;
                } else {
                    std::cout << "Slower-particle momentum weight enabled: "
                              << cfg_.slow_p_file << ":" << cfg_.slow_p_name << "  ("
                              << modeDescription(3, true)
                              << " on Q2, W, |p| of the slower " << cfg_.slow_p_pid
                              << ", one more factor of the pair product)" << std::endl;
                }
            }
        }
        if (!pairs_ok) {
            std::cerr << "ERROR: a pair_weight surface failed to load; the "
                      << "pair surfaces are fitted jointly, so ALL of them "
                      << "are disabled." << std::endl;
            for (auto &ps : pairs_) ps.close();
            pairs_.clear();
            slow_.close();
        }
        // The electron-stage factor holds the realized maxima of the
        // product of THESE surfaces; with any other surfaces, or none,
        // dividing it out would reshape the run. So it loads only next to
        // the pair surfaces of its own file -- and without it the pair
        // stage keeps w as before.
        if (!cfg_.pair_stage1_file.empty()) {
            bool same_file = false;
            for (const auto &pw : cfg_.pair_weights) {
                if (pw.file == cfg_.pair_stage1_file) same_file = true;
            }
            if (pairs_.empty()) {
                std::cerr << "WARNING: pair_weight_stage1 without active pair_weight "
                          << "surfaces; ignored." << std::endl;
            } else if (!same_file) {
                std::cerr << "ERROR: pair_weight_stage1 (" << cfg_.pair_stage1_file
                          << ") must come from the file of the pair_weight "
                          << "surfaces it was built for; electron stage disabled, "
                          << "the pair stage keeps w." << std::endl;
            } else if (stage1_.open(cfg_.pair_stage1_file, cfg_.pair_stage1_name,
                                    "pair_weight_stage1")) {
                std::cout << "Pair-weight electron stage enabled: "
                          << cfg_.pair_stage1_file << ":" << cfg_.pair_stage1_name
                          << "  (per-bin A(Q2, W) before decay; the pair stage "
                          << "keeps w / A)" << std::endl;
            }
        }
        if (xsec_.hist && !pairs_.empty()) {
            std::cerr << "WARNING: xsec_weight and pair_weight are both active. "
                      << "Both reshape the (Q2, W) marginal, so the run will "
                      << "be corrected twice in Q2 and W." << std::endl;
        }

        if (saved) saved->cd(); else gROOT->cd();
    }

    void close() {
        q2ep_.close();
        xsec_.close();
        stage1_.close();
        slow_.close();
        for (auto &ps : pairs_) ps.close();
        pairs_.clear();
    }

    bool hasElectronStage() const {
        return q2ep_.hist != nullptr || stage1_.hist != nullptr;
    }
    bool hasEventStage()    const {
        return xsec_.hist != nullptr || !pairs_.empty();
    }

    // -----------------------------------------------------------------
    // Stage 1: at electron-sampling time, before anything is decayed.
    // Keep the proposal (Q2, E') with probability w(Q2, E').
    // -----------------------------------------------------------------
    bool acceptElectron(double Q2, double Ep, TRandom3 &rnd) {
        if (!q2ep_.hist) return true;
        if (!keep(q2ep_.interpolate(Q2, Ep), rnd)) { ++n_reject_electron_; return false; }
        return true;
    }

    // -----------------------------------------------------------------
    // Stage 1b: the pair weights' electron-stage factor. Once the electron
    // fixes Q2 and W -- before the intermediate mass is drawn or anything
    // decays -- keep the event with probability A(Q2, W); acceptPairs then
    // keeps w / A, so together they keep w. Q2 and W must be the event's
    // own (-q^2 and the hadronic mass), the values acceptPairs is handed.
    // -----------------------------------------------------------------
    bool acceptPairStage1(double Q2, double W, TRandom3 &rnd) {
        if (!stage1_.hist) return true;
        if (!keep(stage1Factor(Q2, W), rnd)) { ++n_reject_stage1_; return false; }
        return true;
    }

    // -----------------------------------------------------------------
    // Stage 2: once the whole event exists. Each surface is an
    // independent accept-reject; an event has to survive all of them.
    // -----------------------------------------------------------------
    bool acceptEvent(const EventKinematics &kin, TRandom3 &rnd) {
        if (xsec_.hist && !acceptXsec(kin, rnd))       { ++n_reject_xsec_; return false; }
        if (!pairs_.empty() && !acceptPairs(kin, rnd)) { ++n_reject_pair_; return false; }
        return true;
    }

    // -----------------------------------------------------------------
    // Diagnostics
    // -----------------------------------------------------------------
    long long nRejectElectron() const { return n_reject_electron_; }
    long long nRejectXsec()     const { return n_reject_xsec_; }
    long long nRejectPair()     const { return n_reject_pair_; }
    long long nRejectStage1()   const { return n_reject_stage1_; }
    // Post-decay rejections only: the electron stage retries inside the
    // sampler and never costs the driver an attempt.
    long long nRejectEvent()    const {
        return n_reject_xsec_ + n_reject_pair_;
    }

    void printSummary(std::ostream &os = std::cout) const {
        os << "    - cross-section weight: " << n_reject_xsec_ << std::endl;
        os << "    - pair-mass weight:     " << n_reject_pair_ << std::endl;
        if (n_pair_over_one_ > 0) {
            os << "  (pair-mass weight > 1 on " << n_pair_over_one_
               << " events -- outside the builder's sample; accepted outright)"
               << std::endl;
        }
        if (q2ep_.hist) {
            os << "  (Q2, E') weight rejected " << n_reject_electron_
               << " electron proposals before decay" << std::endl;
        }
        if (stage1_.hist) {
            os << "  (pair-weight electron stage rejected " << n_reject_stage1_
               << " electrons before decay)" << std::endl;
            if (n_stage1_over_one_ > 0) {
                os << "  (pair weight above its (Q2, W) electron-stage factor on "
                   << n_stage1_over_one_ << " events -- kept with A instead of w, "
                   << "i.e. under-generated there; rebuild with a larger "
                   << "--stage1-margin if that is not negligible)" << std::endl;
            }
        }
    }

private:
    // -----------------------------------------------------------------
    // One histogram in one ROOT file, with the range checks that every
    // surface needs. TH::Interpolate returns 0 outside the hull of the
    // bin centers, so a point outside the axis RANGE is rejected outright
    // (the surface says nothing there) and the caller decides how to
    // treat the half-bin band between range and hull.
    // -----------------------------------------------------------------
    template <class H>
    struct Surface {
        TFile *file = nullptr;
        H     *hist = nullptr;

        bool open(const std::string &fname, const std::string &hname,
                  const char *label) {
            file = TFile::Open(fname.c_str(), "READ");
            if (!file || file->IsZombie()) {
                std::cerr << "ERROR: cannot open " << label << " file "
                          << fname << std::endl;
                close();
                return false;
            }
            hist = dynamic_cast<H *>(file->Get(hname.c_str()));
            if (!hist) {
                std::cerr << "ERROR: " << H::Class_Name() << " '" << hname
                          << "' not found in " << fname << std::endl;
                close();
                return false;
            }
            return true;
        }

        void close() {
            hist = nullptr;
            if (file) { file->Close(); delete file; file = nullptr; }
        }

        static bool inRange(const TAxis *ax, double x) {
            return x > ax->GetXmin() && x < ax->GetXmax();
        }
        // Clamp into the hull of the bin centers, where Interpolate is
        // defined. Strictly inside at the top: TH::Interpolate treats a
        // point AT the last center as outside the domain and returns 0,
        // so clamping onto it would silently reject the whole outer
        // half-bin.
        static double clampToCenters(const TAxis *ax, double x) {
            const double lo = ax->GetBinCenter(1);
            const double hi = std::nextafter(ax->GetBinCenter(ax->GetNbins()), lo);
            return std::min(std::max(x, lo), hi);
        }
    };

    // 2-D: bilinear interpolation between bin centers -> a smooth w(x, y).
    struct Surface2D : Surface<TH2D> {
        double interpolate(double x, double y) const {
            // Outside the interior Interpolate returns 0 -> reject.
            if (!inRange(hist->GetXaxis(), x) ||
                !inRange(hist->GetYaxis(), y)) return 0.0;
            return hist->Interpolate(x, y);
        }
    };

    // 3-D: per-bin lookup (see WeightConfig::xsec_weight_interp) or
    // trilinear interpolation.
    struct Surface3D : Surface<TH3D> {
        double evaluate(double x, double y, double z, bool interp) const {
            const TAxis *xa = hist->GetXaxis();
            const TAxis *ya = hist->GetYaxis();
            const TAxis *za = hist->GetZaxis();
            if (!inRange(xa, x) || !inRange(ya, y) || !inRange(za, z)) return 0.0;

            if (!interp) {
                // Piecewise-constant lookup: the event takes the weight of
                // the bin it lands in -- exact closure for a per-bin ratio
                // d/g, by construction.
                return hist->GetBinContent(xa->FindBin(x), ya->FindBin(y),
                                           za->FindBin(z));
            }
            // Inside the range but within half a bin of an edge, TH3::
            // Interpolate returns 0 -- it only interpolates inside the hull
            // of the BIN CENTERS. On a coarse axis that is a large slice of
            // the range (with 4 Q2 bins over [1,7] it silently discards
            // Q2 < 1.5 and Q2 > 5.75), so clamp into the hull.
            return hist->Interpolate(clampToCenters(xa, x),
                                     clampToCenters(ya, y),
                                     clampToCenters(za, z));
        }
    };

    // One pair_weight line: a 3-D surface (TH3D, Q2, W, M_AB) or a 4-D one
    // (THnD, Q2, W, M_AB, -t' of the rest) plus the species pair it is
    // evaluated on. Unlike the other surfaces, a pair mass OUTSIDE the M
    // range is not a rejection: the builder stores a pass-through factor
    // in the M under/overflow bins for every (Q2, W) column (an entry the
    // surface knows nothing about must not veto the event, whose OTHER
    // pairing the data still counts), and along -t' too for a 4-D surface.
    // Q2 or W outside the grid is still outside the analysis domain -> 0.
    // Inside, either the bin's value or multilinear interpolation between
    // bin centers (clamped into the hull), whichever the surface was
    // fitted for.
    struct PairSurface : Surface3D {
        THnD *hn = nullptr;   // set instead of `hist` for a 4-D surface
        int pidA = 0;
        int pidB = 0;

        // The class in the file decides the dimension: TH3D or 4-D THnD.
        bool open(const std::string &fname, const std::string &hname,
                  const char *label) {
            file = TFile::Open(fname.c_str(), "READ");
            if (!file || file->IsZombie()) {
                std::cerr << "ERROR: cannot open " << label << " file "
                          << fname << std::endl;
                close();
                return false;
            }
            TObject *obj = file->Get(hname.c_str());
            hist = dynamic_cast<TH3D *>(obj);
            hn = dynamic_cast<THnD *>(obj);
            if (hn && hn->GetNdimensions() != 4) hn = nullptr;
            if (!hist && !hn) {
                std::cerr << "ERROR: no TH3D or 4-D THnD '" << hname
                          << "' in " << fname << std::endl;
                close();
                return false;
            }
            return true;
        }

        void close() {
            hn = nullptr;
            Surface3D::close();
        }

        bool usesRestT() const { return hn != nullptr; }

        // axes: per axis (Q2, W, M, -t'), interpolate (true) or the event's
        // own bin (false); a TH3D uses the first three.
        double lookup(double q2, double w, double m, double tp, const bool *axes) const {
            if (hn) return lookup4(q2, w, m, tp, axes);
            const TAxis *xa = hist->GetXaxis();
            const TAxis *ya = hist->GetYaxis();
            const TAxis *za = hist->GetZaxis();
            if (!inRange(xa, q2) || !inRange(ya, w)) return 0.0;
            if (!inRange(za, m) || !(axes[0] || axes[1] || axes[2])) {
                // FindBin returns 0 / nbins+1 outside the axis: the bins
                // the pass-through factor lives in.
                return hist->GetBinContent(xa->FindBin(q2), ya->FindBin(w),
                                           za->FindBin(m));
            }
            if (axes[0] && axes[1] && axes[2]) {
                return hist->Interpolate(clampToCenters(xa, q2),
                                         clampToCenters(ya, w),
                                         clampToCenters(za, m));
            }
            const TAxis *ax[3] = {xa, ya, za};
            const double x[3] = {q2, w, m};
            return multilinear<3>(ax, x, axes, [this](const Int_t *i) {
                return hist->GetBinContent(i[0], i[1], i[2]);
            });
        }

        double lookup4(double q2, double w, double m, double tp, const bool *axes) const {
            const TAxis *ax[4] = {hn->GetAxis(0), hn->GetAxis(1),
                                  hn->GetAxis(2), hn->GetAxis(3)};
            const double x[4] = {q2, w, m, tp};
            if (!inRange(ax[0], q2) || !inRange(ax[1], w)) return 0.0;
            if (!inRange(ax[2], m) || !inRange(ax[3], tp)
                || !(axes[0] || axes[1] || axes[2] || axes[3])) {
                // FindFixBin returns 0 / nbins+1 outside the axis: the bins
                // the pass-through factor lives in.
                Int_t idx[4];
                for (int d = 0; d < 4; ++d) idx[d] = ax[d]->FindFixBin(x[d]);
                return hn->GetBinContent(hn->GetBin(idx));
            }
            return multilinear<4>(ax, x, axes, [this](const Int_t *i) {
                return hn->GetBinContent(hn->GetBin(i));
            });
        }

        // Multilinear between bin centers, clamped into their hull, on the
        // axes with interp[d] true -- the D-dimensional TH3::Interpolate --
        // and the event's own bin on the others: the node blend
        // build_pair_weight.py fitted (interp_nodes_nd). Caller has checked
        // that x is inside every axis range.
        template <int D, class Get>
        static double multilinear(const TAxis *const *ax, const double *x,
                                  const bool *interp, Get get) {
            Int_t lo[D];
            double f[D];
            for (int d = 0; d < D; ++d) {
                const int n = ax[d]->GetNbins();
                f[d] = 0.0;
                if (!interp[d]) { lo[d] = ax[d]->FindFixBin(x[d]); continue; }
                if (n == 1) { lo[d] = 1; continue; }
                const double xc = std::min(std::max(x[d], ax[d]->GetBinCenter(1)),
                                           ax[d]->GetBinCenter(n));
                int j = ax[d]->FindFixBin(xc);
                if (xc < ax[d]->GetBinCenter(j)) --j;
                j = std::min(std::max(j, 1), n - 1);
                const double c0 = ax[d]->GetBinCenter(j), c1 = ax[d]->GetBinCenter(j + 1);
                lo[d] = j;
                f[d] = std::min(std::max((xc - c0) / (c1 - c0), 0.0), 1.0);
            }
            double sum = 0.0;
            Int_t idx[D];
            for (int corner = 0; corner < (1 << D); ++corner) {
                double lam = 1.0;
                for (int d = 0; d < D; ++d) {
                    const int up = (corner >> (D - 1 - d)) & 1;
                    idx[d] = std::min(lo[d] + up, ax[d]->GetNbins());
                    lam *= up ? f[d] : 1.0 - f[d];
                }
                if (lam > 0.0) sum += lam * get(idx);
            }
            return sum;
        }
    };

    // -t' of everything the (i, j) pair leaves out, the scattered electron
    // aside -- for e p -> e' p p pbar the third hadron. With the target at
    // rest, -t = -(P_target - p_rest)^2 = 2 m_t E_rest - m_t^2 - m_rest^2,
    // and -t_min is that of gamma*(Q2) + target -> (pair)(M) + rest at the
    // event's W. The same formulas as truth_ntuple.pair_entries and the
    // analysis's cross_section._t_range.
    static double restMinusTPrime(const EventKinematics &kin,
                                  const std::vector<std::pair<int, TLorentzVector>> &fp,
                                  size_t i, size_t j, double m) {
        TLorentzVector rest;
        for (size_t k = 0; k < fp.size(); ++k) {
            if (k == i || k == j || fp[k].first == 11) continue;
            rest += fp[k].second;
        }
        const double mt = kin.M_target, W = kin.W, Q2 = kin.Q2;
        const double r2 = rest.M2();
        const double minus_t = 2.0 * mt * rest.E() - mt * mt - r2;
        const double E1 = (W * W - Q2 - mt * mt) / (2.0 * W);
        const double p1 = std::sqrt(std::max(E1 * E1 + Q2, 0.0));
        const double E3 = (W * W + m * m - r2) / (2.0 * W);
        const double p3 = std::sqrt(std::max(E3 * E3 - m * m, 0.0));
        return minus_t - (Q2 - m * m + 2.0 * E1 * E3 - 2.0 * p1 * p3);
    }

    // Accept-reject on a weight normalized to max 1.
    static bool keep(double w, TRandom3 &rnd) {
        if (!std::isfinite(w) || w <= 0.0) return false;
        return rnd.Uniform() <= w;
    }

    // w(Q2, W, M_X). Outside the histogram range the cross section says
    // nothing, so the event is rejected: that is the domain the user
    // asked for.
    bool acceptXsec(const EventKinematics &kin, TRandom3 &rnd) const {
        return keep(xsec_.evaluate(kin.Q2, kin.W, kin.M_X,
                                   cfg_.xsec_weight_interp), rnd);
    }

    // Product over every pair_weight surface and, within each, over every
    // (pidA, pidB) pair the final state offers -- each unordered pair once
    // when A == B, each (A, B) combination once otherwise. The lookup mode
    // is whatever the surfaces were fitted with (pair_weight_mode); the
    // interpolation is part of the fitted model, not a smoothing applied
    // afterwards. The builder normalizes the PRODUCT's largest value on its
    // sample to 1 (a single factor may then exceed 1), so the product is a
    // valid accept probability as it stands. An event with no such pair at
    // all is rejected: the surface says nothing about it.
    bool acceptPairs(const EventKinematics &kin, TRandom3 &rnd) const {
        if (!kin.final_particles) return false;
        const auto &fp = *kin.final_particles;
        double w = 1.0;
        for (const auto &ps : pairs_) {
            int n_pairs = 0;
            for (size_t i = 0; i < fp.size(); ++i) {
                if (fp[i].first != ps.pidA) continue;
                for (size_t j = (ps.pidA == ps.pidB ? i + 1 : 0); j < fp.size(); ++j) {
                    if (j == i || fp[j].first != ps.pidB) continue;
                    const double m = (fp[i].second + fp[j].second).M();
                    const double tp = ps.usesRestT() ? restMinusTPrime(kin, fp, i, j, m) : 0.0;
                    w *= ps.lookup(kin.Q2, kin.W, m, tp, cfg_.pair_weight_axis);
                    if (!(w > 0.0)) return false;
                    ++n_pairs;
                }
            }
            if (n_pairs == 0) return false;
        }
        // The slower-particle factor: |p| of the slower of the (at least two)
        // particles of its species. Outside the |p| range it reads the
        // pass-through factor in the under/overflow bins, as the pair
        // surfaces do along M; Q2 or W outside the grid gives 0.
        if (slow_.hist) {
            double p1 = -1.0, p2 = -1.0;   // the two smallest |p|, p1 <= p2
            int n = 0;
            for (const auto &pr : fp) {
                if (pr.first != slow_.pidA) continue;
                const double p = pr.second.P();
                ++n;
                if (p1 < 0.0 || p < p1) { p2 = p1; p1 = p; }
                else if (p2 < 0.0 || p < p2) { p2 = p; }
            }
            if (n < 2) return false;
            w *= slow_.lookup(kin.Q2, kin.W, p1, 0.0, cfg_.pair_weight_axis);
            if (!(w > 0.0)) return false;
        }
        // The builder normalizes to the largest factor realized on ITS
        // sample; a product above 1 means this event sits where that
        // sample had nothing, and is accepted outright. Counted, so it
        // cannot pass unnoticed.
        if (w > 1.0) ++n_pair_over_one_;
        if (stage1_.hist) {
            // acceptPairStage1 already kept this event with probability
            // A(Q2, W); keeping w / A here makes the total w. A product above
            // its cell's A (the builder's sample never reached it there) is
            // kept outright, i.e. with A instead of w -- counted.
            const double a = stage1Factor(kin.Q2, kin.W);
            if (!(a > 0.0)) return false;   // stage 1 cannot have kept it
            w /= a;
            if (w > 1.0) ++n_stage1_over_one_;
        }
        return keep(w, rnd);
    }

    // A(Q2, W): the bin the event falls in, 0 outside the grid -- where
    // every pair surface is 0 as well, so nothing is lost there.
    double stage1Factor(double Q2, double W) const {
        const TAxis *xa = stage1_.hist->GetXaxis();
        const TAxis *ya = stage1_.hist->GetYaxis();
        if (!Surface2D::inRange(xa, Q2) || !Surface2D::inRange(ya, W)) return 0.0;
        return stage1_.hist->GetBinContent(xa->FindFixBin(Q2), ya->FindFixBin(W));
    }

    // How the pair surfaces are read, for the load messages.
    std::string modeDescription(int nd, bool slow = false) const {
        const char *names[4] = {"Q2", "W", slow ? "|p|" : "M", "-t'"};
        const bool *a = cfg_.pair_weight_axis;
        bool all = true, none = true;
        for (int d = 0; d < nd; ++d) { all = all && a[d]; none = none && !a[d]; }
        if (none) return "per-bin lookup";
        if (all) return nd == 4 ? "quadrilinear" : "trilinear Interpolate";
        std::string on, off;
        for (int d = 0; d < nd; ++d) {
            std::string &s = a[d] ? on : off;
            if (!s.empty()) s += ", ";
            s += names[d];
        }
        return "per bin in " + off + " and interpolated in " + on + ";";
    }

    WeightConfig cfg_;
    Surface2D q2ep_;   // weight_func
    Surface3D xsec_;   // xsec_weight
    std::vector<PairSurface> pairs_;   // pair_weight (one per line)
    Surface2D stage1_;   // pair_weight_stage1
    PairSurface slow_;   // slow_p_weight: a 3-D pair-style surface on |p_slow|

    long long n_reject_electron_ = 0;
    long long n_reject_xsec_     = 0;
    long long n_reject_pair_     = 0;
    long long n_reject_stage1_   = 0;
    mutable long long n_pair_over_one_ = 0;
    mutable long long n_stage1_over_one_ = 0;
};

#endif // EVENT_WEIGHTER_H
