#include <limits>
#include <TROOT.h>
#include <TFile.h>
#include <TTree.h>
#include <TH1D.h>
#include <TH3D.h>
#include <TH2D.h>
#include <TCanvas.h>
#include <TF1.h>
#include <TLorentzVector.h>
#include <TRandom3.h>
#include <TMath.h>
#include <TGenPhaseSpace.h>
#include <TLegend.h>

#include "EventWeighter.h"

#include <vector>
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>

using namespace std;

// ---------------------------------------------------------
// PDG masses (GeV)
// ---------------------------------------------------------
struct PDG {
    static constexpr double proton   = 0.9382720813;
    static constexpr double pion     = 0.13957039;
    static constexpr double pion0    = 0.1349768;
    static constexpr double electron = 0.0005109989461;
    static constexpr double Kp       = 0.493677;
    static constexpr double Xi       = 1.32171;
    static constexpr double photon   = 0.0;
    static constexpr double neutron  = 0.9395654133;
};

struct MassSpec {
    std::string func = "fixed";
    double val = 0.0;
    double width = 0.0;
    bool enabled = false; // false => fall back to getMass() or fixed override
};

static std::map<int, MassSpec> customMassSpec;

// "mass_<pdg>: ps" (or phasespace): the first-vertex X mass drawn from three-body
// phase space at each event's own W -- see samplePhaseSpaceMass.
bool isPhaseSpaceMass(const std::string& f) {
    return f == "ps" || f == "PS" || f == "phasespace" || f == "phase_space";
}

// Custom mass overrides (for fake PDGs like 9999, 9998, etc.)
static std::map<int,double> customMass;

// ---------------------------------------------------------
// Helper functions
// ---------------------------------------------------------
double getMass(int pdg) {
    auto it = customMass.find(pdg);
    if (it != customMass.end()) return it->second;

    switch (pdg) {
        case 2212:   // p
        case -2212:  // pbar
            return PDG::proton;
        case 211:    // pi+
        case -211:   // pi-
            return PDG::pion;
        case 111:    // pi0
            return PDG::pion0;
        case 2112:   // n
        case -2112:  // nbar
            return PDG::neutron;
        case 11:     // e-
        case -11:    // e+
            return PDG::electron;
        case 321:
        case -321:
            return PDG::Kp;
        case 3312:
        case -3312:
            return PDG::Xi;
        default:
            return 0.0;
    }
}

double sampleMassInput(std::string func,
                       float mass_val,
                       float mass_width,
                       TRandom3 &rnd)
{
    if (func == "fixed") {
        return mass_val;

    } else if (func == "gaussian" || func == "gauss") {
        return rnd.Gaus(mass_val, mass_width);

    } else if (func == "uniform") {
        return rnd.Uniform(mass_val - mass_width,
                           mass_val + mass_width);

    } else if (func == "breitwigner" || func == "bw"
            || func == "BW" || func == "BreitWigner") {
        return rnd.BreitWigner(mass_val, mass_width);

    } else if (isPhaseSpaceMass(func)) {
        static bool warned = false;
        if (!warned) {
            cerr << "ERROR: mass function '" << func << "' needs the event's W and is only "
                 << "defined for the X at the first vertex (and dr_mass).\n";
            warned = true;
        }
        return NAN;

    } else {
        cerr << "WARNING: unrecognized mass sampling function '"
             << func << "'. Using fixed value.\n";
        return mass_val;
    }
}

double getMassSampled(int pdg, TRandom3 &rnd,
                      double m_min = 0.0,
                      int max_tries = 20000,
                      bool *ok = nullptr)
{
    // default: fixed mass from table/override
    auto it = customMassSpec.find(pdg);
    if (it == customMassSpec.end() || !it->second.enabled) {
        double m = getMass(pdg);
        bool pass = std::isfinite(m) && (m >= m_min) && (m > 0.0);
        if (ok) *ok = pass;
        return pass ? m : 0.0;
    }

    const auto &spec = it->second;

    for (int i = 0; i < max_tries; ++i) {
        double m = sampleMassInput(spec.func, (float)spec.val, (float)spec.width, rnd);
        if (!std::isfinite(m)) continue;
        if (m <= 0.0) continue;
        if (m < m_min) continue;     // threshold cut
        if (ok) *ok = true;
        return m;
    }

    if (ok) *ok = false;
    return 0.0; // caller should treat as failure and skip event
}

double parentDecayThreshold(int parent_pdg,
                            const std::map<int, std::vector<int>>& decay_map)
{
    auto it = decay_map.find(parent_pdg);
    if (it == decay_map.end()) return 0.0;

    double thr = 0.0;
    for (int d : it->second) thr += getMass(d);
    return thr;
}

bool sampleIntermediateAboveThreshold(int pdg,
                                      TRandom3& rnd,
                                      const std::map<int, std::vector<int>>& decay_map,
                                      double& m_out,
                                      int max_tries = 5000)
{
    // if no decay, no threshold constraint needed
    double thr = parentDecayThreshold(pdg, decay_map);

    for (int i = 0; i < max_tries; ++i) {
        double m = getMassSampled(pdg, rnd);
        if (!std::isfinite(m) || m <= 0.0) continue;
        if (m < thr) continue;
        m_out = m;
        return true;
    }
    return false;
}

struct Range {
    double min;
    double max;
    bool is_range; // true = sample uniformly, false = single value
    double sample(TRandom3 &rnd) const {
        return is_range ? rnd.Uniform(min, max) : min;
    }
};

struct ReadInput {
    int num_events        = 0;
    double beam_energy    = 0;
    int    target_pid     = 2212;
    Range Q2_range        {0,0,false};
    Range E_range         {0,0,false};
    Range theta_range     {0,0,false}; // stored in radians
    double W_min          = 0;
    double t_slope        = 0;
    // u-channel share of the first vertex: with probability u_fraction an
    // event puts its slope (u_slope) on u' instead of t', so X comes out
    // backward and the recoil forward. 0 = t-channel only (the old behaviour).
    double u_slope        = 0;
    double u_fraction     = 0;
    // Double-Regge share: with probability dr_fraction an event is not
    // W -> recoil + X(-> d1 d2) with an isotropic X decay but a double-Regge
    // topology. The X daughter dr_top_pid (default the pbar) comes off the
    // photon vertex, with slope dr_slope on t1' = |t1 - t1_max|,
    // t1 = (q - p_top)^2; the recoil comes off the target vertex with t_slope
    // as usual; the other X daughter sits in between. Generated sequentially:
    // the (top + middle) pair mass from dr_mass (default: the X mass spec),
    // W -> recoil + pair with t_slope, then the pair 'decay' with the top
    // particle drawn forward along q in the pair rest frame. The DR events are
    // always t-channel at the target vertex (u_fraction acts on the rest).
    double dr_fraction    = 0;
    double dr_slope       = 0;
    int    dr_top_pid     = -2212;
    MassSpec dr_mass;     // enabled == false -> same spec as X
    std::string reaction;
    bool print_debug      = false;
    int  progress_every   = 0;     // print "Progress:" every N good events; 0 = every 10%
    bool write_lund       = true;
    bool gen_plots        = false;
    // Data-driven sampling (optional): a ROOT file containing a TH3D
    // with axes (Q2 [GeV^2], E' [GeV], theta_e [deg]) built from real data.
    // If set, the generator samples (Q2, E', theta_e) from this TH3D via
    // TH3::GetRandom3 instead of the uniform Q2/E/theta ranges above.
    std::string data_hist_file;
    std::string data_hist_name = "h_data";
    // Accept-reject weight surfaces (weight_func, xsec_weight,
    // xsec_weight_mode, pair_weight). Parsed and applied by EventWeighter.h; the
    // generator only hands the sampled kinematics over.
    WeightConfig weights;
    // Optional truth ntuple: one row per ACCEPTED event holding
    // (Q2, W, M_X, Ep, theta_e) plus the final-state 4-vectors. This is the
    // generator's own proposal density g in exactly the variables the 3-D
    // weights use -- M_X cannot be recovered from the LUND file, where the
    // two protons are interchangeable, and the final-state block lets
    // build_pair_weight.py form the pair masses without re-parsing a
    // multi-GB LUND. build_xsec_weight3d.py / build_pair_weight.py read it
    // as the denominator, and plot_xsec_closure.py as the generated
    // distribution to compare against the target.
    std::string truth_ntuple_file;
};

// Two-body decay result
struct DecayResult {
    TLorentzVector d1_lab;
    TLorentzVector d2_lab;
    double t_min;
    double t_max;
};

double twoBodyMomentum(double M, double m1, double m2) {
    if (M <= m1 + m2) return NAN;
    double term = (M*M - (m1+m2)*(m1+m2)) * (M*M - (m1-m2)*(m1-m2));
    return 0.5/M * sqrt(term);
}

// ---------------------------------------------------------
// Phase-space mass for the X at the first vertex ("mass_<pdg>: ps").
// For W -> recoil(m_r) + X(M), X -> d1 d2, three-body phase space at fixed W is
//     dPhi_3 ~ p*(W; m_r, M) * k*(M; m_d1, m_d2) dM  x  flat decay angles,
// so drawing M from p* k* -- with t_slope 0 and the isotropic X decay -- makes
// every event Dalitz-flat at its own W, and every pairing's mass follows phase
// space. M is drawn per event at that W, so no electron is rejected for want of
// an X mass: the (Q2, E') proposal stays exactly as sampled.
// Accept-reject on [m_d1 + m_d2, W - m_r] under the density's maximum, found on a
// 200-point grid (+5%; the density is smooth and single-peaked, and a draw above
// the bound is counted and reported).
// ---------------------------------------------------------
static long long n_ps_over_bound = 0;

bool samplePhaseSpaceMass(double W, double m_recoil, int pdg_X,
                          const std::map<int, std::vector<int>>& decay_map,
                          TRandom3& rnd, double& m_out)
{
    auto it = decay_map.find(pdg_X);
    if (it == decay_map.end() || it->second.size() != 2) {
        static bool warned = false;
        if (!warned) {
            cerr << "ERROR: mass_" << pdg_X << ": ps needs X to decay to exactly two particles.\n";
            warned = true;
        }
        return false;
    }
    const double md1 = getMass(it->second[0]), md2 = getMass(it->second[1]);
    const double lo = md1 + md2, hi = W - m_recoil;
    if (!(hi > lo)) return false;

    auto density = [&](double M) {
        if (M <= lo || M >= hi) return 0.0;
        return twoBodyMomentum(W, m_recoil, M) * twoBodyMomentum(M, md1, md2);
    };
    double fmax = 0.0;
    const int n_grid = 200;
    for (int i = 1; i < n_grid; ++i) fmax = std::max(fmax, density(lo + (hi - lo) * i / n_grid));
    if (!(fmax > 0.0)) return false;
    fmax *= 1.05;

    for (int i = 0; i < 100000; ++i) {
        const double M = rnd.Uniform(lo, hi);
        const double f = density(M);
        if (f > fmax) ++n_ps_over_bound;
        if (rnd.Uniform(0.0, fmax) < f) { m_out = M; return true; }
    }
    return false;
}

double invariantSquare(const TLorentzVector &a, const TLorentzVector &b, bool use_sum=false) {
    TLorentzVector d = use_sum ? (a+b) : (a-b);
    return d.M2();
}

// ---------------------------------------------------------
// 4-vector sanity helpers (NEW)
// ---------------------------------------------------------
static inline bool finite4(const TLorentzVector& v) {
    return std::isfinite(v.Px()) && std::isfinite(v.Py()) &&
           std::isfinite(v.Pz()) && std::isfinite(v.E());
}

static inline bool nonzeroP(const TLorentzVector& v, double eps=1e-12) {
    const double p2 = v.Px()*v.Px() + v.Py()*v.Py() + v.Pz()*v.Pz();
    return p2 > eps;
}

// ---------------------------------------------------------
// Input file reading
// ---------------------------------------------------------
ReadInput readInputFile(const string &filename) {
    ReadInput input;
    ifstream fin(filename);
    if (!fin.is_open()) {
        cerr << "ERROR: cannot open " << filename << " for reading." << endl;
        return input;
    }

    string line;
    while (getline(fin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        string key;
        if (!(iss >> key)) continue;
        if (key[0] == '#') continue;

        // strip possible trailing colon
        if (!key.empty() && key.back() == ':')
            key.pop_back();

        if (key == "num_events") {
            iss >> input.num_events;
        } else if (key == "beam_energy") {
            iss >> input.beam_energy;
        } else if (key == "target_pid") {
            iss >> input.target_pid;
        } else if (key == "Q2_range") {
            double min,max; iss >> min >> max;
            input.Q2_range = {min, max, true};
        } else if (key == "E_range") {
            double min,max; iss >> min >> max;
            input.E_range = {min, max, true};
        } else if (key == "theta_range") {
            double min_deg, max_deg; iss >> min_deg >> max_deg;
            input.theta_range = {min_deg*TMath::DegToRad(),
                                 max_deg*TMath::DegToRad(),
                                 true};
        } else if (key == "W_min") {
            iss >> input.W_min;
        } else if (key == "t_slope") {
            iss >> input.t_slope;
        } else if (key == "u_slope") {
            iss >> input.u_slope;
        } else if (key == "u_fraction") {
            iss >> input.u_fraction;
            if (!(input.u_fraction >= 0.0 && input.u_fraction <= 1.0)) {
                cerr << "WARNING: u_fraction " << input.u_fraction
                     << " outside [0, 1]; clamped." << endl;
                input.u_fraction = std::clamp(input.u_fraction, 0.0, 1.0);
            }
        } else if (key == "dr_fraction") {
            iss >> input.dr_fraction;
            if (!(input.dr_fraction >= 0.0 && input.dr_fraction <= 1.0)) {
                cerr << "WARNING: dr_fraction " << input.dr_fraction
                     << " outside [0, 1]; clamped." << endl;
                input.dr_fraction = std::clamp(input.dr_fraction, 0.0, 1.0);
            }
        } else if (key == "dr_slope") {
            iss >> input.dr_slope;
        } else if (key == "dr_top_pid") {
            iss >> input.dr_top_pid;
        } else if (key == "dr_mass") {
            // dr_mass: <func> <val> [<width>]   (same functions as mass_<pdg>)
            //          ps                      (phase space at the event's W)
            std::string func, s_val, s_wid;
            if ((iss >> func) && isPhaseSpaceMass(func)) {
                input.dr_mass = MassSpec{"ps", 0.0, 0.0, true};
            } else if (!func.empty() && (iss >> s_val)) {
                double wid = (iss >> s_wid) ? std::stod(s_wid) : 0.0;
                input.dr_mass = MassSpec{func, std::stod(s_val), wid, true};
            } else {
                cerr << "WARNING: dr_mass needs '<func> <val> [<width>]'" << endl;
            }
        } else if (key == "reaction") {
            // rest of the line is the reaction string
            std::string rest;
            std::getline(iss, rest);
            // trim leading spaces
            size_t pos = rest.find_first_not_of(" \t");
            if (pos != string::npos) rest = rest.substr(pos);
            input.reaction = rest;
        } else if (key == "print_debug") {
            std::string val; iss >> val;
            input.print_debug = (val == "true" || val == "1");
        } else if (key == "write_lund") {
            std::string val; iss >> val;
            input.write_lund = (val == "true" || val == "1");
        } else if (key == "gen_plots") {
            std::string val; iss >> val;
            input.gen_plots = (val == "true" || val == "1");
        } else if (key == "progress_every") {
            // progress_every: N  -- a "Progress:" line every N good events
            // (default every 10%); run_local.sh sets 1% for its live display
            iss >> input.progress_every;
        } else if (input.weights.parseKey(key, iss)) {
            // weight_func / xsec_weight / xsec_weight_mode / pair_weight
        } else if (key == "truth_ntuple") {
            // truth_ntuple: path/to/file.root
            iss >> input.truth_ntuple_file;
        } else if (key == "data_hist") {
            // data_hist: path/to/file.root  [hist_name]
            std::string fname, hname;
            iss >> fname;
            if (iss >> hname) input.data_hist_name = hname;
            input.data_hist_file = fname;
        } else if (key.rfind("mass_",0) == 0) {
            // Supports:
            //   mass_<pdg>: <number>
            //   mass_<pdg>: fixed <val>
            //   mass_<pdg>: gauss <val> <width>
            //   mass_<pdg>: uniform <val> <halfwidth>
            //   mass_<pdg>: breitwigner <val> <width>
            //
            // Accepts commas too: "breitwigner 2.5, 0.4"

            string pdg_str = key.substr(5);
            int pdg = stoi(pdg_str);

            // Read the next token; it can be a number or a word
            std::string tok;
            if (!(iss >> tok)) {
                cerr << "WARNING: mass_ spec missing for PDG " << pdg << "\n";
                continue;
            }

            // Strip commas from token (helps with "2.5," style)
            auto stripCommas = [](std::string s){
                s.erase(std::remove(s.begin(), s.end(), ','), s.end());
                return s;
            };
            tok = stripCommas(tok);

            // Try numeric first (backward compatible)
            {
                char* endp = nullptr;
                double val = std::strtod(tok.c_str(), &endp);
                if (endp && *endp == '\0') {
                    // tok was a pure number => fixed mass override
                    customMass[pdg] = val;
                    customMassSpec.erase(pdg); // if a spec existed, remove it
                    continue;
                }
            }

            // Otherwise interpret as function name
            std::string func = tok;

            // ps / phasespace: no value or width, drawn at each event's W
            if (isPhaseSpaceMass(func)) {
                customMassSpec[pdg] = MassSpec{"ps", 0.0, 0.0, true};
                customMass.erase(pdg);
                continue;
            }

            std::string s_val, s_wid;
            if (!(iss >> s_val)) {
                cerr << "WARNING: mass_ spec needs a value for PDG " << pdg << "\n";
                continue;
            }
            s_val = stripCommas(s_val);

            double val = std::stod(s_val);
            double wid = 0.0;

            // fixed may omit width; others require width
            if (func != "fixed") {
                if (!(iss >> s_wid)) {
                    cerr << "WARNING: mass_ spec needs a width for PDG " << pdg
                        << " (func=" << func << ")\n";
                    continue;
                }
                s_wid = stripCommas(s_wid);
                wid = std::stod(s_wid);
            }

            // Save sampling spec
            customMassSpec[pdg] = MassSpec{func, val, wid, true};
            customMass.erase(pdg); // ensure fixed override doesn't take precedence
        } else {
            cerr << "WARNING: unrecognized key '" << key << "' in " << filename << endl;
        }
    }

    fin.close();
    return input;
}

// ---------------------------------------------------------
// Reaction parsing
// ---------------------------------------------------------
std::map<int, std::vector<int>> parseDecayMap(const std::string& reaction) {
    std::map<int, std::vector<int>> decay_map;
    std::istringstream ss(reaction);
    std::string first_decay, rest;

    std::getline(ss, first_decay, ':'); // skip first block (W daughters)

    while (std::getline(ss, rest, ':')) {
        std::istringstream subtok(rest);
        std::vector<int> pdgs;
        int pdg;
        while (subtok >> pdg) {
            pdgs.push_back(pdg);
            if (subtok.peek() == ',') subtok.ignore();
        }
        if (pdgs.size() > 1) {
            int parent = pdgs[0];
            std::vector<int> daughters(pdgs.begin() + 1, pdgs.end());
            decay_map[parent] = daughters;
        }
    }
    return decay_map;
}

std::vector<int> getFirstDecayDaughters(const std::string& reaction) {
    std::istringstream ss(reaction);
    std::string first_decay;
    std::getline(ss, first_decay, ':');
    std::istringstream subtok(first_decay);
    std::vector<int> pdgs;
    int pdg;
    while (subtok >> pdg) {
        pdgs.push_back(pdg);
        if (subtok.peek() == ',') subtok.ignore();
    }
    return pdgs;
}

// Recursively expand a particle into stable final-state leaves
static void expandToFinalState(int pdg,
                               const std::map<int, std::vector<int>>& decay_map,
                               std::vector<int>& out)
{
    auto it = decay_map.find(pdg);
    if (it == decay_map.end()) {
        out.push_back(pdg); // stable leaf
        return;
    }
    for (int d : it->second) {
        expandToFinalState(d, decay_map, out);
    }
}

// Public: return the full final state implied by the reaction string
std::vector<int> getFinalStateFromReaction(const std::string& reaction)
{
    auto decay_map = parseDecayMap(reaction);
    auto first = getFirstDecayDaughters(reaction);

    std::vector<int> final_pdgs;
    final_pdgs.reserve(16);

    for (int p : first) {
        expandToFinalState(p, decay_map, final_pdgs);
    }
    return final_pdgs;
}

// Threshold computed from the final state (sum of masses)
double getFinalStateThreshold(const std::string& reaction)
{
    auto fs = getFinalStateFromReaction(reaction);
    double thr = 0.0;
    for (int pdg : fs) thr += getMass(pdg);
    return thr;
}

// ---------------------------------------------------------
// EventGenerator class
// ---------------------------------------------------------
class eventGenerator {
public:
    struct ElectroProduction {
        TLorentzVector p_beam;
        TLorentzVector p_target;
        vector<TLorentzVector> v_scattered;
        vector<TLorentzVector> v_virtual;
        vector<TLorentzVector> v_W;
    };

    int num_events;
    double beam_energy;
    double target_mass;
    TRandom3 rnd;

    eventGenerator(int n, double Ebeam, double Mtarget)
        : num_events(n), beam_energy(Ebeam), target_mass(Mtarget), rnd(0) {}

    ElectroProduction generateScatteredElectron(const Range &Q2_range,
                                                const Range &E_range,
                                                const Range &theta_range,
                                                double W_min,
                                                TH3D *data_hist = nullptr,
                                                EventWeighter *weighter = nullptr) {
        ElectroProduction event;
        event.p_beam   = TLorentzVector(0,0,beam_energy, beam_energy);
        event.p_target = TLorentzVector(0,0,0,target_mass);

        while (event.v_scattered.size() < (size_t)num_events) {
            double Q2, E_scattered, theta;

            if (data_hist) {
                // Data-driven sampling: TH3D axes = (Q2, E', theta_e[deg])
                double Q2_s, E_s, theta_deg;
                data_hist->GetRandom3(Q2_s, E_s, theta_deg);
                Q2          = Q2_s;
                E_scattered = E_s;
                theta       = theta_deg * TMath::DegToRad();

                // consistency check: kinematically allowed?
                double arg = 1.0 - Q2/(2.0*beam_energy*E_scattered);
                if (!isfinite(arg) || arg < -1.0 || arg > 1.0) continue;
            } else {
                Q2 = Q2_range.sample(rnd);
                E_scattered = E_range.sample(rnd);

                double arg = 1.0 - Q2/(2.0*beam_energy*E_scattered);
                if (!isfinite(arg) || arg < -1.0 || arg > 1.0) continue;

                theta = acos(arg);

                if (theta < theta_range.min || theta > theta_range.max)
                    continue;

                // Optional w(Q2, E') accept-reject on the uniform proposal.
                if (weighter && !weighter->acceptElectron(Q2, E_scattered, rnd))
                    continue;
            }

            double phi = rnd.Uniform(-TMath::Pi(), TMath::Pi());

            TLorentzVector p_scattered(E_scattered*sin(theta)*cos(phi),
                                       E_scattered*sin(theta)*sin(phi),
                                       E_scattered*cos(theta),
                                       E_scattered);

            TLorentzVector p_virtual = event.p_beam - p_scattered;
            TLorentzVector p_W       = event.p_beam + event.p_target - p_scattered;

            // Pair weights' electron-stage factor A(Q2, W), on the event's own
            // Q2 and W -- the values the pair stage divides back out.
            if (weighter && p_W.M() >= W_min &&
                !weighter->acceptPairStage1(-p_virtual.M2(), p_W.M(), rnd))
                continue;

            if (p_W.M() >= W_min) {
                event.v_scattered.push_back(p_scattered);
                event.v_virtual.push_back(p_virtual);
                event.v_W.push_back(p_W);
            }
        }

        return event;
    }

    // Generate a single scattered electron event (for on-demand generation).
    // Returns true if a valid event was produced, false otherwise.
    bool generateOneElectron(const Range &Q2_range,
                             const Range &E_range,
                             const Range &theta_range,
                             double W_min,
                             TH3D *data_hist,
                             EventWeighter *weighter,
                             TLorentzVector &p_scattered_out,
                             TLorentzVector &p_virtual_out,
                             TLorentzVector &p_W_out) {
        TLorentzVector p_beam_loc(0,0,beam_energy, beam_energy);
        TLorentzVector p_target_loc(0,0,0,target_mass);

        // Try up to 100000 samplings to find one good electron
        for (int attempt = 0; attempt < 100000; ++attempt) {
            double Q2, E_scattered, theta;

            if (data_hist) {
                double Q2_s, E_s, theta_deg;
                data_hist->GetRandom3(Q2_s, E_s, theta_deg);
                Q2          = Q2_s;
                E_scattered = E_s;
                theta       = theta_deg * TMath::DegToRad();

                double arg = 1.0 - Q2/(2.0*beam_energy*E_scattered);
                if (!isfinite(arg) || arg < -1.0 || arg > 1.0) continue;
            } else {
                Q2 = Q2_range.sample(rnd);
                E_scattered = E_range.sample(rnd);

                double arg = 1.0 - Q2/(2.0*beam_energy*E_scattered);
                if (!isfinite(arg) || arg < -1.0 || arg > 1.0) continue;

                theta = acos(arg);

                if (theta < theta_range.min || theta > theta_range.max)
                    continue;

                // Optional w(Q2, E') accept-reject on the uniform proposal.
                if (weighter && !weighter->acceptElectron(Q2, E_scattered, rnd))
                    continue;
            }

            double phi = rnd.Uniform(-TMath::Pi(), TMath::Pi());

            TLorentzVector p_scattered(E_scattered*sin(theta)*cos(phi),
                                       E_scattered*sin(theta)*sin(phi),
                                       E_scattered*cos(theta),
                                       E_scattered);

            TLorentzVector p_virtual = p_beam_loc - p_scattered;
            TLorentzVector p_W       = p_beam_loc + p_target_loc - p_scattered;

            // Pair weights' electron-stage factor A(Q2, W), on the event's own
            // Q2 and W -- the values acceptPairs divides back out.
            if (weighter && p_W.M() >= W_min &&
                !weighter->acceptPairStage1(-p_virtual.M2(), p_W.M(), rnd))
                continue;

            if (p_W.M() >= W_min) {
                p_scattered_out = p_scattered;
                p_virtual_out   = p_virtual;
                p_W_out         = p_W;
                return true;
            }
        }
        return false; // could not generate after max attempts
    }

    
    // backward = true puts the slope on u' instead of t': d1 then peaks
    // backward (cosT -> -1) and d2 forward. At fixed W and masses t and u
    // are both linear in cosT over the same range dt (s + t + u is fixed),
    // so exp(-B u') is exactly the mirror image cosT -> -cosT of exp(-B t').
    DecayResult twoBodyDecayWeighted(const TLorentzVector &parent_lab,
                                 double m1, double m2,
                                 double B,
                                 const TLorentzVector &p_virtual_lab,
                                 bool backward = false,
                                 int nCandidates = 10000) {
        double M = parent_lab.M();
        TLorentzVector nanv(0,0,0,0);
        if (M <= m1+m2) return {nanv,nanv,NAN,NAN};

        double p_mag = twoBodyMomentum(M, m1, m2);
        if (!isfinite(p_mag)) return {nanv,nanv,NAN,NAN};

        TVector3 boostToLab = parent_lab.BoostVector();

        // Get q direction in the W rest frame
        TLorentzVector q_Wrest = p_virtual_lab;
        q_Wrest.Boost(-boostToLab);
        TVector3 q_dir = q_Wrest.Vect().Unit();
        if (q_dir.Mag() < 1e-10) return {nanv,nanv,NAN,NAN};

        // t at cosTheta = ±1 relative to q_dir
        TLorentzVector d1_fwd_rest, d1_bwd_rest;
        d1_fwd_rest.SetVectM( p_mag * q_dir, m1);
        d1_bwd_rest.SetVectM(-p_mag * q_dir, m1);

        TLorentzVector d1_fwd_lab = d1_fwd_rest;
        TLorentzVector d1_bwd_lab = d1_bwd_rest;
        d1_fwd_lab.Boost(boostToLab);
        d1_bwd_lab.Boost(boostToLab);

        double t_fwd = invariantSquare(p_virtual_lab, d1_fwd_lab, false); // t_0, forward
        double t_bwd = invariantSquare(p_virtual_lab, d1_bwd_lab, false); // t_1, backward
        double t_min = t_bwd;
        double t_max = t_fwd;

        if (!isfinite(t_min) || !isfinite(t_max) || t_max <= t_min)
            return {nanv,nanv,NAN,NAN};

        double cosT;
        if (B > 0) {
            // Sample t' = t_max - t from a truncated exponential on [0, dt]
            // with pdf ~ exp(-B t'), EXACTLY, via inverse-CDF. This replaces
            // the old 10k-candidate brute-force draw (same distribution, but
            // O(1) instead of O(nCandidates) and continuous instead of
            // discretized). CDF(u)=(1-e^{-Bu})/(1-e^{-B dt}); invert for u.
            const double dt = t_max - t_min;
            const double r  = rnd.Uniform();
            const double a  = B * dt;
            double u;                                   // = t_max - t_sampled
            if (a < 1e-9) {
                u = r * dt;                             // B*dt -> 0: uniform limit
            } else {
                u = -std::log1p(-r * (1.0 - std::exp(-a))) / B;
            }
            const double t_sampled = t_max - u;

            // t_max -> cosT=+1 (forward), t_min -> cosT=-1 (backward)
            const double frac = (t_sampled - t_min) / dt;
            cosT = std::clamp(2.0 * frac - 1.0, -1.0, 1.0);
            if (backward) cosT = -cosT;                 // the same draw in u'
        } else {
            cosT = rnd.Uniform(-1.0, 1.0);
        }

        double phi  = rnd.Uniform(-TMath::Pi(), TMath::Pi());
        double sinT = sqrt(std::max(0.0, 1.0 - cosT*cosT));

        // Build orthonormal basis around q_dir
        TVector3 perp1 = q_dir.Orthogonal().Unit();
        TVector3 perp2 = q_dir.Cross(perp1).Unit();
        TVector3 d1_vect = p_mag * (cosT * q_dir + sinT * (cos(phi)*perp1 + sin(phi)*perp2));

        TLorentzVector d1_rest, d2_rest;
        d1_rest.SetVectM( d1_vect, m1);
        d2_rest.SetVectM(-d1_vect, m2);
        d1_rest.Boost(boostToLab);
        d2_rest.Boost(boostToLab);

        return {d1_rest, d2_rest, t_min, t_max};
    }

    // 3-body phase space decay using TGenPhaseSpace
    std::vector<TLorentzVector> threeBodyDecay(const TLorentzVector &parent_lab,
                                               double m1, double m2, double m3) {
        std::vector<TLorentzVector> daughters(3);
        double masses[3] = {m1, m2, m3};

        TGenPhaseSpace gen;
        TLorentzVector parent_copy = parent_lab;
        if (!gen.SetDecay(parent_copy, 3, masses)) {
            return {}; // empty, kinematically impossible
        }

        gen.Generate(); // uniform in phase space
        for (int i=0; i<3; ++i) {
            daughters[i] = *gen.GetDecay(i);
        }
        return daughters;
    }
};

// ---------------------------------------------------------
// Recursive decay (CHANGED: returns bool and validates)
// ---------------------------------------------------------
bool performDecay(const TLorentzVector& parent_lab, int parent_pdg,
                  const std::map<int, std::vector<int>>& decay_map,
                  eventGenerator& gen,
                  std::vector<std::pair<int, TLorentzVector>>& final_particles,
                  const TLorentzVector& p_virtual_lab,
                  double t_slope_for_this_vertex)
{
    // Reject invalid/placeholder parents (prevents (0,0,0,0) from being saved)
    if (!finite4(parent_lab)) return false;
    if (parent_lab.E() <= 0.0) return false;
    if (parent_lab.M2() < -1e-6) return false;

    auto it = decay_map.find(parent_pdg);
    if (it == decay_map.end()) {
        // Stable particle: require nonzero momentum (except photons)
        if (parent_pdg != 22 && !nonzeroP(parent_lab)) return false;
        final_particles.emplace_back(parent_pdg, parent_lab);
        return true;
    }

    const std::vector<int>& daughters = it->second;

    if (daughters.size() == 2) {
        double m1 = getMass(daughters[0]);
        double m2 = getMass(daughters[1]);
        if (m1 <= 0.0 || m2 <= 0.0) return false;

        auto decay = gen.twoBodyDecayWeighted(parent_lab, m1, m2,
                                              t_slope_for_this_vertex,
                                              p_virtual_lab);

        // twoBodyDecayWeighted signals failure via NaNs / zero vector
        if (!finite4(decay.d1_lab) || !finite4(decay.d2_lab)) return false;
        if (decay.d1_lab.E() <= 0.0 || decay.d2_lab.E() <= 0.0) return false;

        if (!performDecay(decay.d1_lab, daughters[0], decay_map, gen,
                          final_particles, p_virtual_lab, 0.0)) return false;

        if (!performDecay(decay.d2_lab, daughters[1], decay_map, gen,
                          final_particles, p_virtual_lab, 0.0)) return false;

        return true;

    } else if (daughters.size() == 3) {
        double m1 = getMass(daughters[0]);
        double m2 = getMass(daughters[1]);
        double m3 = getMass(daughters[2]);
        if (m1 <= 0.0 || m2 <= 0.0 || m3 <= 0.0) return false;

        auto outs = gen.threeBodyDecay(parent_lab, m1, m2, m3);
        if (outs.size() != 3) return false; // kinematically invalid => fail event

        for (int i=0; i<3; ++i) {
            if (!finite4(outs[i]) || outs[i].E() <= 0.0) return false;
        }

        for (int i=0; i<3; ++i) {
            if (!performDecay(outs[i], daughters[i], decay_map, gen,
                              final_particles, p_virtual_lab, 0.0)) return false;
        }
        return true;

    } else {
        cerr << "WARNING: N-body decays with N=" << daughters.size()
             << " not implemented (parent=" << parent_pdg << ")\n";
        // Treat as failure rather than writing garbage
        return false;
    }
}

// ---------------------------------------------------------
// Double-Regge 'decay' of the (top + middle) pair: the daughter top_pid is
// drawn forward along q in the pair rest frame with slope `slope` on
// t1' = |(q - p_top)^2 - t1_max|, i.e. it is emitted at the photon vertex
// rather than by an isotropically decaying X. Daughters are added in the
// reaction's order, as performDecay does. t1p_out receives t1'.
// ---------------------------------------------------------
bool doubleReggeDecay(const TLorentzVector& pair_lab, int pair_pdg, int top_pid,
                      double slope,
                      const std::map<int, std::vector<int>>& decay_map,
                      eventGenerator& gen,
                      std::vector<std::pair<int, TLorentzVector>>& final_particles,
                      const TLorentzVector& p_virtual_lab,
                      double* t1p_out = nullptr)
{
    if (!finite4(pair_lab) || pair_lab.E() <= 0.0) return false;
    auto it = decay_map.find(pair_pdg);
    if (it == decay_map.end() || it->second.size() != 2) return false;
    const std::vector<int>& d = it->second;
    const bool top_first = (d[0] == top_pid);
    if (!top_first && d[1] != top_pid) return false;
    const int other_pid = top_first ? d[1] : d[0];

    auto dec = gen.twoBodyDecayWeighted(pair_lab, getMass(top_pid), getMass(other_pid),
                                        slope, p_virtual_lab);
    if (!finite4(dec.d1_lab) || !finite4(dec.d2_lab)) return false;
    if (dec.d1_lab.E() <= 0.0 || dec.d2_lab.E() <= 0.0) return false;
    if (t1p_out) *t1p_out = std::abs(invariantSquare(p_virtual_lab, dec.d1_lab, false) - dec.t_max);

    // d1 = top particle, d2 = the middle one
    const TLorentzVector& first  = top_first ? dec.d1_lab : dec.d2_lab;
    const TLorentzVector& second = top_first ? dec.d2_lab : dec.d1_lab;
    return performDecay(first,  d[0], decay_map, gen, final_particles, p_virtual_lab, 0.0)
        && performDecay(second, d[1], decay_map, gen, final_particles, p_virtual_lab, 0.0);
}

// ---------------------------------------------------------
// Main event-generation driver
// ---------------------------------------------------------
void runEventGenerator(const std::string& lund_filename = "events.lund",
                       const std::string& input_filename = "input.txt") {
    auto input = readInputFile(input_filename);

    if (input.num_events <= 0) {
        cerr << "ERROR: num_events <= 0 in input file.\n";
        return;
    }
    if (input.reaction.empty()) {
        cerr << "ERROR: reaction not specified in input file.\n";
        return;
    }

    double target_mass = getMass(input.target_pid);
    cout << "Initializing event generator with Ebeam=" << input.beam_energy
         << " GeV, target PID=" << input.target_pid
         << " (mass=" << target_mass << " GeV)\n";

    eventGenerator gen(input.num_events, input.beam_energy, target_mass);

    // Histos (optional)
    TH1D *h_e_theta = new TH1D("h_e_theta",
                               "Scattered electron #theta; #theta [deg]; Counts",
                               100, 0.0, 180.0);
    TH1D *h_W       = new TH1D("h_W",
                               "Invariant Mass W; W [GeV]; Counts",
                               100, 0.0, 0.0);

    TH1D *h_X = new TH1D("h_X",
                     "M(X); M_{X} [GeV]; Counts",
                     100, 0, 0);

    TH1D *h_theta_X = new TH1D("h_theta_X",
                     "cos#theta^{*}_{X}; cos#theta; Counts",
                     100, -1, 1);

    // Weighted-variable histograms. h_t holds the t-channel events, h_u the
    // u-channel ones (u_fraction > 0), each in its own slope variable.
    TH1D *h_t   = new TH1D("h_t",
                     "|t - t_{0}| (t-channel events); |t - t_{0}| [GeV^{2}]; Counts",
                     200, 0.0, 0.0);
    TH1D *h_u   = new TH1D("h_u",
                     "|u - u_{0}| (u-channel events); |u - u_{0}| [GeV^{2}]; Counts",
                     200, 0.0, 0.0);
    // Double-Regge events: t1' of the particle emitted at the photon vertex
    TH1D *h_t1  = new TH1D("h_t1",
                     "|t_{1} - t_{1,0}| (double-Regge events, photon vertex); |t_{1} - t_{1,0}| [GeV^{2}]; Counts",
                     200, 0.0, 0.0);
    TH1D *h_Q2  = new TH1D("h_Q2",
                     "Q^{2} distribution; Q^{2} [GeV^{2}]; Counts",
                     200, 0.0, 0.0);
    TH1D *h_Ep  = new TH1D("h_Ep",
                     "Scattered electron energy; E' [GeV]; Counts",
                     200, 0.0, 0.0);

    // Leading / sub-leading final-state proton (2212) momentum magnitude.
    // Ranked per event (p_lead >= p_sub), as the analysis notebook ranks
    // them -- filled AFTER acceptance so they show the weighted output.
    // Auto-binned (0,0 limits) so the range adapts to the generated momenta.
    TH1D *h_p_lead = new TH1D("h_p_lead",
                     "Leading proton |p|; p_{lead} [GeV]; Counts",
                     200, 0.0, 7.0);
    TH1D *h_p_sub  = new TH1D("h_p_sub",
                     "Sub-leading proton |p|; p_{sub} [GeV]; Counts",
                     200, 0.0, 7.0);

    TH1D *h_int = new TH1D("h_int",
                     "M(p pbar); Mass [GeV]; Counts",
                     100, 0, 0);
    TH1D *h_int_theta = new TH1D("h_int_theta",
                     "cos#theta^{*}_{X}, pooled p pbar - like-sign p p; cos#theta; Counts",
                     100, -1, 1);
    h_int_theta->Sumw2();               // filled with -1 for the like-sign pairs
    TH1D *h_theta_p1_CM = new TH1D("h_theta_p1_CM",
                     "cos#theta^{*}_{p1} (faster proton, lab |p|); cos#theta; Counts",
                     100, -1, 1);

    TH1D *h_theta_p2_CM = new TH1D("h_theta_p2_CM",
                     "cos#theta^{*}_{p2} (slower proton, lab |p|); cos#theta; Counts",
                     100, -1, 1);

    TH1D *h_phi_pbar_CM = new TH1D("h_phi_pbar_CM",
                     "cos#theta^{*}_{pbar}; cos#theta; Counts",
                     100, -1, 1);

    // Pair angles with the protons ranked by lab |p| (p1 = faster), the way
    // the data pairs them: (p1 pbar), (p2 pbar) and the like-sign (p1 p2).
    // A pair's cos(theta*) is minus that of the third particle.
    TH1D *h_theta_p1pbar_CM = new TH1D("h_theta_p1pbar_CM",
                     "cos#theta^{*}_{p_{1}#bar{p}} (faster proton + #bar{p}); cos#theta; Counts",
                     100, -1, 1);
    TH1D *h_theta_p2pbar_CM = new TH1D("h_theta_p2pbar_CM",
                     "cos#theta^{*}_{p_{2}#bar{p}} (slower proton + #bar{p}); cos#theta; Counts",
                     100, -1, 1);
    TH1D *h_theta_p1p2_CM = new TH1D("h_theta_p1p2_CM",
                     "cos#theta^{*}_{p_{1}p_{2}} (like-sign pair); cos#theta; Counts",
                     100, -1, 1);

    TLorentzVector p_target(0,0,0,target_mass);
    TLorentzVector p_beam(0,0,input.beam_energy,input.beam_energy);

    // Optional data-driven sampling histogram
    TH3D *data_hist = nullptr;
    TFile *data_hist_tf = nullptr;
    if (!input.data_hist_file.empty()) {
        data_hist_tf = TFile::Open(input.data_hist_file.c_str(), "READ");
        if (!data_hist_tf || data_hist_tf->IsZombie()) {
            cerr << "ERROR: cannot open data_hist file "
                 << input.data_hist_file << endl;
        } else {
            data_hist = dynamic_cast<TH3D*>(
                data_hist_tf->Get(input.data_hist_name.c_str()));
            if (!data_hist) {
                cerr << "ERROR: TH3D '" << input.data_hist_name
                     << "' not found in " << input.data_hist_file << endl;
            } else {
                cout << "Data-driven sampling enabled: "
                     << input.data_hist_file << ":" << input.data_hist_name
                     << "  (axes: Q2, E', theta_e[deg])" << endl;
            }
        }
    }

    // Accept-reject weight surfaces (weight_func, xsec_weight, pair_weight).
    // All the loading and evaluation lives in EventWeighter.h.
    EventWeighter weighter(input.weights);
    weighter.load();

    // Parse reaction
    auto parents   = getFirstDecayDaughters(input.reaction);
    auto decay_map = parseDecayMap(input.reaction);

    cout << "First W decay: W -> ";
    for (size_t i=0; i<parents.size(); ++i) {
        cout << parents[i];
        if (i+1 < parents.size()) cout << " + ";
    }
    cout << endl;

    for (const auto& entry : decay_map) {
        cout << "Decay: " << entry.first << " -> ";
        for (size_t i=0; i<entry.second.size(); ++i) {
            cout << entry.second[i];
            if (i+1 < entry.second.size()) cout << " + ";
        }
        cout << endl;
    }

    if (parents.size() != 2) {
        cerr << "ERROR: Only two-body first decays W->d1+d2 are currently supported.\n";
        return;
    }
    if (input.dr_fraction > 0.0) {
        auto itX = decay_map.find(parents[1]);
        if (itX == decay_map.end() || itX->second.size() != 2 ||
            (itX->second[0] != input.dr_top_pid && itX->second[1] != input.dr_top_pid)) {
            cerr << "ERROR: dr_fraction > 0 needs X (" << parents[1] << ") to decay into two "
                 << "particles, one of them dr_top_pid = " << input.dr_top_pid << ".\n";
            return;
        }
        cout << "Double-Regge share " << input.dr_fraction << ": " << input.dr_top_pid
             << " at the photon vertex (dr_slope " << input.dr_slope << "), pair mass "
             << (!input.dr_mass.enabled ? std::string("as X")
                 : isPhaseSpaceMass(input.dr_mass.func) ? std::string("ps (phase space at each W)")
                 : input.dr_mass.func + " " + std::to_string(input.dr_mass.val)
                   + " " + std::to_string(input.dr_mass.width)) << endl;
    }

    double threshold = getFinalStateThreshold(input.reaction);
    cout << "Final-state threshold: " << threshold << " GeV\n";
    if (input.W_min < threshold) {
        cout << "WARNING: W_min < final-state threshold. No events will be generated.\n";
        return;
    }

    std::vector<std::vector<std::pair<int, TLorentzVector>>> all_final_particles;
    // Also store the scattered electron and W for each accepted event (for plots/debug)
    std::vector<TLorentzVector> accepted_scattered;
    std::vector<TLorentzVector> accepted_W;

    // Optional truth ntuple. Opened AFTER every histogram above has been
    // constructed, so none of them end up owned by this file and deleted
    // when it closes.
    TFile *truth_tf = nullptr;
    TTree *truth_tree = nullptr;
    double nt_Q2 = 0, nt_W = 0, nt_M = 0, nt_Ep = 0, nt_theta = 0;
    int    nt_u_channel = 0;   // 1 = the event was drawn u-channel (X backward)
    int    nt_dr = 0;          // 1 = double-Regge event (no X decay)
    // Final-state block, fixed-capacity so it reads back as plain 2-D numpy
    // arrays (uproot needs no awkward for `fs_px[8]/D`). Holds every
    // final-state particle including the scattered electron; consumers
    // select by fs_pid.
    const int kMaxFS = 8;
    int    nt_nfs = 0;
    int    nt_fs_pid[kMaxFS];
    double nt_fs_px[kMaxFS], nt_fs_py[kMaxFS], nt_fs_pz[kMaxFS], nt_fs_E[kMaxFS];
    bool   warned_fs_overflow = false;
    if (!input.truth_ntuple_file.empty()) {
        truth_tf = TFile::Open(input.truth_ntuple_file.c_str(), "RECREATE");
        if (!truth_tf || truth_tf->IsZombie()) {
            cerr << "ERROR: cannot open truth_ntuple file "
                 << input.truth_ntuple_file << " for writing." << endl;
            truth_tf = nullptr;
        } else {
            truth_tf->cd();
            truth_tree = new TTree("truth", "generator truth per accepted event");
            truth_tree->Branch("Q2",      &nt_Q2,    "Q2/D");
            truth_tree->Branch("W",       &nt_W,     "W/D");
            truth_tree->Branch("M",       &nt_M,     "M/D");
            truth_tree->Branch("Ep",      &nt_Ep,    "Ep/D");
            truth_tree->Branch("theta_e", &nt_theta, "theta_e/D");
            truth_tree->Branch("u_channel", &nt_u_channel, "u_channel/I");
            truth_tree->Branch("dr",      &nt_dr,    "dr/I");
            truth_tree->Branch("nfs",     &nt_nfs,   "nfs/I");
            truth_tree->Branch("fs_pid",  nt_fs_pid, "fs_pid[8]/I");
            truth_tree->Branch("fs_px",   nt_fs_px,  "fs_px[8]/D");
            truth_tree->Branch("fs_py",   nt_fs_py,  "fs_py[8]/D");
            truth_tree->Branch("fs_pz",   nt_fs_pz,  "fs_pz[8]/D");
            truth_tree->Branch("fs_E",    nt_fs_E,   "fs_E[8]/D");
            cout << "Truth ntuple enabled: " << input.truth_ntuple_file
                 << ":truth  (Q2, W, M, Ep, theta_e, u_channel + final-state "
                 << "nfs, fs_pid[8], fs_px/py/pz/E[8])" << endl;
        }
    }

    // Rejection counters for diagnostics
    long long n_attempts           = 0;
    long long n_reject_electron    = 0;
    long long n_reject_mass        = 0;
    long long n_reject_decay       = 0;
    long long n_reject_finalcheck  = 0;

    const int target_events = input.num_events;
    const int progress_step = input.progress_every > 0 ? input.progress_every
                                                       : std::max(1, target_events / 10);

    // X mass from three-body phase space at each event's W (mass_<pdg>: ps)
    const bool x_mass_ps = [&] {
        auto it = customMassSpec.find(parents[1]);
        return it != customMassSpec.end() && it->second.enabled && isPhaseSpaceMass(it->second.func);
    }();
    const bool dr_mass_ps = input.dr_mass.enabled && isPhaseSpaceMass(input.dr_mass.func);
    if (x_mass_ps)
        cout << "X (PDG " << parents[1] << ") mass: three-body phase space at each event's W"
             << " (with t_slope 0 the events are Dalitz-flat)" << endl;
    if (dr_mass_ps)
        cout << "double-Regge pair mass: three-body phase space at each event's W" << endl;

    cout << "Generating " << target_events << " events (with retry on rejection)..." << endl;

    // ---- Main generation loop: keep going until we have num_events good events ----
    while ((int)all_final_particles.size() < target_events) {
        ++n_attempts;

        // Generate a single scattered electron
        TLorentzVector v_scattered, v_virtual, v_W;
        if (!gen.generateOneElectron(input.Q2_range, input.E_range,
                                     input.theta_range, input.W_min,
                                     data_hist, &weighter,
                                     v_scattered, v_virtual, v_W)) {
            ++n_reject_electron;
            continue;
        }

        std::vector<std::pair<int, TLorentzVector>> final_particles;

        int pdg1 = parents[0];
        int pdg2 = parents[1];

        // Double-Regge event? Drawn only when dr_fraction > 0, so runs
        // without it keep their random sequence.
        const bool dr = input.dr_fraction > 0.0 && gen.rnd.Uniform() < input.dr_fraction;

        double m1 = getMass(pdg1);
        double m2 = 0.0;
        if ((dr && dr_mass_ps) || (!(dr && input.dr_mass.enabled) && x_mass_ps)) {
            if (!samplePhaseSpaceMass(v_W.M(), m1, pdg2, decay_map, gen.rnd, m2)) {
                ++n_reject_mass;
                continue;
            }
        } else if (dr && input.dr_mass.enabled) {
            const double thr = parentDecayThreshold(pdg2, decay_map);
            bool got = false;
            for (int i = 0; i < 5000 && !got; ++i) {
                double m = sampleMassInput(input.dr_mass.func, (float)input.dr_mass.val,
                                           (float)input.dr_mass.width, gen.rnd);
                if (std::isfinite(m) && m > 0.0 && m >= thr) { m2 = m; got = true; }
            }
            if (!got) { ++n_reject_mass; continue; }
        } else if (!sampleIntermediateAboveThreshold(pdg2, gen.rnd, decay_map, m2)) {
            ++n_reject_mass;
            continue;
        }

        // W -> pdg1 + pdg2
        // We want t-slope weighting on the gamma* - "meson" leg.
        // Here we assume pdg2 is the "X" or meson-like object.
        // With probability u_fraction the event is u-channel instead: the
        // slope goes on u' and X comes out backward. The random number is
        // only drawn when u_fraction > 0, so t-only runs keep their sequence.
        // Double-Regge events stay t-channel at the target vertex.
        const bool u_channel = !dr && input.u_fraction > 0.0 && gen.rnd.Uniform() < input.u_fraction;
        auto decay1 = gen.twoBodyDecayWeighted(v_W, m2, m1,
                                               u_channel ? input.u_slope : input.t_slope,
                                               v_virtual, u_channel);

        TLorentzVector p1_lab = decay1.d2_lab; // corresponds to m1
        TLorentzVector p2_lab = decay1.d1_lab; // corresponds to m2

        // Recursively decay both daughters (no further t-slope)
        bool ok = true;
        ok &= performDecay(p1_lab, pdg1, decay_map, gen, final_particles,
                           v_virtual, 0.0);
        double t1_prime = NAN;
        if (dr)
            ok &= doubleReggeDecay(p2_lab, pdg2, input.dr_top_pid, input.dr_slope, decay_map,
                                   gen, final_particles, v_virtual, &t1_prime);
        else
            ok &= performDecay(p2_lab, pdg2, decay_map, gen, final_particles,
                               v_virtual, 0.0);

        if (!ok) { ++n_reject_decay; continue; }

        // Add scattered electron as final state (sanity-check it)
        if (!finite4(v_scattered) || v_scattered.E() <= 0.0 || !nonzeroP(v_scattered)) {
            ++n_reject_finalcheck;
            continue;
        }
        final_particles.emplace_back(11, v_scattered);

        // Final pass: no zero-momentum tracks (except photons if any)
        for (const auto& pr : final_particles) {
            const int pid = pr.first;
            const auto& v = pr.second;
            if (!finite4(v) || v.E() <= 0.0) { ok = false; break; }
            if (pid != 22 && !nonzeroP(v))   { ok = false; break; }
        }
        if (!ok) { ++n_reject_finalcheck; continue; }

        // -------------------------------------------------------------
        // Post-decay accept-reject (xsec_weight, pair_weight). These need
        // the full event: the pair masses and M_X only exist once the
        // decay chain is built. M_X is taken from the TRUTH 4-vector
        // p2_lab rather than rebuilt from the final state -- the event
        // holds two protons and picking the one that came from X is
        // ambiguous downstream, while here it is exact by construction.
        // -------------------------------------------------------------
        EventKinematics kin;
        kin.Q2  = -v_virtual.M2();
        kin.Ep  = v_scattered.E();
        kin.W   = v_W.M();
        kin.M_X = p2_lab.M();
        kin.M_target = target_mass;
        kin.final_particles = &final_particles;
        if (!weighter.acceptEvent(kin, gen.rnd)) continue;

        // Truth row for the ACCEPTED event: the generator's own density in
        // the weighting variables, after every accept-reject stage.
        if (truth_tree) {
            nt_Q2    = kin.Q2;
            nt_W     = kin.W;
            nt_M     = kin.M_X;
            nt_Ep    = kin.Ep;
            nt_theta = v_scattered.Theta() * TMath::RadToDeg();
            nt_u_channel = u_channel ? 1 : 0;
            nt_dr = dr ? 1 : 0;
            nt_nfs = 0;
            for (int k = 0; k < kMaxFS; ++k) {
                nt_fs_pid[k] = 0;
                nt_fs_px[k] = nt_fs_py[k] = nt_fs_pz[k] = nt_fs_E[k] = 0.0;
            }
            for (const auto &pr : final_particles) {
                if (nt_nfs >= kMaxFS) {
                    if (!warned_fs_overflow) {
                        cerr << "WARNING: truth ntuple keeps only the first "
                             << kMaxFS << " final-state particles; this "
                             << "reaction has " << final_particles.size()
                             << "." << endl;
                        warned_fs_overflow = true;
                    }
                    break;
                }
                nt_fs_pid[nt_nfs] = pr.first;
                nt_fs_px[nt_nfs]  = pr.second.Px();
                nt_fs_py[nt_nfs]  = pr.second.Py();
                nt_fs_pz[nt_nfs]  = pr.second.Pz();
                nt_fs_E[nt_nfs]   = pr.second.E();
                ++nt_nfs;
            }
            truth_tree->Fill();
        }

        all_final_particles.push_back(final_particles);
        accepted_scattered.push_back(v_scattered);
        accepted_W.push_back(v_W);

        // Fill weighted-variable histograms: t, Q2, E'
        // t = (gamma* - meson)^2;  same convention as twoBodyDecayWeighted
        // The weighting was exp(-B * |t - t_min|), so we histogram (t - t_min)
        // which ranges from 0 (forward peak) to (t_max - t_min).
        double t_val = invariantSquare(v_virtual, p2_lab, false); // (q - p_X)^2
        double t_shifted = abs(t_val - decay1.t_max); // >= 0, same variable as in the weighting
        // u' = distance from the BACKWARD end, the variable the u-channel
        // events were drawn in (u is linear in t at fixed W and masses)
        double u_shifted = abs(t_val - decay1.t_min);
        if (!u_channel && std::isfinite(t_shifted)) h_t->Fill(t_shifted);
        if ( u_channel && std::isfinite(u_shifted)) h_u->Fill(u_shifted);
        if (dr && std::isfinite(t1_prime)) h_t1->Fill(t1_prime);
        double Q2_val = -v_virtual.M2();
        if (std::isfinite(Q2_val)) h_Q2->Fill(Q2_val);
        double Ep_val = v_scattered.E();
        if (std::isfinite(Ep_val)) h_Ep->Fill(Ep_val);

        // Truth X 4-vector from the first vertex (you already have it):
        TLorentzVector X_lab = p2_lab;                  // X from W -> p + X
        double mX_true = X_lab.M();
        h_X->Fill(mX_true);                             // use this, not m2

        // cos(theta*) in the gamma* p CM (the W rest frame), measured from the
        // virtual-photon direction -- the frame the analysis uses.
        const TVector3 bW = v_W.BoostVector();
        TLorentzVector q_cm = v_virtual;
        q_cm.Boost(-bW);
        const TVector3 q_hat = q_cm.Vect().Unit();
        auto cosCM = [&](TLorentzVector v) {
            v.Boost(-bW);
            return v.Vect().Unit().Dot(q_hat);
        };
        h_theta_X->Fill(cosCM(X_lab));
        // Protons ranked by lab |p|, p1 = faster -- how the two are told apart
        // in the data, and the ranking h_p_lead / h_p_sub use below.
        const TLorentzVector *p_fast = nullptr, *p_slow = nullptr, *p_bar = nullptr;
        for (const auto& pr : final_particles) {
            if (pr.first == -2212) {
                if (!p_bar) p_bar = &pr.second;
                const double c = cosCM(pr.second);
                if (std::isfinite(c)) h_phi_pbar_CM->Fill(c);
            } else if (pr.first == 2212) {
                if (!p_fast || pr.second.P() > p_fast->P()) { p_slow = p_fast; p_fast = &pr.second; }
                else if (!p_slow || pr.second.P() > p_slow->P()) { p_slow = &pr.second; }
            }
        }
        if (p_fast && p_slow) {
            const double c1 = cosCM(*p_fast), c2 = cosCM(*p_slow);
            if (std::isfinite(c1)) h_theta_p1_CM->Fill(c1);
            if (std::isfinite(c2)) h_theta_p2_CM->Fill(c2);
            const double c12 = cosCM(*p_fast + *p_slow);
            if (std::isfinite(c12)) h_theta_p1p2_CM->Fill(c12);
            if (p_bar) {
                const double c1b = cosCM(*p_fast + *p_bar), c2b = cosCM(*p_slow + *p_bar);
                if (std::isfinite(c1b)) h_theta_p1pbar_CM->Fill(c1b);
                if (std::isfinite(c2b)) h_theta_p2pbar_CM->Fill(c2b);
            }
        }

        // Collect final-state protons and antiprotons from THIS event
        std::vector<TLorentzVector> protons;
        std::vector<TLorentzVector> pbars;

        for (const auto& pr : final_particles) {
            if (pr.first ==  2212)  protons.push_back(pr.second);
            if (pr.first == -2212)  pbars.push_back(pr.second);
        }

        // Diagnostic: leading / sub-leading proton |p| of the accepted event.
        // Same ranking (p_lead >= p_sub) and 2212-only selection the analysis
        // notebook uses, so these histograms show the post-weighting spectra.
        if (protons.size() >= 2) {
            double p_lead = -1.0, p_sub = -1.0;
            for (const auto& pv : protons) {
                double p = pv.Vect().Mag();
                if (p > p_lead)      { p_sub = p_lead; p_lead = p; }
                else if (p > p_sub)  { p_sub = p; }
            }
            if (std::isfinite(p_lead)) h_p_lead->Fill(p_lead);
            if (std::isfinite(p_sub))  h_p_sub->Fill(p_sub);
        }

        // Reconstruct: choose (p + pbar) combo closest to truth mX
        if (!protons.empty() && !pbars.empty()) {
            double best_d = 1e99;
            double best_m = NAN;

            for (const auto& p : protons) {
                for (const auto& pb : pbars) {
                    double m = (p + pb).M();
                    double d = std::abs(m - mX_true);
                    if (d < best_d) { best_d = d; best_m = m; }
                }
            }

            if (std::isfinite(best_m)) {
                h_int->Fill(best_m); // reconstructed M(X) from daughters
            }
        }

        // X angle by the like-sign subtraction, the way the data get it: every
        // p pbar pairing in (+1), every p p pair out (-1). For p p pbar that is
        // one net entry per event, the scale of h_theta_X, with no choice of
        // which proton came from X. It equals X only while the X proton and
        // the pbar are interchangeable; the difference is the LS residual.
        for (size_t i = 0; i < protons.size(); ++i) {
            for (const auto& pb : pbars) {
                const double c = cosCM(protons[i] + pb);
                if (std::isfinite(c)) h_int_theta->Fill(c);
            }
            for (size_t j = i + 1; j < protons.size(); ++j) {
                const double c = cosCM(protons[i] + protons[j]);
                if (std::isfinite(c)) h_int_theta->Fill(c, -1.0);
            }
        }

        int n_accepted = (int)all_final_particles.size();
        if (input.gen_plots) {
            h_e_theta->Fill(v_scattered.Theta() * TMath::RadToDeg());
            h_W->Fill(v_W.M());
        }

        if (input.print_debug) {
            cout << "[DEBUG] Event " << n_accepted << " (attempt " << n_attempts << "):\n";
            cout << "  W: (" << v_W.Px() << ", " << v_W.Py() << ", "
                             << v_W.Pz() << ", " << v_W.E()  << ")\n";
            for (size_t j=0; j<final_particles.size(); ++j) {
                cout << "  final[" << j << "]: PDG=" << final_particles[j].first
                     << " P=(" << final_particles[j].second.Px() << ", "
                     << final_particles[j].second.Py() << ", "
                     << final_particles[j].second.Pz() << ", "
                     << final_particles[j].second.E()  << ")\n";
            }
        }

        // Progress report
        if (n_accepted % progress_step == 0) {
            cout << "  Progress: " << n_accepted << " / " << target_events
                 << " good events  (attempts: " << n_attempts << ")" << endl;
        }
    }

    // Print rejection diagnostics
    long long n_rejected_total = n_reject_electron + n_reject_mass
                               + n_reject_decay + n_reject_finalcheck
                               + weighter.nRejectEvent();
    cout << "\nFinished processing decays." << endl;
    cout << "  Requested events:         " << target_events << endl;
    cout << "  Total attempts:           " << n_attempts << endl;
    cout << "  Accepted events:          " << all_final_particles.size() << endl;
    cout << "  Total rejected:           " << n_rejected_total << endl;
    cout << "    - electron generation:  " << n_reject_electron << endl;
    cout << "    - intermediate mass:    " << n_reject_mass << endl;
    cout << "    - decay failures:       " << n_reject_decay << endl;
    cout << "    - final-state checks:   " << n_reject_finalcheck << endl;
    if (x_mass_ps || dr_mass_ps)
        cout << "  ps mass draws above the accept bound: " << n_ps_over_bound
             << (n_ps_over_bound ? "  <-- raise the bound margin" : "  (exact)") << endl;
    weighter.printSummary(cout);
    if (n_attempts > 0) {
        cout << "  Acceptance rate:          "
             << std::fixed << std::setprecision(2)
             << 100.0 * all_final_particles.size() / n_attempts << "%" << endl;
    }

    // -----------------------------------------------------
    // Write the truth ntuple (before the LUND file, so a crash in the
    // writer below still leaves a usable density for the weight builder).
    // gROOT->cd() afterwards: Close() leaves gDirectory dangling, and the
    // plotting section further down creates canvases.
    // -----------------------------------------------------
    if (truth_tf && truth_tree) {
        truth_tf->cd();
        truth_tree->Write();
        cout << "Written " << truth_tree->GetEntries()
             << " rows to " << input.truth_ntuple_file << ":truth" << endl;
        truth_tf->Close();
        truth_tf = nullptr;
        truth_tree = nullptr;
        gROOT->cd();
    }

    // -----------------------------------------------------
    // Write LUND file
    // -----------------------------------------------------
    if (input.write_lund) {
        cout << "Creating LUND file..." << endl;
        ofstream fout(lund_filename);
        if (!fout.is_open()) {
            cerr << "ERROR: cannot open " << lund_filename << " for writing." << endl;
        } else {
            int nEvents = (int)all_final_particles.size();
            int nWritten = 0;
            for (int i=0; i<nEvents; ++i) {
                // Belt + suspenders: skip any event that still contains junk
                bool event_ok = true;
                for (const auto& pr : all_final_particles[i]) {
                    const int pid = pr.first;
                    const auto& v = pr.second;
                    if (!finite4(v) || v.E() <= 0.0) { event_ok = false; break; }
                    if (pid != 22 && !nonzeroP(v))   { event_ok = false; break; }
                }
                if (!event_ok) continue;
                ++nWritten;

                int num_particles = (int)all_final_particles[i].size();
                fout << "\t" << num_particles
                     << " " << 1 << " " << 1 << " " << 0. << " " << 0 << " " << 11 << " " << input.beam_energy
                     << " " << 2212 << " " << PDG::proton << " " << "0\n";
	
		double vx_rand = gen.rnd.Uniform(-0.2, 0.2);
		double vy_rand = gen.rnd.Uniform(-0.2, 0.2);
                double vz_rand = gen.rnd.Uniform(-5.0, 0.0);

                for (size_t j=0; j<all_final_particles[i].size(); ++j) {
                    int pid = all_final_particles[i][j].first;
                    TLorentzVector &v = all_final_particles[i][j].second;
                    fout << j+1 << " "
                         << 0 << " " << 1 << " " << pid << " " << 0 << " " << 0 << " " 
                         << std::fixed << std::setprecision(6)
                         << v.Px() << " " << v.Py() << " " << v.Pz() << " " << v.E() << " "
                         << getMass(pid) << " " << vx_rand << " " << vy_rand << " " << vz_rand << "\n";
                }
            }
            fout.close();
            cout << "Written " << nWritten << " events to " << lund_filename << endl;
            if (nWritten != nEvents) {
                cout << "WARNING: " << (nEvents - nWritten)
                     << " events dropped at LUND writing stage (should not happen)." << endl;
            }
        }
    } else {
        cout << "Skipping LUND file creation." << endl;
    }

    // -----------------------------------------------------
    // Simple plots, if requested
    // -----------------------------------------------------
    // -----------------------------------------------------
    // Fit -t distribution with exp(-B * t') and compare to input
    // (always do this if we have events, independent of gen_plots)
    // -----------------------------------------------------
    // The same check for the u-channel events (h_u against u_slope) when
    // u_fraction > 0. The fit is stored on the histogram as `fname`.
    auto verifySlope = [](TH1D *h, double B_in, const char *fname, const char *label) {
        if (h->GetEntries() <= 50) return;
        double fit_lo = h->GetBinLowEdge(2);

        // Restrict to ~2 mean values: beyond this kinematic phase space
        // dominates over the exponential weighting, especially at small B
        double mean_t = h->GetMean();
        double fit_hi = std::min(
            h->GetXaxis()->GetBinUpEdge(h->FindLastBinAbove(5)),
            2.0 * mean_t
        );
        if (fit_hi <= fit_lo) fit_hi = mean_t;

        TF1 *f_exp = new TF1(fname, "[0]*exp(-[1]*x)", fit_lo, fit_hi);
        f_exp->SetParameters(h->GetMaximum(), B_in > 0 ? B_in : 1.0);
        f_exp->SetParNames("Norm", "B_fit");
        h->Fit(f_exp, "RQ0");

        double B_fit   = f_exp->GetParameter(1);
        double B_err   = f_exp->GetParError(1);
        double chi2ndf = (f_exp->GetNDF() > 0)
                    ? f_exp->GetChisquare() / f_exp->GetNDF() : -1;

        cout << "\n===== " << label << "-slope verification =====" << endl;
        cout << "  Input  " << label << "_slope (B_in):  " << B_in << " GeV^{-2}" << endl;
        cout << "  Fitted " << label << "_slope (B_fit): " << std::fixed << std::setprecision(3)
            << B_fit << " +/- " << B_err << " GeV^{-2}" << endl;
        cout << "  Fit range:              [" << fit_lo << ", " << fit_hi << "] GeV^2" << endl;
        cout << "  chi2/ndf:               " << std::setprecision(2) << chi2ndf << endl;

        // For B=0, just check the shape is flat; pull only meaningful for B > 0
        if (B_in > 0) {
            double pull = std::abs(B_fit - B_in) / std::max(B_err, 1e-9);
            if (pull < 3.0)
                cout << "  Status: PASS (|pull| = " << std::setprecision(1) << pull << ")" << endl;
            else
                cout << "  Status: ** FAIL ** (|pull| = " << pull << ")" << endl;
        } else {
            cout << "  Status: B=0 (flat generation), fitted B = " << B_fit << endl;
        }
        cout << "================================\n" << endl;
    };
    verifySlope(h_t, input.t_slope, "f_exp", "t");
    if (input.u_fraction > 0.0) {
        // of the events that are not double-Regge (those are always t-channel)
        cout << "u-channel fraction: requested " << input.u_fraction << ", generated "
             << std::setprecision(4)
             << h_u->GetEntries() / std::max(1.0, h_t->GetEntries() + h_u->GetEntries()
                                                  - h_t1->GetEntries())
             << endl;
        verifySlope(h_u, input.u_slope, "f_exp_u", "u");
    }
    if (input.dr_fraction > 0.0) {
        cout << "double-Regge fraction: requested " << input.dr_fraction << ", generated "
             << std::setprecision(4)
             << h_t1->GetEntries() / std::max(1.0, h_t->GetEntries() + h_u->GetEntries())
             << " (after any accept-reject weights)" << endl;
        verifySlope(h_t1, input.dr_slope, "f_exp_dr", "dr");
    }

    if (input.gen_plots) {
        cout << "Generating plots..." << endl;
        TCanvas *c1 = new TCanvas("c1", "Scattered Electron Theta", 800, 600);
        h_e_theta->Draw();

        TCanvas *c2 = new TCanvas("c2", "Invariant Mass W", 800, 600);
        h_W->Draw();

        TCanvas *c3 = new TCanvas("c3", "All Plots", 800, 600);
        h_X->SetLineColor(kRed);
        h_X->Draw();
        h_int->Draw("SAMEE");

        // -t distribution with exponential fit overlay
        TCanvas *c4 = new TCanvas("c4", "-t Distribution", 800, 600);
        // gPad->SetLogy();
        h_t->SetLineColor(kBlue);
        h_t->SetLineWidth(2);
        h_t->Draw();
        // Re-draw the fit on top (get the function attached by Fit)
        TF1 *f_drawn = h_t->GetFunction("f_exp");
        if (f_drawn) {
            f_drawn->SetLineColor(kRed);
            f_drawn->SetLineWidth(2);
            f_drawn->Draw("SAME");
        }
        // Add a legend with fit result
        TLegend *leg_t = new TLegend(0.45, 0.70, 0.88, 0.88);
        leg_t->AddEntry(h_t, "Generated t - t_{min}", "l");
        if (f_drawn) {
            char buf[128];
            snprintf(buf, sizeof(buf),
                     "Fit: exp(-B #upoint t'), B = %.2f #pm %.2f",
                     f_drawn->GetParameter(1), f_drawn->GetParError(1));
            leg_t->AddEntry(f_drawn, buf, "l");
            snprintf(buf, sizeof(buf), "Input t_slope = %.2f", input.t_slope);
            leg_t->AddEntry((TObject*)nullptr, buf, "");
        }
        leg_t->Draw();

        // -u distribution of the u-channel events, the same way
        if (input.u_fraction > 0.0) {
            TCanvas *c4u = new TCanvas("c4u", "-u Distribution (u-channel events)", 800, 600);
            h_u->SetLineColor(kBlue);
            h_u->SetLineWidth(2);
            h_u->Draw();
            TF1 *fu_drawn = h_u->GetFunction("f_exp_u");
            if (fu_drawn) {
                fu_drawn->SetLineColor(kRed);
                fu_drawn->SetLineWidth(2);
                fu_drawn->Draw("SAME");
            }
            TLegend *leg_u = new TLegend(0.45, 0.70, 0.88, 0.88);
            leg_u->AddEntry(h_u, "Generated u - u_{min}", "l");
            if (fu_drawn) {
                char buf[128];
                snprintf(buf, sizeof(buf),
                         "Fit: exp(-B #upoint u'), B = %.2f #pm %.2f",
                         fu_drawn->GetParameter(1), fu_drawn->GetParError(1));
                leg_u->AddEntry(fu_drawn, buf, "l");
                snprintf(buf, sizeof(buf), "Input u_slope = %.2f", input.u_slope);
                leg_u->AddEntry((TObject*)nullptr, buf, "");
            }
            leg_u->Draw();
        }

        // Q2 distribution
        TCanvas *c5 = new TCanvas("c5", "Q2 Distribution", 800, 600);
        // gPad->SetLogy();
        h_Q2->SetLineColor(kBlue);
        h_Q2->SetLineWidth(2);
        h_Q2->Draw();

        // E' distribution
        TCanvas *c6 = new TCanvas("c6", "Scattered Electron Energy", 800, 600);
        h_Ep->SetLineColor(kBlue);
        h_Ep->SetLineWidth(2);
        h_Ep->Draw();

        // Leading / sub-leading proton |p| (overlaid)
        TCanvas *c7 = new TCanvas("c7", "Final-State Proton Momenta", 800, 600);
        h_p_lead->SetLineColor(kBlue);
        h_p_lead->SetLineWidth(2);
        h_p_sub->SetLineColor(kRed);
        h_p_sub->SetLineWidth(2);
        // set y-range to fit whichever spectrum is taller so neither clips
        double p_ymax = std::max(h_p_lead->GetMaximum(), h_p_sub->GetMaximum());
        double p_xmin = std::min(h_p_lead->GetXaxis()->GetXmin(), h_p_sub->GetXaxis()->GetXmin());
        double p_xmax = std::max(h_p_lead->GetXaxis()->GetXmax(), h_p_sub->GetXaxis()->GetXmax());
        h_p_lead->GetXaxis()->SetRangeUser(0, p_xmax);
        h_p_lead->SetMaximum(1.1 * p_ymax);
        h_p_lead->SetTitle("Final-state proton momentum magnitude; |p| [GeV]; Counts");
        h_p_lead->Draw();
        h_p_sub->Draw("SAME");
        TLegend *leg_p = new TLegend(0.6, 0.72, 0.88, 0.88);
        leg_p->AddEntry(h_p_lead, "Leading proton |p|", "l");
        leg_p->AddEntry(h_p_sub,  "Sub-leading proton |p|", "l");
        leg_p->Draw();
        // c7->SaveAs("proton_momenta.png"); // viewable even in batch (-b) mode

        // cos(theta*) in the gamma* p CM: X (truth and the like-sign
        // subtraction), and each final-state particle by role
        TCanvas *c8 = new TCanvas("c8", "cos(theta*) in the gamma* p CM", 1200, 500);
        c8->Divide(2, 1);
        c8->cd(1);
        h_theta_X->SetLineColor(kRed);
        h_theta_X->SetLineWidth(2);
        h_theta_X->SetMaximum(1.21 * std::max(h_theta_X->GetMaximum(), h_int_theta->GetMaximum()));
        h_theta_X->SetMinimum(std::min(0.0, 1.1 * h_int_theta->GetMinimum()));   // LS can go negative
        h_theta_X->Draw();
        h_int_theta->Draw("SAMEE");
        TLegend *leg_x = new TLegend(0.15, 0.72, 0.55, 0.88);
        leg_x->AddEntry(h_theta_X,   "X (truth)", "l");
        leg_x->AddEntry(h_int_theta, "pooled p#bar{p} #minus like-sign pp", "lep");
        leg_x->Draw();
        c8->cd(2);
        h_theta_p1_CM->SetLineColor(kBlue);
        h_theta_p2_CM->SetLineColor(kRed);
        h_phi_pbar_CM->SetLineColor(kGreen + 2);
        for (TH1D *h : {h_theta_p1_CM, h_theta_p2_CM, h_phi_pbar_CM}) h->SetLineWidth(2);
        h_theta_p1_CM->SetMaximum(1.1 * std::max({h_theta_p1_CM->GetMaximum(),
                                                  h_theta_p2_CM->GetMaximum(),
                                                  h_phi_pbar_CM->GetMaximum()}));
        h_theta_p1_CM->GetYaxis()->SetRangeUser(0, h_theta_p1_CM->GetMaximum() * 1.1);
        h_theta_p1_CM->SetTitle("Final-state particles; cos#theta^{*}; Counts");
        h_theta_p1_CM->Draw("E");
        h_theta_p2_CM->Draw("SAMEE");
        h_phi_pbar_CM->Draw("SAMEE");
        TLegend *leg_c = new TLegend(0.35, 0.72, 0.75, 0.88);
        leg_c->AddEntry(h_theta_p1_CM, "p_{1}: faster proton (lab |p|)", "l");
        leg_c->AddEntry(h_theta_p2_CM, "p_{2}: slower proton", "l");
        leg_c->AddEntry(h_phi_pbar_CM, "#bar{p}", "l");
        leg_c->Draw();

        // Pair cos(theta*) with the protons ranked by lab |p|: left, the
        // three pairings; right, what the like-sign subtraction makes of them
        // -- pooled (p1 pbar + p2 pbar), like-sign (p1 p2), and pooled - LS
        TCanvas *c9 = new TCanvas("c9", "Pair cos(theta*) in the gamma* p CM, momentum-ranked", 1200, 500);
        c9->Divide(2, 1);
        c9->cd(1);
        h_theta_p1pbar_CM->SetLineColor(kBlue);
        h_theta_p2pbar_CM->SetLineColor(kRed);
        h_theta_p1p2_CM->SetLineColor(kGreen + 2);
        for (TH1D *h : {h_theta_p1pbar_CM, h_theta_p2pbar_CM, h_theta_p1p2_CM}) h->SetLineWidth(2);
        h_theta_p1pbar_CM->SetMaximum(1.1 * std::max({h_theta_p1pbar_CM->GetMaximum(),
                                                      h_theta_p2pbar_CM->GetMaximum(),
                                                      h_theta_p1p2_CM->GetMaximum()}));
        h_theta_p1pbar_CM->SetMinimum(0);
        h_theta_p1pbar_CM->SetTitle("Pairs, protons ranked by lab |p|; cos#theta^{*}_{pair}; Counts");
        h_theta_p1pbar_CM->Draw("HIST");
        h_theta_p2pbar_CM->Draw("HIST SAME");
        h_theta_p1p2_CM->Draw("HIST SAME");
        TLegend *leg_pr = new TLegend(0.30, 0.72, 0.70, 0.88);
        leg_pr->AddEntry(h_theta_p1pbar_CM, "p_{1}#bar{p} (faster proton)", "l");
        leg_pr->AddEntry(h_theta_p2pbar_CM, "p_{2}#bar{p} (slower proton)", "l");
        leg_pr->AddEntry(h_theta_p1p2_CM,   "p_{1}p_{2} (like-sign)", "l");
        leg_pr->Draw();

        c9->cd(2);
        TH1D *h_pooled = (TH1D *)h_theta_p1pbar_CM->Clone("h_theta_pooled_CM");
        h_pooled->Add(h_theta_p2pbar_CM);
        TH1D *h_ls_sub = (TH1D *)h_pooled->Clone("h_theta_pooled_minus_LS_CM");
        h_ls_sub->Add(h_theta_p1p2_CM, -1.0);
        h_pooled->SetLineColor(kBlue);
        h_ls_sub->SetLineColor(kBlack);
        TH1D *h_ls = (TH1D *)h_theta_p1p2_CM->Clone("h_theta_LS_CM");
        h_pooled->SetMaximum(1.1 * h_pooled->GetMaximum());
        h_pooled->SetMinimum(std::min(0.0, 1.1 * h_ls_sub->GetMinimum()));
        h_pooled->SetTitle("Like-sign subtraction; cos#theta^{*}_{pair}; Counts");
        h_pooled->Draw("HIST");
        h_ls->Draw("HIST SAME");
        h_ls_sub->Draw("HIST SAME");
        TLegend *leg_ls = new TLegend(0.30, 0.72, 0.70, 0.88);
        leg_ls->AddEntry(h_pooled, "pooled (p_{1}#bar{p} + p_{2}#bar{p})", "l");
        leg_ls->AddEntry(h_ls,     "like-sign (p_{1}p_{2})", "l");
        leg_ls->AddEntry(h_ls_sub, "pooled #minus like-sign", "l");
        leg_ls->Draw();
    }

    cout << "Event generation complete." << endl;
}

