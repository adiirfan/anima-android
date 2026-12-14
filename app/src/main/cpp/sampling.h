#pragma once
// The step-by-step drawing shared by every model: how the picture moves from one noise level to the next
// (the sampler), along a list of noise levels (the schedule). Every model here is a flow model: it gives a
// velocity v at (x, sigma), and the clean picture it sees is x - sigma * v. The formulas follow ComfyUI's
// k-diffusion samplers for flow models, so a schedule and sampler give the same steps as there.
//
// A model's own sampler with its own schedule gives exactly the numbers its old loop did (same float maths, same
// noise order), so default pictures do not change.

#include <atomic>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace samp {

enum Kind : int { OWN = -1, EULER = 0, EULER_A = 1, DPMPP_2M = 2, HEUN = 3, LCM = 4, ER_SDE = 5, KINDS = 6 };

// What the app asked for: the sampler (OWN = the model's usual one) and the noise levels (empty = the model's
// usual ones, else the levels of every step without the final 0).
struct Choice {
    int kind = OWN;
    std::vector<double> sig;
    double erFirst = 0.99997997;   // ER-SDE's first level for this model (see erSdeFirst())
};

// Guidance for the next picture: above 1 every step runs the model a second time with the negative prompt and pushes
// the result away from it. The negative prompt comes as token ids or as reader rows, whichever the model reads.
struct Guide {
    float g = 1.f;
    std::vector<int32_t> ids;
    std::vector<float> rows;
    std::vector<int32_t> ids2;   // Anima: ids = Qwen ids, ids2 = T5 ids, rows = the T5 emphasis weights
    bool on() const { return g > 1.f; }
};

// The guided result u + g (c - u), written over [c].
inline void mixGuided(std::vector<float>& c, const std::vector<float>& u, float g) {
    for (size_t k = 0; k < c.size(); k++) c[k] = u[k] + g * (c[k] - u[k]);
}
// The same from the chip's half-precision outputs, into [out].
inline void mixGuided(const _Float16* c, const _Float16* u, float g, std::vector<float>& out) {
    for (size_t k = 0; k < out.size(); k++) { float a = (float)u[k]; out[k] = a + g * ((float)c[k] - a); }
}

// The flow models' two noise-level curves for t in (0, 1]: a plain shift (ComfyUI ModelSamplingDiscreteFlow /
// AuraFlow) and the exponential one (Flux-style mu).
inline double shiftSigma(double shift, double t) { return shift * t / (1.0 + (shift - 1.0) * t); }
inline double muSigma(double mu, double t) { return t <= 0 ? 0.0 : std::exp(mu) / (std::exp(mu) + (1.0 / t - 1.0)); }

// ER-SDE cannot start at exactly 1 (sigma / (1 - sigma) is infinite there): ComfyUI moves the first level to the
// model's sigma at 1e-4 of the way, in float32 (offset_first_sigma_for_snr). [firstAt] is that value.
inline double erSdeFirst(double sigmaAtOffset) { return (double)(float)sigmaAtOffset; }

struct Hooks {
    // The model's velocity at (x, sigma) into v (same layout as x). [call] counts the model runs, 0 = the first.
    std::function<bool(const std::vector<float>& x, double sigma, int call, std::vector<float>& v)> eval;
    // Fresh standard-normal noise into n (same layout as x), drawn in the model's own order. Needed by
    // euler_ancestral, lcm and er_sde only.
    std::function<void(std::vector<float>& n)> noise;
    // After every update: put back what must not change (Wan's start frame). Optional.
    std::function<void(std::vector<float>& x)> hold;
    // After every step: (steps done, steps). Optional.
    std::function<void(int, int)> progress;
    double erSdeFirst = 0.99997997;   // see erSdeFirst()
};

// Set from the app's Stop button (Engine.stopDrawing): the drawing ends before its next model run, with "stopped".
// One flag for every engine (only one picture is drawn at a time); the app clears it before each picture.
inline std::atomic<bool>& stopFlag() { static std::atomic<bool> f{false}; return f; }

// ER-SDE's noise scaler (ComfyUI sample_er_sde default).
inline double erNoiseScaler(double x) { return x * (std::exp(std::pow(x, 0.3)) + 10.0); }

inline const char* name(int kind) {
    static const char* n[] = {"euler", "euler_ancestral", "dpmpp_2m", "heun", "lcm", "er_sde"};
    return kind >= 0 && kind < KINDS ? n[kind] : "own";
}

// Runs the steps along sig (the levels, ending in 0) on x, which holds the starting noise already scaled to sig[0].
inline bool run(int kind, const std::vector<double>& sig, std::vector<float>& x, const Hooks& h, std::string* err) {
    const int steps = (int)sig.size() - 1;
    if (steps < 1 || sig.back() != 0.0) { *err = "the noise levels must end in 0"; return false; }
    const size_t n = x.size();
    std::vector<float> v(n), d(n), old(n), oldD(n), nz, x2, v2;
    int calls = 0;
    auto eval = [&](const std::vector<float>& at, double s, std::vector<float>& out) {
        if (stopFlag()) { *err = "stopped"; return false; }
        out.resize(n);
        return h.eval(at, s, calls++, out);
    };
    auto fresh = [&]() -> std::vector<float>& {
        nz.assign(n, 0.f);
        if (h.noise) h.noise(nz);
        return nz;
    };
    // ER-SDE: lambda = sigma / (1 - sigma) on levels whose first one is moved off 1
    std::vector<double> s2 = sig, lam;
    if (kind == ER_SDE) {
        if (s2[0] >= 1.0) s2[0] = h.erSdeFirst;
        lam.resize(s2.size());
        for (size_t i = 0; i < s2.size(); i++) lam[i] = s2[i] > 0 ? s2[i] / (1 - s2[i]) : 0.0;
    }
    for (int i = 0; i < steps; i++) {
        const double s = kind == ER_SDE ? s2[i] : sig[i], sn = sig[i + 1];
        if (!eval(x, s, v)) return false;
        switch (kind) {
        default:
        case EULER: {
            const float dt = (float)(sn - s);
            for (size_t k = 0; k < n; k++) x[k] += dt * v[k];
            break;
        }
        case LCM: {   // the clean picture, re-noised to the next level with fresh noise
            const float s0 = (float)s, s1 = (float)sn;
            const std::vector<float>* nn = s1 > 0 ? &fresh() : nullptr;
            for (size_t k = 0; k < n; k++) {
                const float x0 = x[k] - s0 * v[k];
                x[k] = s1 > 0 ? (1 - s1) * x0 + s1 * (*nn)[k] : x0;
            }
            break;
        }
        case EULER_A: {   // ComfyUI sample_euler_ancestral_RF, eta 1
            for (size_t k = 0; k < n; k++) d[k] = x[k] - (float)s * v[k];
            if (sn == 0) { x = d; break; }
            const double down = sn * sn / s, aNext = 1 - sn, aDown = 1 - down;
            const double renoise = std::sqrt(std::max(0.0, sn * sn - down * down * aNext * aNext / (aDown * aDown)));
            const float r = (float)(down / s), keep = (float)(aNext / aDown);
            auto& nn = fresh();
            for (size_t k = 0; k < n; k++) x[k] = keep * (r * x[k] + (1 - r) * d[k]) + (float)renoise * nn[k];
            break;
        }
        case DPMPP_2M: {   // ComfyUI sample_dpmpp_2m
            for (size_t k = 0; k < n; k++) d[k] = x[k] - (float)s * v[k];
            if (sn == 0) { x = d; break; }
            const double t = -std::log(s), tn = -std::log(sn), hh = tn - t;
            const float a = (float)(sn / s), b = (float)(-std::expm1(-hh));
            if (i == 0) {
                for (size_t k = 0; k < n; k++) x[k] = a * x[k] + b * d[k];
            } else {
                const double r = (t - (-std::log(sig[i - 1]))) / hh;
                const float c1 = (float)(1 + 1 / (2 * r)), c2 = (float)(1 / (2 * r));
                for (size_t k = 0; k < n; k++) x[k] = a * x[k] + b * (c1 * d[k] - c2 * old[k]);
            }
            old = d;
            break;
        }
        case HEUN: {   // ComfyUI sample_heun: Euler to the next level, then the average of both slopes
            const float dt = (float)(sn - s);
            if (sn == 0) { for (size_t k = 0; k < n; k++) x[k] += dt * v[k]; break; }
            x2.resize(n);
            for (size_t k = 0; k < n; k++) x2[k] = x[k] + dt * v[k];
            if (h.hold) h.hold(x2);
            if (!eval(x2, sn, v2)) return false;
            for (size_t k = 0; k < n; k++) x[k] += dt * 0.5f * (v[k] + v2[k]);
            break;
        }
        case ER_SDE: {   // ComfyUI sample_er_sde, stage 3
            for (size_t k = 0; k < n; k++) d[k] = x[k] - (float)s2[i] * v[k];
            const int stage = std::min(3, i + 1);
            if (sn == 0) {
                x = d;
            } else {
                const double ls = lam[i], lt = lam[i + 1];
                const double as = s2[i] / ls, at = s2[i + 1] / lt;
                const double rr = erNoiseScaler(lt) / erNoiseScaler(ls);
                for (size_t k = 0; k < n; k++) x[k] = (float)(at / as * rr) * x[k] + (float)(at * (1 - rr)) * d[k];
                if (stage >= 2) {
                    double dt = lt - ls, step = -dt / 200.0, sm = 0, su = 0;
                    for (int q = 0; q < 200; q++) {
                        double pos = lt + q * step, sc = erNoiseScaler(pos);
                        sm += 1.0 / sc; su += (pos - ls) / sc;
                    }
                    sm *= step; su *= step;
                    const float c2 = (float)(at * (dt + sm * erNoiseScaler(lt)) / (ls - lam[i - 1]));
                    const float c3 = stage >= 3 ? (float)(at * (dt * dt / 2 + su * erNoiseScaler(lt))) : 0.f;
                    const float den3 = stage >= 3 ? (float)((ls - lam[i - 2]) / 2) : 1.f;
                    for (size_t k = 0; k < n; k++) {
                        const float dd = d[k] - old[k];
                        const float ddv = dd / (float)(ls - lam[i - 1]);
                        x[k] += c2 * dd;
                        if (stage >= 3) x[k] += c3 * (ddv - oldD[k]) / den3;
                        oldD[k] = ddv;
                    }
                }
                const float sn2 = (float)(at * std::sqrt(std::max(0.0, lt * lt - ls * ls * rr * rr)));
                auto& nn = fresh();
                for (size_t k = 0; k < n; k++) x[k] += sn2 * nn[k];
            }
            old = d;
            break;
        }
        }
        if (h.hold) h.hold(x);
        if (h.progress) h.progress(i + 1, steps);
    }
    return true;
}

// The levels to use: the app's (with the final 0 added) when it sent any, else the model's own.
inline std::vector<double> levels(const Choice& c, std::vector<double> own) {
    std::vector<double> s = c.sig.empty() ? std::move(own) : c.sig;
    if (s.empty() || s.back() != 0.0) s.push_back(0.0);
    return s;
}

}  // namespace samp
