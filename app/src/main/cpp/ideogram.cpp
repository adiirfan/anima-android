#include "ideogram.h"
#include "npu_lora.h"

#include <android/log.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <memory>
#include <random>

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "ideogram", __VA_ARGS__)

namespace {

double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Rpc {
    void* (*alloc)(int, uint32_t, int) = nullptr;
    void (*free)(void*) = nullptr;
    int (*toFd)(void*) = nullptr;
    bool open() {
        if (alloc) return true;
        void* l = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
        if (!l) return false;
        alloc = (void* (*)(int, uint32_t, int))dlsym(l, "rpcmem_alloc");
        free = (void (*)(void*))dlsym(l, "rpcmem_free");
        toFd = (int (*)(void*))dlsym(l, "rpcmem_to_fd");
        return alloc && free && toFd;
    }
} g_rpc;

bool readFloats(const std::string& path, size_t count, std::vector<float>* out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out->resize(count);
    f.read(reinterpret_cast<char*>(out->data()), (std::streamsize)(count * 4));
    if ((size_t)f.gcount() != count * 4) return false;
    char extra;
    return !f.read(&extra, 1);   // the exact size, nothing after it
}

// Qwen3-VL's interleaved rotation (theta 5,000,000, 128 angles per position, each written twice): angle i turns with
// the position's height for i % 3 == 1 and its width for i % 3 == 2 (both up to 60), its first number otherwise.
void rope(const std::vector<int>& pos3, _Float16* P, _Float16* Q) {
    const size_t L = pos3.size() / 3;
    double inv[128];
    for (int i = 0; i < 128; i++) inv[i] = 1.0 / std::pow(5e6, 2.0 * i / 256.0);
    for (size_t r = 0; r < L; r++)
        for (int i = 0; i < 128; i++) {
            const int axis = i < 60 && i % 3 == 1 ? 1 : i < 60 && i % 3 == 2 ? 2 : 0;
            const double a = pos3[r * 3 + axis] * inv[i];
            P[r * 256 + i] = P[r * 256 + 128 + i] = (_Float16)std::cos(a);
            Q[r * 256 + i] = Q[r * 256 + 128 + i] = (_Float16)std::sin(a);
        }
}

}  // namespace

Ideogram::~Ideogram() { release(); }

void Ideogram::release() {
    for (auto& b : bufs_) g_rpc.free(b.second.p);
    bufs_.clear();
    loraDirty_ = false;
}

// Every block's graph has the same "la" / "lb" inputs (the same layers), bound by name to one shared pair of buffers
// (bindGraph): refilled here before each block runs instead of a pair per block (rank 128: ~32 MB a block, ~1.1 GB for
// all 34 on the chip at once).
bool Ideogram::fillLora(const QnnCtx::Graph& g, int k, std::string* err) {
    const bool set = npuLorasSet();
    auto it = g_npuLoras.find(k);
    if (set && it == g_npuLoras.end()) { *err = "no LoRA slots for drawing block " + std::to_string(k); return false; }
    for (size_t i = 0; i < g.inNames.size(); i++) {
        const std::string& n = g.inNames[i];
        if (!isLoraInput(n)) continue;
        Shm& s = bufs_[n];
        if (!set) { if (loraDirty_) memset(s.p, 0, g.inBytes[i]); continue; }
        const bool a = n == "la";
        if ((a ? it->second.na : it->second.nb) * 2 != g.inBytes[i]) {
            *err = "LoRA slots of block " + std::to_string(k) + " have the wrong size (a download of another rank?)";
            return false;
        }
        memcpy(s.p, a ? it->second.a : it->second.b, g.inBytes[i]);
    }
    loraDirty_ = set;
    return true;
}

Shm& Ideogram::buf(const std::string& key, size_t bytes, std::string* err) {
    auto it = bufs_.find(key);
    if (it != bufs_.end()) {
        if (it->second.bytes != bytes) *err = "buffer " + key + " size mismatch";
        return it->second;
    }
    Shm s;
    s.p = g_rpc.alloc(25, 1, (int)bytes);
    if (!s.p) { *err = "rpcmem_alloc failed for " + key; return bufs_[key] = s; }
    s.bytes = bytes; s.fd = g_rpc.toFd(s.p);
    memset(s.p, 0, bytes);
    return bufs_[key] = s;
}

void Ideogram::dump(const char* name, const float* v, size_t n) const {
    // debugging: with a file or folder named "dump" in the model folder, stage outputs go to <folder>/dump_out
    if (access((dir_ + "/dump").c_str(), F_OK) != 0) return;
    const std::string d = dir_ + "/dump_out";
    mkdir(d.c_str(), 0775);
    std::ofstream(d + "/" + name + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(v), (std::streamsize)(n * 4));
}

bool Ideogram::bindGraph(QnnCtx& c, QnnCtx::Graph& g, int block, std::string* err) {
    for (int io = 0; io < 2; io++) {
        auto& names = io ? g.outNames : g.inNames;
        auto& bytes = io ? g.outBytes : g.inBytes;
        for (size_t i = 0; i < names.size(); i++) {
            std::string key = names[i];
            if (block >= 0 && io == 0 && key == "x") key = "s" + std::to_string(block % 2);
            if (block >= 0 && io == 1 && key == "x_out") key = "s" + std::to_string((block + 1) % 2);
            // the negative prompt's pass keeps its own prompt rows, masks, positions and in-between rows
            if (!pass_.empty() && (key == "txt" || key == "kb" || key == "P" || key == "Q" || key == "v" || key == "s0" || key == "s1"))
                key += pass_;
            Shm& s = buf(key, bytes[i], err);
            if (!err->empty()) return false;
            if (!c.bind(g, io == 0, i, s, err)) return false;
        }
    }
    return true;
}

bool Ideogram::runFile(const std::string& file, const std::string& graph, std::string* err) {
    QnnCtx c;
    if (!c.load(dir_ + "/" + file, err)) return false;
    QnnCtx::Graph* g = c.graph(graph);
    if (!g) { *err = file + " has no graph " + graph; return false; }
    return bindGraph(c, *g, -1, err) && c.exec(*g, err);
}

bool Ideogram::init(const std::string& dir, const std::string& libDir, std::string* err) {
    if (ready_ && dir == dir_) return true;
    ready_ = false;
    dir_ = dir;
    if (const char* a = getenv("IDEOGRAM_AHEAD")) ahead_ = std::max(1, atoi(a));
    if (!QnnBackend::get().open(libDir, err)) return false;
    if (!g_rpc.open()) { *err = "libcdsprpc.so not available"; return false; }
    for (const char* f : {"txt.bin", "b0.bin", "b33.bin", "fenc.bin", "fdec.bin", "sigmas.txt"})
        if (access((dir + "/" + f).c_str(), R_OK) != 0) { *err = std::string("Ideogram file missing: ") + f; return false; }
    std::vector<float> lat;
    if (!readFloats(dir + "/feat_norm.f32", FEAT, &norm_) || !readFloats(dir + "/time_table.f32", (size_t)LEVELS * ADA, &time_)
        || !readFloats(dir + "/latent.f32", 2 * C, &lat)) {
        *err = "Ideogram tables missing or the wrong size (feat_norm.f32, time_table.f32, latent.f32)";
        return false;
    }
    scale_.assign(lat.begin(), lat.begin() + C);
    shift_.assign(lat.begin() + C, lat.end());
    LOGI("Ideogram ready (%s)", dir.c_str());
    ready_ = true;
    return true;
}

bool Ideogram::generate(const float* feats, int n, const uint8_t* editRgb, uint64_t seed, IdeogramResult* r, std::string* err,
                        const std::function<void(int, int)>& progress) {
    // the negative prompt's pass buffers: emptied before a drawing (a stopped one may have left them, sized for
    // another kind of picture) and after the steps, so a guided picture holds no extra memory afterwards
    auto dropPass = [this] {
        for (auto it = bufs_.begin(); it != bufs_.end();) {
            const std::string& k = it->first;
            if (k == "txtu" || k == "kbu" || k == "Pu" || k == "Qu" || k == "vu" || k == "s0u" || k == "s1u") { g_rpc.free(it->second.p); it = bufs_.erase(it); } else ++it;
        }
    };
    dropPass();
    std::vector<double> sig;
    if (FILE* f = fopen((dir_ + "/sigmas.txt").c_str(), "r")) {
        double v;
        while (fscanf(f, "%lf", &v) == 1) if (v > 0 && v <= 1) sig.push_back(v);
        fclose(f);
    }
    if (sig.empty()) { *err = "no noise levels in sigmas.txt"; return false; }
    sig = samp::levels(sampling, sig);
    const int STEPS = (int)sig.size() - 1;
    const bool edit = editRgb != nullptr;
    // an edit's prompt ends before "<|im_start|>assistant\n": the reader is causal, so its first rows are the same
    const int nt = edit ? std::max(n - EDIT_DROP, 1) : n, nt0 = nt;
    if (n < 1 || nt > TS) { *err = "prompt too long (more than 256 words with the template)"; return false; }
    if (progress) progress(0, STEPS);
    const int hh = S / 16, ww = S / 16, N = hh * ww;   // 48 x 48 picture rows
    const int rh = hh / 2, rw = ww / 2, NR = edit ? rh * rw : 0;   // 24 x 24 reference rows
    const int L = TS + NR + N;
    const char kind = edit ? 'e' : 'p';
    LOGI("Ideogram: %s, %d prompt rows, %d steps", edit ? "edit" : "new picture", nt, STEPS);

    // ---- the prompt rows: the reader's rows normed on the processor (fp32: the last layer's numbers reach
    // thousands), padded to 256 slots, then the model's prompt rows on the chip (once per picture); with guidance the
    // negative prompt's too, into its own buffers
    const bool guided = guide.on();
    const int NPASS = guided ? 2 : 1;
    const int nu0 = guided ? (int)(guide.rows.size() / FEAT) : 0;
    const int nu = edit ? std::max(nu0 - EDIT_DROP, 1) : nu0;
    if (guided && (nu0 < 1 || nu > TS)) { *err = "negative prompt too long (more than 256 words with the template)"; return false; }
    LOGI("Ideogram: guidance %.2f, %d pass%s per step", guide.g, NPASS, NPASS == 2 ? "es" : "");
    double t0 = nowMs();
    for (int ps = 0; ps < NPASS; ps++) {
        const float* feats_p = ps ? guide.rows.data() : feats;
        const int nt_p = ps ? nu : nt;
        pass_ = ps ? "u" : "";
        Shm& fs = buf("feats", (size_t)TS * FEAT * 2, err);
        if (!err->empty()) return false;
        auto* x = (_Float16*)fs.p;
        memset(x, 0, fs.bytes);
        for (int row = 0; row < nt_p; row++) {
            const float* in = feats_p + (size_t)row * FEAT;
            double ss = 0;
            for (int k = 0; k < FEAT; k++) ss += (double)in[k] * in[k];
            const float inv = (float)(1.0 / std::sqrt(ss / FEAT + 1e-6));
            for (int k = 0; k < FEAT; k++) x[(size_t)row * FEAT + k] = (_Float16)(in[k] * inv * norm_[k]);
        }
        if (!runFile("txt.bin", "txt", err)) { pass_.clear(); return false; }
        pass_.clear();
        auto it = bufs_.find("feats");   // read; free them
        g_rpc.free(it->second.p); bufs_.erase(it);
    }
    r->msText = nowMs() - t0;

    // ---- an edit: the picture's latent rows (the tiny encoder), in the model's format, as reference rows
    t0 = nowMs();
    if (edit) {
        Shm& ei = buf("eimg", (size_t)3 * S * S * 2, err);
        if (!err->empty()) return false;
        auto* e = (_Float16*)ei.p;
        for (size_t q = 0; q < (size_t)S * S; q++)
            for (int c = 0; c < 3; c++) e[c * (size_t)S * S + q] = (_Float16)(editRgb[q * 3 + c] / 255.f);
        if (!runFile("fenc.bin", "enc", err)) return false;
        const auto* rl = (const _Float16*)bufs_["rlat"].p;   // (2304, 128): row y * 48 + x, channel c * 4 + pi * 2 + pj
        Shm& rf = buf("ref", (size_t)NR * 512 * 2, err);
        if (!err->empty()) return false;
        auto* ref = (_Float16*)rf.p;
        // ComfyUI's _ref_to_tokens: token (gh, gw), inside it (row cell, pi, col cell, pj, c)
        for (int gh = 0; gh < rh; gh++)
            for (int gw = 0; gw < rw; gw++)
                for (int rc = 0; rc < 2; rc++)
                    for (int pi = 0; pi < 2; pi++)
                        for (int cc = 0; cc < 2; cc++)
                            for (int pj = 0; pj < 2; pj++)
                                for (int c = 0; c < 32; c++) {
                                    const int ch = c * 4 + pi * 2 + pj;
                                    const size_t p = (size_t)(2 * gh + rc) * ww + 2 * gw + cc;
                                    const size_t o = ((size_t)gh * rw + gw) * 512 + (((rc * 2 + pi) * 2 + cc) * 2 + pj) * 32 + c;
                                    ref[o] = (_Float16)((float)rl[p * C + ch] * scale_[ch] + shift_[ch]);
                                }
        {   // debugging: the reference latent in the model's format, (2304 rows, 128 channels)
            std::vector<float> d((size_t)N * C);
            for (int p = 0; p < N; p++)
                for (int ch = 0; ch < C; ch++) d[(size_t)p * C + ch] = (float)rl[(size_t)p * C + ch] * scale_[ch] + shift_[ch];
            dump("ref_lat", d.data(), d.size());
        }
        for (const char* k : {"eimg", "rlat"}) { auto it = bufs_.find(k); g_rpc.free(it->second.p); bufs_.erase(it); }
    }
    r->msEncode = nowMs() - t0;

    // ---- positions and the key bias: prompt slots (j, j, j), the reference grid from the prompt's end, the picture
    // grid from 65536; the padding slots' keys masked. Each pass has its own: the reference grid starts at its prompt's end.
    for (int ps = 0; ps < NPASS; ps++) {
        const int nt = ps ? nu : nt0;
        const std::string sx = ps ? "u" : "";
        std::vector<int> pos((size_t)L * 3);
        for (int j = 0; j < TS; j++) pos[j * 3] = pos[j * 3 + 1] = pos[j * 3 + 2] = j;
        for (int y = 0; y < rh && edit; y++)
            for (int x = 0; x < rw; x++) {
                const size_t q = (size_t)(TS + y * rw + x) * 3;
                pos[q] = nt; pos[q + 1] = nt + y; pos[q + 2] = nt + x;
            }
        for (int y = 0; y < hh; y++)
            for (int x = 0; x < ww; x++) {
                const size_t q = (size_t)(TS + NR + y * ww + x) * 3;
                pos[q] = IMG_OFFSET; pos[q + 1] = IMG_OFFSET + y; pos[q + 2] = IMG_OFFSET + x;
            }
        Shm& P = buf("P" + sx, (size_t)L * HD * 2, err);
        Shm& Q = buf("Q" + sx, (size_t)L * HD * 2, err);
        Shm& kb = buf("kb" + sx, (size_t)L * 2, err);
        if (!err->empty()) return false;
        rope(pos, (_Float16*)P.p, (_Float16*)Q.p);
        auto* k = (_Float16*)kb.p;
        for (int j = 0; j < L; j++) k[j] = (_Float16)(j >= nt && j < TS ? -30000.f : 0.f);
    }

    // ---- drawing: every step loads the 34 block files in turn (only this kind's graph) and runs them
    t0 = nowMs();
    std::vector<float> z((size_t)N * C);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : z) v = nd(rng);
    {   // debugging: the computer reference's starting noise (128 x 48 x 48) from <folder>/dump/noise.f32, if there
        std::vector<float> nz;
        if (readFloats(dir_ + "/dump/noise.f32", (size_t)N * C, &nz)) {
            for (int p = 0; p < N; p++)
                for (int ch = 0; ch < C; ch++) z[(size_t)p * C + ch] = nz[(size_t)ch * N + p];
            LOGI("starting noise from dump/noise.f32");
        }
    }
    for (auto& v : z) v *= (float)sig[0];
    std::vector<std::string> paths;
    for (int k = 0; k < NB; k++) paths.push_back(dir_ + "/b" + std::to_string(k) + ".bin");
    // the blocks' graphs: LoRA-only downloads hold just "l" + the plain name (they draw the plain picture with empty
    // slots); a LoRA set for a download without LoRA graphs is refused here, not mid-drawing
    std::string pre;
    {
        std::string g;
        if (!npuLoraGraph(paths[0], std::string(1, kind) + std::to_string(S) + "x" + std::to_string(S) + "_0", "Ideogram 4.6", &g, err))
            return false;
        if (g[0] == 'l') pre = "l";
    }
    samp::Hooks hk;
    hk.erSdeFirst = sampling.erFirst;
    hk.noise = [&](std::vector<float>& v) { for (auto& e : v) e = nd(rng); };
    hk.eval = [&](const std::vector<float>& at, double sd, int call, std::vector<float>& out) {
        if (progress) progress(std::min(call + 1, STEPS), STEPS);
        {   // the step's time vector, blended from the table, and the picture rows
            Shm& a = buf("a", (size_t)ADA * 2, err);
            Shm& img = buf("img", (size_t)N * C * 2, err);
            if (!err->empty()) return false;
            const double pos = std::clamp(sd, 0.0, 1.0) * (LEVELS - 1);
            const int i0 = std::min((int)pos, LEVELS - 2);
            const float w = (float)(pos - i0);
            auto* av = (_Float16*)a.p;
            for (int k = 0; k < ADA; k++) av[k] = (_Float16)(time_[(size_t)i0 * ADA + k] * (1 - w) + time_[(size_t)(i0 + 1) * ADA + k] * w);
            auto* l = (_Float16*)img.p;
            for (size_t k = 0; k < at.size(); k++) l[k] = (_Float16)at[k];
        }
        std::vector<std::unique_ptr<QnnCtx>> ctxs(NB);
        std::vector<std::future<bool>> loads(NB);
        std::vector<std::string> errs(NB);
        auto keep = [kind, &pre](const std::string& g) { return g.size() > pre.size() && g.compare(0, pre.size(), pre) == 0 && g[pre.size()] == kind; };
        auto start = [&](int k) {
            loads[k] = std::async(std::launch::async, [&, k] {
                ctxs[k].reset(new QnnCtx());
                return ctxs[k]->load(paths[k], &errs[k], 0, nullptr, keep);
            });
        };
        int next = 0;
        for (; next < std::min(NB, ahead_); next++) start(next);
        bool ok = true;
        const std::string gname = pre + std::string(1, kind) + std::to_string(S) + "x" + std::to_string(S) + "_";
        for (int k = 0; k < NB && ok; k++) {
            double tw = nowMs();
            if (!loads[k].get()) { *err = errs[k]; ok = false; break; }
            r->msLoadWait += nowMs() - tw;
            if (next < NB) start(next++);
            QnnCtx::Graph* g = ctxs[k]->graph(gname + std::to_string(k));
            if (!g) { *err = paths[k] + " has no graph " + gname + std::to_string(k); ok = false; break; }
            for (int ps = 0; ps < NPASS && ok; ps++) {   // both passes through this block before the next one loads
                pass_ = ps ? "u" : "";
                if (!bindGraph(*ctxs[k], *g, k, err) || !fillLora(*g, k, err) || !ctxs[k]->exec(*g, err)) ok = false;
            }
            pass_.clear();
            if (ok && call == 0 && k == 0) {
                const Shm& s = bufs_["s1"];
                std::vector<float> x(s.bytes / 2);
                for (size_t q = 0; q < x.size(); q++) x[q] = (float)((const _Float16*)s.p)[q];
                dump("x0", x.data(), x.size());
            }
            ctxs[k].reset();
        }
        for (int k = 0; k < NB; k++) if (loads[k].valid()) loads[k].wait();
        if (!ok) return false;
        const auto* v = (const _Float16*)bufs_["v"].p;
        if (guided) samp::mixGuided(v, (const _Float16*)bufs_["vu"].p, guide.g, out);
        else for (size_t k = 0; k < out.size(); k++) out[k] = (float)v[k];
        if (call == 0) dump("v0", out.data(), out.size());
        LOGI("model run %d done (sigma %.4f)", call + 1, sd);
        return true;
    };
    {
        std::string e2;
        if (!samp::run(sampling.kind < 0 ? samp::EULER : sampling.kind, sig, z, hk, &e2)) {
            if (err->empty()) *err = e2;
            return false;
        }
    }
    dump("z", z.data(), z.size());
    r->msSteps = nowMs() - t0;
    dropPass();

    // ---- decode (tiny decoder, 768x768): the model's format back to Flux.2's latent
    t0 = nowMs();
    {
        QnnCtx c;
        if (!c.load(dir_ + "/fdec.bin", err)) return false;
        QnnCtx::Graph* g = c.graph("s768x768");
        if (!g) { *err = "no decoder graph s768x768"; return false; }
        if (!bindGraph(c, *g, -1, err)) return false;
        auto* lat = (_Float16*)bufs_["lat"].p;   // (128, 48, 48) from rows (N, 128)
        for (int p = 0; p < N; p++)
            for (int ch = 0; ch < C; ch++) lat[(size_t)ch * N + p] = (_Float16)((z[(size_t)p * C + ch] - shift_[ch]) / scale_[ch]);
        if (!c.exec(*g, err)) return false;
        auto* rgb = (const _Float16*)bufs_["rgb"].p;
        const size_t NP = (size_t)S * S;
        r->argb.resize(NP);
        auto u8 = [](float v) { return (uint32_t)std::lround(std::min(1.f, std::max(0.f, v)) * 255.f); };
        for (size_t p = 0; p < NP; p++)
            r->argb[p] = 0xFF000000u | (u8((float)rgb[p]) << 16) | (u8((float)rgb[NP + p]) << 8) | u8((float)rgb[2 * NP + p]);
    }
    r->msDecode = nowMs() - t0;
    LOGI("times ms: prompt %.0f encode %.0f steps %.0f (waiting for loads %.0f) decode %.0f", r->msText, r->msEncode,
         r->msSteps, r->msLoadWait, r->msDecode);
    release();
    return true;
}
