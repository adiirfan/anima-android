// Runs app/src/main/cpp/sampling.h on a made-up model and prints the result, for compare.py (ComfyUI's samplers).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../../app/src/main/cpp/sampling.h"

int main(int argc, char** argv) {
    const int kind = atoi(argv[1]);
    std::vector<double> sig;
    for (int i = 2; i < argc; i++) sig.push_back(atof(argv[i]));
    const int n = 64;
    std::vector<float> noise;   // noise.f32: the start noise, then one fresh n-block per call
    FILE* f = fopen("noise.f32", "rb");
    float t;
    while (fread(&t, 4, 1, f) == 1) noise.push_back(t);
    fclose(f);
    std::vector<float> x(noise.begin(), noise.begin() + n);
    for (auto& v : x) v *= (float)sig[0];
    size_t at = n;
    samp::Hooks h;
    h.eval = [](const std::vector<float>& x, double s, int, std::vector<float>& v) {
        for (size_t k = 0; k < x.size(); k++) v[k] = (float)(0.5 * x[k] - 0.3 * std::sin(3.0 * s + k) + 0.1 * x[k] * s);
        return true;
    };
    h.noise = [&](std::vector<float>& nz) { for (int k = 0; k < n; k++) nz[k] = noise[at++]; };
    h.erSdeFirst = samp::erSdeFirst(samp::shiftSigma(3.0, 1.0 - 1e-4));
    std::string err;
    if (!samp::run(kind, sig, x, h, &err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    fwrite(x.data(), 4, n, stdout);
}
