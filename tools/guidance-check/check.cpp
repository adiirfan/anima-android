// Checks the guidance helpers in app/src/main/cpp/sampling.h. Build and run: g++ -std=c++17 -o /tmp/gc check.cpp && /tmp/gc
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include "../../app/src/main/cpp/sampling.h"

int main() {
    samp::Guide off;
    assert(!off.on());                      // a fresh Guide draws one pass
    samp::Guide g{2.f, {1, 2, 3}, {}};
    assert(g.on());
    samp::Guide one{1.f, {1, 2}, {}};
    assert(!one.on());                      // guidance 1 is off even with a negative prompt
    std::vector<float> c = {1.f, 2.f, -1.f}, u = {0.f, 1.f, 1.f};
    samp::mixGuided(c, u, 2.f);             // u + g (c - u)
    assert(c[0] == 2.f && c[1] == 3.f && c[2] == -3.f);
    std::vector<_Float16> ch = {(_Float16)1.f}, uh = {(_Float16)0.5f};
    std::vector<float> out(1);
    samp::mixGuided(ch.data(), uh.data(), 3.f, out);   // half-precision outputs straight from the chip
    assert(std::fabs(out[0] - 2.f) < 1e-6f);
    puts("guidance checks pass");
}
