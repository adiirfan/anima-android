// Tests for the shared step loop (app/src/main/cpp/sampling.h), on the computer:
//   g++ -std=c++17 -O1 -I app/src/main/cpp tools/sampling_test.cpp -o /tmp/sampling_test && /tmp/sampling_test
#include "sampling.h"
#include <cstdio>
#include <cstdlib>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
    const std::vector<double> sig = {1.0, 0.8, 0.6, 0.4, 0.2, 0.0};

    {   // a stop asked for during a step ends the drawing before the next model run, with "stopped"
        samp::stopFlag() = false;
        std::vector<float> x(4, 1.f);
        int calls = 0;
        samp::Hooks h;
        h.eval = [&](const std::vector<float>&, double, int call, std::vector<float>& v) {
            calls++;
            if (call == 1) samp::stopFlag() = true;
            v.assign(4, 0.f);
            return true;
        };
        std::string err;
        CHECK(!samp::run(samp::EULER, sig, x, h, &err));
        CHECK(calls == 2);
        CHECK(err == "stopped");
    }
    {   // without a stop every step runs
        samp::stopFlag() = false;
        std::vector<float> x(4, 1.f);
        int calls = 0;
        samp::Hooks h;
        h.eval = [&](const std::vector<float>&, double, int, std::vector<float>& v) { calls++; v.assign(4, 0.f); return true; };
        std::string err;
        CHECK(samp::run(samp::EULER, sig, x, h, &err));
        CHECK(calls == 5);
        CHECK(err.empty());
    }
    std::printf(fails ? "%d failed\n" : "all passed\n", fails);
    return fails ? 1 : 0;
}
