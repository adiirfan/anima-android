#include "npu_lora.h"

#include <algorithm>
#include <vector>

std::map<int, NpuLoraSlots> g_npuLoras;
uint64_t g_npuLoraGen = 0;
#include <cstring>

// Zeroed LoRA slots of [n] values, for a LoRA graph drawing without a LoRA. One buffer per size; map nodes never move,
// so a pointer handed to a loaded graph stays valid.
static const uint16_t* zeroSlots(size_t n) {
    static std::map<size_t, std::vector<uint16_t>> zeros;
    auto& z = zeros[n];
    if (z.size() != n) z.assign(n, 0);
    return z.data();
}

bool npuLoraGraph(const std::string& file, const std::string& plain, const char* title, std::string* graph, std::string* err) {
    std::vector<std::string> names = QnnGraph::graphNames(file);
    if (!npuLorasSet()) {
        // a LoRA-only download (Klein since 2026-11-29: plain graphs beside their twins made every piece ~35% bigger)
        // has just the twins; they draw the plain picture with empty slots (npuLoraBind)
        bool hasPlain = std::find(names.begin(), names.end(), plain) != names.end();
        bool hasTwin = std::find(names.begin(), names.end(), "l" + plain) != names.end();
        *graph = !hasPlain && hasTwin ? "l" + plain : plain;
        return true;
    }
    if (std::find(names.begin(), names.end(), "l" + plain) == names.end()) {
        *err = std::string("This ") + title + " download has no room for LoRAs on the AI chip. Update " + title +
               " on the models page, or draw it on the graphics chip.";
        return false;
    }
    *graph = "l" + plain;
    return true;
}

bool npuLoraBind(QnnGraph& g, int k, std::string* err) {
    if (!g.hasInput("la")) return true;   // a plain graph
    if (!npuLorasSet()) {   // a LoRA graph without a LoRA (a LoRA-only download): empty slots draw the plain picture
        for (auto& i : g.inputs()) if (isLoraInput(i.name)) g.setFixedFp16(i.name, zeroSlots(i.count));
        return true;
    }
    auto it = g_npuLoras.find(k);
    if (it == g_npuLoras.end()) {
        g.setFixedFp16("la", nullptr); g.setFixedFp16("lb", nullptr);
        *err = "no LoRA slots for drawing piece " + std::to_string(k);
        return false;
    }
    for (auto& i : g.inputs()) {
        if (i.name != "la" && i.name != "lb") continue;
        bool a = i.name == "la";
        size_t n = a ? it->second.na : it->second.nb;
        if (i.count != n) { *err = "LoRA slots of piece " + std::to_string(k) + " have the wrong size"; return false; }
        g.setFixedFp16(i.name, a ? it->second.a : it->second.b);
    }
    return true;
}

bool npuLoraBindCtx(QnnCtx& c, QnnCtx::Graph& g, size_t i, int k, const std::function<Shm&(const std::string&, size_t, std::string*)>& buf,
                    std::map<std::string, uint64_t>* filled, std::string* err) {
    const std::string& name = g.inNames[i];
    auto it = g_npuLoras.find(k);
    if (it == g_npuLoras.end()) { *err = "no LoRA slots for drawing block " + std::to_string(k) + " (graph " + g.name + ")"; return false; }
    bool a = name == "la";
    const uint16_t* src = a ? it->second.a : it->second.b;
    size_t n = a ? it->second.na : it->second.nb;
    if (n * 2 != g.inBytes[i]) { *err = "LoRA slots of block " + std::to_string(k) + " have the wrong size"; return false; }
    const std::string key = name + "_" + std::to_string(k);
    Shm& s = buf(key, g.inBytes[i], err);
    if (!err->empty()) return false;
    auto f = filled->find(key);
    if (f == filled->end() || f->second != g_npuLoraGen) { memcpy(s.p, src, g.inBytes[i]); (*filled)[key] = g_npuLoraGen; }
    return c.bind(g, true, i, s, err);
}
