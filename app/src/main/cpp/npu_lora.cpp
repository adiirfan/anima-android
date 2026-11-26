#include "npu_lora.h"

#include <algorithm>
#include <vector>

std::map<int, NpuLoraSlots> g_npuLoras;

bool npuLoraGraph(const std::string& file, const std::string& plain, const char* title, std::string* graph, std::string* err) {
    if (!npuLorasSet()) { *graph = plain; return true; }
    std::vector<std::string> names = QnnGraph::graphNames(file);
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
