#pragma once

#include <cstdint>
#include <map>
#include <string>

#include "qnn_runner.h"
#include "gemma.h"   // QnnCtx, Shm

#include <functional>

// LoRAs for the next drawing of a model other than Anima on the neural unit (Anima keeps its own, Pipeline).
// The app packs them as lora_slots.json (version 2) lays them out: per drawing piece, by the number in its file name
// (part0.bin -> 0, b12.bin -> 12, sp3.bin -> 3), the slots A ("la", rows x rank) and B ("lb", rank x cols) in fp16.
// The pieces' LoRA graphs are their plain graphs' twins named "l" + the plain name, holding the same weights.
struct NpuLoraSlots { const uint16_t* a = nullptr; size_t na = 0; const uint16_t* b = nullptr; size_t nb = 0; };
extern std::map<int, NpuLoraSlots> g_npuLoras;   // empty = no LoRA
extern uint64_t g_npuLoraGen;                      // +1 at every hand-over: shared copies of older slots are stale

inline bool npuLorasSet() { return !g_npuLoras.empty(); }

// The graph to load from [file] for plain graph [plain]: "l" + plain when LoRAs are set. False (err says what to do)
// when the file has no such graph, i.e. a download from before LoRAs on the AI chip.
bool npuLoraGraph(const std::string& file, const std::string& plain, const char* title, std::string* graph, std::string* err);

// Hands piece [k]'s slots to its loaded graph (inputs "la", "lb", fed in place on every run). A LoRA graph with no
// slots for it, or slots of another size, is an error. Without LoRAs it clears what an earlier drawing set.
bool npuLoraBind(QnnGraph& g, int k, std::string* err);

// For the engines that keep every input in shared memory (QnnCtx: Qwen, Fibo, MOSS): input [i] of graph [g] is a LoRA
// slot ("la" / "lb") of drawing piece [k]. It gets its own shared buffer per piece from [buf] ("la_12"), filled from
// that piece's slots when they changed, and is bound. False with err set when the piece has no slots or they have
// another size.
bool npuLoraBindCtx(QnnCtx& c, QnnCtx::Graph& g, size_t i, int k, const std::function<Shm&(const std::string&, size_t, std::string*)>& buf,
                    std::map<std::string, uint64_t>* filled, std::string* err);
// A graph is the LoRA kind ("l" + a plain name) exactly when LoRAs are set: the other kind is never run nor bound.
inline bool loraKindWanted(const std::string& g) { return !g.empty() && (g[0] == 'l') == npuLorasSet(); }
inline bool isLoraInput(const std::string& n) { return n == "la" || n == "lb"; }
