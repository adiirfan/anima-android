#pragma once

#include "sampling.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "gemma.h"   // QnnCtx, Shm

// Ideogram 4.6 dev on the neural unit: a 768x768 picture from a prompt, or an edit of a 768x768 picture, in 12 steps
// (no guidance). The prompt is read beforehand by llama.cpp (Qwen3-VL-8B, see IdeogramReader.kt): per word, 13 of its
// layers side by side (53248 numbers, interleaved: number h of layer k at h * 13 + k).
// Files in one folder:
//   txt.bin        graph "txt": the normed reader rows (256 slots) -> the model's prompt rows, once per picture
//   b0.bin..b33.bin  one drawing block each, two graphs sharing the weights: "p768x768_<k>" (a new picture: prompt +
//                  picture rows) and "e768x768_<k>" (an edit: prompt + 576 reference rows + picture rows)
//   fenc.bin       graph "enc": Flux.2's tiny encoder (the picture to edit -> latent rows), Fibo's file
//   fdec.bin       graph "s768x768": Flux.2's tiny decoder, MOSS's and Fibo's file
//   feat_norm.f32  the reader rows' norm weight (53248), time_table.f32 the step's time vector at sigma = k / 4000
//   (4001 x 512), latent.f32 the picture format (128 scales, 128 shifts), sigmas.txt the 12 noise levels and 0.
// Tensors live in shared memory named after the graph tensors; the block stream alternates between two buffers.
struct IdeogramResult {
    std::vector<uint32_t> argb;
    double msText = 0, msEncode = 0, msSteps = 0, msDecode = 0, msLoadWait = 0;
};

class Ideogram {
public:
    samp::Choice sampling;   // for the next generate(): sampler and noise levels (default: the model's own)
    samp::Guide guide;       // for the next generate(): above 1 a second pass per step with guide.rows (reader rows)
    ~Ideogram();
    bool init(const std::string& dir, const std::string& libDir, std::string* err);
    // feats: n rows of 53248 from the reader (the whole template, "<|im_start|>assistant\n" included); editRgb: the
    // picture to change, 768 * 768 * 3 bytes, or null for a new picture. progress(i, n): step i of n is starting
    // (0 while preparing).
    bool generate(const float* feats, int n, const uint8_t* editRgb, uint64_t seed, IdeogramResult* r, std::string* err,
                  const std::function<void(int, int)>& progress = nullptr);
    void release();   // frees the shared buffers

private:
    static constexpr int TS = 256, D = 4608, HD = 256, C = 128, FEAT = 53248, NB = 34, S = 768, ADA = 512;
    static constexpr int LEVELS = 4001, EDIT_DROP = 3, IMG_OFFSET = 65536;
    Shm& buf(const std::string& key, size_t bytes, std::string* err);
    // points every tensor of g at its buffer: block k's "x" / "x_out" at the stream buffers, the rest by name
    bool bindGraph(QnnCtx& c, QnnCtx::Graph& g, int block, std::string* err);
    // Before block [k] runs: its LoRA slots into the shared "la" / "lb" buffers, or empty slots when no LoRA is set.
    bool fillLora(const QnnCtx::Graph& g, int k, std::string* err);
    bool runFile(const std::string& file, const std::string& graph, std::string* err);
    void dump(const char* name, const float* v, size_t n) const;
    std::string dir_;
    int ahead_ = 2;   // block files loading ahead (IDEOGRAM_AHEAD)
    std::map<std::string, Shm> bufs_;
    std::vector<float> norm_, time_, scale_, shift_;
    bool ready_ = false;
    std::string pass_;         // "" the prompt's pass, "u" the negative prompt's: its own prompt-side buffers
    bool loraDirty_ = false;   // the shared LoRA buffers hold a LoRA (to be emptied before a drawing without one)
};
