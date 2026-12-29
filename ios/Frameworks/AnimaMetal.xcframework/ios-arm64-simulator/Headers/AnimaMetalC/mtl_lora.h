#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AnimaMtlLoraInfo {
    char model[32];
    int rank;
    int used_layers;
    int skipped_layers;
    uint64_t gpu_bytes;
} AnimaMtlLoraInfo;

// Inspects a .safetensors LoRA file without converting weights.
// Detects the target model, max rank, used/skipped layer counts, and estimated GPU bytes.
// Cleanly rejects unsupported adapter types (LoKr, LoHa, DoRA, OFT, LoCon, full-weight diffs).
// Returns AnimaMtlStatus (0 = ANIMA_MTL_OK). Never calls abort()/exit().
int anima_mtl_inspect_lora(const char *safetensors_path,
                           AnimaMtlLoraInfo *out_info,
                           char *err_buf, size_t err_cap);

// Converts one or more .safetensors LoRA files (stacked along rank) into ULORA01 format
// for any supported model: anima, klein, wan, qwen, krea, fibo, moss.
// Pass NULL or "" for model_hint to auto-detect from the first active LoRA.
// If gpu_limit_bytes > 0, rejects sets whose estimated GPU memory exceeds the limit.
// Returns AnimaMtlStatus (0 = ANIMA_MTL_OK). Never calls abort()/exit().
int anima_mtl_pack_loras(const char *const *safetensors_paths,
                         const float *strengths,
                         int count,
                         const char *out_ulora_path,
                         const char *model_hint,
                         uint64_t gpu_limit_bytes,
                         char *detected_model, size_t model_cap,
                         char *err_buf, size_t err_cap);

// Single-LoRA convenience wrapper around anima_mtl_pack_loras.
int anima_mtl_pack_lora(const char *safetensors_path,
                        const char *out_ulora_path,
                        const char *model_hint,
                        float strength,
                        char *detected_model, size_t model_cap,
                        char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
