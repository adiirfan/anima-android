#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exception-safe status codes returned by anima_mtl_* APIs.
typedef enum AnimaMtlStatus {
    ANIMA_MTL_OK = 0,
    ANIMA_MTL_ERR_INVALID = 1,
    ANIMA_MTL_ERR_IO = 2,
    ANIMA_MTL_ERR_OOM = 3,
    ANIMA_MTL_ERR_METAL = 4,
    ANIMA_MTL_ERR_MODEL = 5,
    ANIMA_MTL_ERR_CANCELLED = 6,
    ANIMA_MTL_ERR_BG_DENIED = 7,
} AnimaMtlStatus;

// Progress callback invoked after each completed diffusion step when running with DRAW.
// step_idx: 0-based index of completed step; total_steps: total steps in schedule.
typedef void (*AnimaMtlProgressFn)(int step_idx, int total_steps,
                                   float sigma_from, float sigma_to,
                                   double step_ms, void *user_data);

// Cancellation callback polled between Metal command-buffer chunks and streaming segments.
// Return non-zero to cancel cleanly (in-flight GPU work drains and all buffers are freed).
typedef int (*AnimaMtlCancelFn)(void *user_data);

typedef struct AnimaMtlOptions {
    int loops;                   // benchmark loops (default 0 or 1)
    int width;                   // output pixel width (default 512)
    int height;                  // output pixel height (default 512)
    int draw_steps;              // >0 enables full DRAW loop; 0 runs single-step check
    const char *cen_path;        // optional .cen mean/bias file (e.g. anima_q8.cen)
    const char *lora_path;       // optional ULORA01 file
    const char *sampler;         // optional: euler, euler_ancestral, dpmpp_2m, heun, lcm, er_sde
    float er_first;              // >0 overrides ER-SDE first level
    int seed;                    // RNG seed for stochastic samplers (default 42)
    float guidance;              // >1.0 enables CFG when negative prompt present (default 1.0)
    int slg_block;               // >=0 enables skip-layer guidance block (default -1 off)
    float slg_end;               // noise level threshold for SLG (default 0.0)
    int stream;                  // -1 auto, 0 force resident, 1 force 2-slot streaming
    int chunk_size;              // >0 overrides Metal command-buffer chunk size (default 48)
    AnimaMtlProgressFn on_progress;
    AnimaMtlCancelFn should_cancel;
    void *user_data;
} AnimaMtlOptions;

// Initializes options to safe defaults.
void anima_mtl_options_init(AnimaMtlOptions *opts);

// Probes the default Metal GPU. Returns ANIMA_MTL_OK on success.
int anima_mtl_probe(char *device_name, size_t cap, uint64_t *rec_working_set_bytes);

// Returns 1 if the compiled Metal library is using Metal 4 MPP Neural Accelerators, else 0.
// Call after anima_mtl_probe() or any run.
int anima_mtl_has_neural_accel(void);

// Runs a short (~0.5 s) microbenchmark of gemm_q8, gemm_q4, and gemm_hc at 1024x2048x8192.
// Writes throughput in TFLOPS and whether Metal 4 MPP was active (*used_m4 = 0/1).
int anima_mtl_quick_bench(double *q8_tflops, double *q4_tflops, double *hc_tflops,
                          int *used_m4, char *err_buf, size_t err_cap);

// Last-run streaming fill time (seconds) and GPU wait-stall count.
double anima_mtl_last_fill_sec(void);
size_t anima_mtl_last_stalls(void);

// Thread-safe, exception-safe entry point supporting all 10 models:
// anima, klein, moss, wan, qwen, fibo, krea, ideogram, tae, vaeenc.
// Returns AnimaMtlStatus; never calls abort()/exit(). Writes message into err_buf on failure.
int anima_mtl_run_ex(const char *gguf_path, const char *work_dir,
                     const AnimaMtlOptions *opts,
                     char *err_buf, size_t err_cap);

// Legacy convenience wrapper (passes NULL opts so existing environment variables still apply).
int anima_mtl_run(const char *gguf_path, const char *work_dir, int loops, int width, int height);

// Frees all cached GPU weight/scratch buffers and closes any mapped GGUF file.
void anima_mtl_reset(void);

// Returns the last-run peak Metal GPU allocation bytes tracked by mtlops (debug/telemetry).
uint64_t anima_mtl_last_chip_bytes(void);

#ifdef __cplusplus
}
#endif
