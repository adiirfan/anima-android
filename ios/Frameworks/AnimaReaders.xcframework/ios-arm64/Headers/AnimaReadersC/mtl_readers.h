#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// In-process prompt reader for all text-prompt models (llama.cpp Metal GPU or mmap CPU).
// Supported modes:
//   "klein"    -> writes <out_dir>/ctx.f32 (T x 3*n_embd)
//   "last"     -> writes <out_dir>/hidden.f32 (T x n_embd)
//   "qimg"     -> writes <out_dir>/hidden.f32 (T x n_embd, last layer without final norm)
//   "krea"     -> writes <out_dir>/ctx.f32 ((T - drop_rows) x 12*n_embd)
//   "ideogram" -> writes <out_dir>/ctx.f32 (T x 13*n_embd, interleaved)
//   "anima"    -> runs "last" + Anima's T5 adapter -> writes <out_dir>/ctx.f32 (256 x 1024)
// ids_or_txt_path: int32 token ids file, OR a ".txt" UTF-8 prompt file (tokenized via model vocab).
// use_gpu: 1 = Metal GPU offload (recommended when RAM allows), 0 = mmap CPU-only (low-RAM mode).
// Frees all llama.cpp / Metal model memory before returning. Returns 0 on success.
int anima_mtl_texttaps(const char *reader_gguf,
                       const char *ids_or_txt_path,
                       const char *out_dir,
                       int threads,
                       const char *mode,
                       int drop_rows,
                       const char *adapter_gguf,
                       const char *t5_ids_path,
                       const char *t5_weights_path,
                       int use_gpu,
                       char *err_buf, size_t err_cap);

// In-process Fibo 2.0 vision-language prompt reader (Qwen3-VL-4B + mmproj via mtmd).
// picture_rgb_path: raw 8-bit RGB image bytes (width x height x 3).
// Writes <out_dir>/ctx.f32 (T x 46080) and <out_dir>/info.txt ("T G h w").
// use_gpu: 1 = Metal GPU offload (including mtmd vision encoder), 0 = mmap CPU-only.
// Frees all llama.cpp / mtmd memory before returning. Returns 0 on success.
int anima_mtl_fibotaps(const char *reader_gguf,
                       const char *mmproj_gguf,
                       const char *picture_rgb_path,
                       int width, int height,
                       const char *instruction_file,
                       const char *out_dir,
                       int threads,
                       int use_gpu,
                       char *err_buf, size_t err_cap);

// ---- In-process streaming chat (Qwen3.5 ChatML & Ling-3.0-tiny Bailing V3) ----
typedef enum AnimaChatEventKind {
    ANIMA_CHAT_EVENT_THINKING = 1,
    ANIMA_CHAT_EVENT_TEXT = 2,
    ANIMA_CHAT_EVENT_TOOL_CALL = 3,  // text = tool name, aux = arguments JSON string
    ANIMA_CHAT_EVENT_DONE = 4,
} AnimaChatEventKind;

typedef void (*AnimaChatEventFn)(int kind, const char *text, const char *aux, void *user_data);
typedef int (*AnimaChatStopFn)(void *user_data);

// Loads a chat GGUF model (keeps KV context resident until anima_mtl_chat_unload()).
// Automatically falls back to CPU on iOS Simulator virtual GPUs. Returns 0 on success.
int anima_mtl_chat_load(const char *gguf_path,
                        int n_ctx,
                        int threads,
                        int use_gpu,
                        char *err_buf, size_t err_cap);

// Frees the loaded chat model and context completely.
void anima_mtl_chat_unload(void);

// Returns 1 if a chat model is currently loaded (optionally copying its path), else 0.
int anima_mtl_chat_is_loaded(char *path_out, size_t cap);

// Generates a single assistant turn from OpenAI-style messages_json / optional tools_json.
// Emits ANIMA_CHAT_EVENT_* events via on_event. Polls should_stop between tokens.
// Returns 0 on success (including clean stop), non-zero on error.
int anima_mtl_chat_complete(const char *messages_json,
                            const char *tools_json,
                            int enable_thinking,
                            float temp,
                            float top_p,
                            int top_k,
                            int max_tokens,
                            AnimaChatEventFn on_event,
                            AnimaChatStopFn should_stop,
                            void *user_data,
                            char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif
