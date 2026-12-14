#include <jni.h>

#include <atomic>
#include <mutex>
#include <string>

#include "klein.h"
#include "npu_lora.h"
#include "krea.h"
#include "pipeline.h"
#include "qimg.h"
#include "fibo.h"
#include "moss.h"
#include "ideogram.h"
#include "wan.h"
#include "sampling.h"

namespace {
Pipeline g_pipe;
KleinPipeline g_klein;
KleinResult g_kleinLast;
KreaPipeline g_krea;      // Krea 2 Turbo (krea.h)
KreaResult g_kreaLast;
QwenImage* g_qimg = nullptr;   // created on first use (the class maps its word table in init)
QimgResult g_qimgLast;
Fibo* g_fibo = nullptr;        // Fibo 2.0 edit, created on first use
FiboResult g_fiboLast;
Moss* g_moss = nullptr;        // MOSS-Image, created on first use
MossResult g_mossLast;
Ideogram* g_ideogram = nullptr;   // Ideogram 4.6 dev, created on first use
IdeogramResult g_ideogramLast;
Wan* g_wan = nullptr;          // Wan 2.2 (clips), created on first use
WanResult g_wanLast;
std::mutex g_mu;
GenResult g_last;
std::string g_error;
std::atomic<bool> g_releaseLater{false};
samp::Guide g_guide;       // set by setGuidance() for the next picture, then back to none
samp::Choice g_sampling;   // set by setSampling() for the next picture, then back to the model's own  // asked to free memory while a picture was being made

std::string str(JNIEnv* env, jstring s) {
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string r(c);
    env->ReleaseStringUTFChars(s, c);
    return r;
}

std::vector<int32_t> ints(JNIEnv* env, jintArray a) {
    std::vector<int32_t> v(env->GetArrayLength(a));
    env->GetIntArrayRegion(a, 0, (jsize)v.size(), v.data());
    return v;
}
}  // namespace

// The sampling for the next picture only (taken by whichever generate runs next).
samp::Choice takeSampling() {
    samp::Choice c = std::move(g_sampling);
    g_sampling = samp::Choice();
    return c;
}

// The guidance for the next picture only (taken by whichever generate runs next).
samp::Guide takeGuide() {
    samp::Guide g = std::move(g_guide);
    g_guide = samp::Guide();
    return g;
}

extern "C" {

// Guidance for the next picture: [g] above 1 runs a second pass per step with the negative prompt, given as token ids
// ([ids]) or reader rows ([rows]) depending on the model (Anima: Qwen ids, T5 emphasis weights and T5 ids in [ids2]).
JNIEXPORT void JNICALL Java_com_anima_npu_Engine_setGuidance(JNIEnv* env, jobject, jfloat g, jintArray ids, jfloatArray rows,
                                                             jintArray ids2) {
    std::lock_guard<std::mutex> l(g_mu);
    g_guide = samp::Guide();
    g_guide.g = g;
    if (ids) g_guide.ids = ints(env, ids);
    if (ids2) g_guide.ids2 = ints(env, ids2);
    if (rows) {
        g_guide.rows.resize(env->GetArrayLength(rows));
        env->GetFloatArrayRegion(rows, 0, (jsize)g_guide.rows.size(), g_guide.rows.data());
    }
}

// sampler: -1 the model's own, else samp::Kind. sigmas: the noise levels of every step (no final 0), or null for the
// model's own. erFirst: ER-SDE's first level for this model.
JNIEXPORT void JNICALL Java_com_anima_npu_Engine_setSampling(JNIEnv* env, jobject, jint sampler, jdoubleArray sigmas, jdouble erFirst) {
    std::lock_guard<std::mutex> l(g_mu);
    g_sampling = samp::Choice();
    g_sampling.kind = sampler >= 0 && sampler < samp::KINDS ? sampler : samp::OWN;
    if (sigmas) {
        g_sampling.sig.resize(env->GetArrayLength(sigmas));
        env->GetDoubleArrayRegion(sigmas, 0, (jsize)g_sampling.sig.size(), g_sampling.sig.data());
    }
    g_sampling.erFirst = erFirst;
}

// LoRAs for Anima's next drawing on the neural unit: 8 direct buffers of fp16 (slots A and B of pieces 0..3, as
// Lora.packSlots lays them out), or null for none. The buffers are held (global refs) until that drawing is done.
static std::vector<jobject> g_loraRefs;
static void dropLoras(JNIEnv* env) { for (jobject o : g_loraRefs) env->DeleteGlobalRef(o); g_loraRefs.clear(); }
JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_setLoras(JNIEnv* env, jobject, jobjectArray bufs) {
    std::lock_guard<std::mutex> l(g_mu);
    dropLoras(env);
    if (!bufs) return nullptr;
    if (env->GetArrayLength(bufs) != 8) return env->NewStringUTF("LoRA slots: 8 buffers expected");
    for (jsize i = 0; i < 8; i++) {
        jobject b = env->GetObjectArrayElement(bufs, i);
        if (!b || !env->GetDirectBufferAddress(b)) { dropLoras(env); return env->NewStringUTF("LoRA slots: not a direct buffer"); }
        g_loraRefs.push_back(env->NewGlobalRef(b));
        env->DeleteLocalRef(b);
    }
    return nullptr;
}

// LoRAs for the next drawing of a model other than Anima on the neural unit (npu_lora.h): pieces[i]'s slots A and B
// are bufs[2i], bufs[2i+1], direct buffers of fp16. Null = none. Held until that drawing is done.
static std::vector<jobject> g_modelLoraRefs;
static void dropModelLoras(JNIEnv* env) {
    for (jobject o : g_modelLoraRefs) env->DeleteGlobalRef(o);
    g_modelLoraRefs.clear();
    g_npuLoras.clear();
}
JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_setModelLoras(JNIEnv* env, jobject, jintArray pieces, jobjectArray bufs) {
    std::lock_guard<std::mutex> l(g_mu);
    dropModelLoras(env);
    if (!pieces || !bufs) return nullptr;
    std::vector<int32_t> p = ints(env, pieces);
    if (env->GetArrayLength(bufs) != (jsize)(2 * p.size())) return env->NewStringUTF("LoRA slots: two buffers per piece expected");
    for (size_t i = 0; i < p.size(); i++) {
        NpuLoraSlots s;
        for (int h = 0; h < 2; h++) {
            jobject b = env->GetObjectArrayElement(bufs, (jsize)(2 * i + h));
            if (!b || !env->GetDirectBufferAddress(b)) { dropModelLoras(env); return env->NewStringUTF("LoRA slots: not a direct buffer"); }
            jobject g = env->NewGlobalRef(b);
            env->DeleteLocalRef(b);
            g_modelLoraRefs.push_back(g);
            auto* d = static_cast<const uint16_t*>(env->GetDirectBufferAddress(g));
            size_t n = (size_t)env->GetDirectBufferCapacity(g) / 2;
            if (h == 0) { s.a = d; s.na = n; } else { s.b = d; s.nb = n; }
        }
        g_npuLoras[p[i]] = s;
    }
    g_npuLoraGen++;
    return nullptr;
}

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_init(JNIEnv* env, jobject, jstring modelDir, jstring libDir) {
    std::lock_guard<std::mutex> l(g_mu);
    std::string err;
    if (!g_pipe.init(str(env, modelDir), str(env, libDir), &err)) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// Returns width*height ARGB pixels, or null (see lastError). progress.onStep(step, total) is called per step.
// guide: optional width*height ARGB guide picture (null = none).
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_generate(JNIEnv* env, jobject, jintArray qwen, jintArray t5,
                                                                jfloatArray t5Weights, jlong seed, jint steps,
                                                                jint width, jint height, jintArray guide,
                                                                jfloat guideStrength, jfloat guideEnd,
                                                                jfloatArray noise, jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    GenRequest req;
    req.qwenIds = ints(env, qwen);
    req.t5Ids = ints(env, t5);
    req.t5Weights.resize(env->GetArrayLength(t5Weights));
    env->GetFloatArrayRegion(t5Weights, 0, (jsize)req.t5Weights.size(), req.t5Weights.data());
    req.seed = (uint64_t)seed;
    req.steps = steps;
    req.width = width;
    req.height = height;
    if (guide) {
        std::vector<int32_t> g = ints(env, guide);
        req.guide.assign(g.begin(), g.end());
    }
    req.guideStrength = guideStrength;
    req.guideEnd = guideEnd;
    if (noise) {
        req.noise.resize(env->GetArrayLength(noise));
        env->GetFloatArrayRegion(noise, 0, (jsize)req.noise.size(), req.noise.data());
    }
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    if (g_qimg) g_qimg->release();   // one model on the neural unit at a time
    if (g_fibo) g_fibo->release();
    if (g_moss) g_moss->release();
    if (g_ideogram) g_ideogram->release();
    if (g_wan) g_wan->release();
    req.sampling = takeSampling();
    req.cfg = takeGuide();
    for (size_t i = 0; i < g_loraRefs.size(); i++) {
        GenRequest::Fp16 f{static_cast<const uint16_t*>(env->GetDirectBufferAddress(g_loraRefs[i])),
                           (size_t)env->GetDirectBufferCapacity(g_loraRefs[i]) / 2};
        (i % 2 == 0 ? req.loraA : req.loraB).push_back(f);
    }
    g_last = g_pipe.generate(req, [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropLoras(env);   // one drawing only
    g_error = g_last.error;
    if (g_releaseLater) { g_pipe.release(); g_releaseLater = false; }
    if (!g_error.empty()) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_last.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_last.argb.size(), reinterpret_cast<const jint*>(g_last.argb.data()));
    return out;
}

JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_upscale(JNIEnv* env, jobject, jintArray px, jint width, jint height) {
    std::lock_guard<std::mutex> l(g_mu);
    std::vector<int32_t> in = ints(env, px);
    std::vector<uint32_t> u(in.begin(), in.end());
    double ms = 0;
    std::vector<uint32_t> out = g_pipe.upscale(u, width, height, &g_error, &ms);
    if (out.empty()) return nullptr;
    g_error.clear();
    g_last.msDecode = ms;
    jintArray r = env->NewIntArray((jsize)out.size());
    env->SetIntArrayRegion(r, 0, (jsize)out.size(), reinterpret_cast<const jint*>(out.data()));
    return r;
}

// Picture sizes the installed model was built for ("WxH"), after init.
JNIEXPORT jobjectArray JNICALL Java_com_anima_npu_Engine_sizes(JNIEnv* env, jobject) {
    std::lock_guard<std::mutex> l(g_mu);
    const auto& s = g_pipe.sizes();
    jobjectArray r = env->NewObjectArray((jsize)s.size(), env->FindClass("java/lang/String"), nullptr);
    for (size_t i = 0; i < s.size(); i++) env->SetObjectArrayElement(r, (jsize)i, env->NewStringUTF(s[i].c_str()));
    return r;
}

JNIEXPORT jboolean JNICALL Java_com_anima_npu_Engine_canGuide(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> l(g_mu);
    return g_pipe.canGuide();
}

// [load ms, prompt ms, drawing ms, decode ms] of the last generate (decode = upscale time after upscale()).
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_lastTimes(JNIEnv* env, jobject) {
    double t[4] = {g_last.msLoad, g_last.msText, g_last.msDraw, g_last.msDecode};
    jdoubleArray r = env->NewDoubleArray(4);
    env->SetDoubleArrayRegion(r, 0, 4, t);
    return r;
}

JNIEXPORT jfloatArray JNICALL Java_com_anima_npu_Engine_lastLatent(JNIEnv* env, jobject) {
    jfloatArray r = env->NewFloatArray((jsize)g_last.latent.size());
    env->SetFloatArrayRegion(r, 0, (jsize)g_last.latent.size(), g_last.latent.data());
    return r;
}

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_lastError(JNIEnv* env, jobject) {
    return env->NewStringUTF(g_error.c_str());
}

JNIEXPORT void JNICALL Java_com_anima_npu_Engine_setLoadOptions(JNIEnv*, jobject, jint bits) {
    std::lock_guard<std::mutex> l(g_mu);
    g_loadOptions = bits;
}

JNIEXPORT void JNICALL Java_com_anima_npu_Engine_setMemoryMode(JNIEnv*, jobject, jint m) {
    std::lock_guard<std::mutex> l(g_mu);
    g_pipe.setMemoryMode(m);
}

// ---- FLUX.2 klein (klein.h): its own model folder, the same neural-unit backend ----

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_kleinInit(JNIEnv* env, jobject, jstring modelDir, jstring libDir) {
    std::lock_guard<std::mutex> l(g_mu);
    std::string err;
    if (!g_klein.init(str(env, modelDir), str(env, libDir), &err)) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// width*height ARGB pixels, or null (see lastError). edit: optional width*height ARGB picture to change.
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_kleinGenerate(JNIEnv* env, jobject, jintArray ids, jlong seed, jint steps,
                                                                     jint width, jint height, jintArray edit, jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    KleinRequest req;
    req.ids = ints(env, ids);
    req.seed = (uint64_t)seed;
    req.steps = steps;
    req.width = width;
    req.height = height;
    if (edit) {
        std::vector<int32_t> e = ints(env, edit);
        req.edit.assign(e.begin(), e.end());
    }
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    if (g_qimg) g_qimg->release();
    if (g_fibo) g_fibo->release();
    if (g_moss) g_moss->release();
    if (g_ideogram) g_ideogram->release();
    if (g_wan) g_wan->release();
    req.sampling = takeSampling();
    req.guide = takeGuide();
    g_kleinLast = g_klein.generate(req, [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropModelLoras(env);   // one drawing only
    g_error = g_kleinLast.error;
    if (g_releaseLater) { g_pipe.release(); g_klein.release(); if (g_qimg) g_qimg->release(); g_releaseLater = false; }
    if (!g_error.empty()) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_kleinLast.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_kleinLast.argb.size(), reinterpret_cast<const jint*>(g_kleinLast.argb.data()));
    return out;
}

// [load ms, prompt ms, drawing ms, decode ms] of the last Klein picture.
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_kleinTimes(JNIEnv* env, jobject) {
    double t[4] = {g_kleinLast.msLoad, g_kleinLast.msText, g_kleinLast.msDraw, g_kleinLast.msDecode};
    jdoubleArray r = env->NewDoubleArray(4);
    env->SetDoubleArrayRegion(r, 0, 4, t);
    return r;
}

JNIEXPORT void JNICALL Java_com_anima_npu_Engine_kleinSetMemoryMode(JNIEnv*, jobject, jint m) {
    std::lock_guard<std::mutex> l(g_mu);
    g_klein.setMemoryMode(m);
}

// ---- Krea 2 Turbo (krea.h): its own model folder, 768x768, 8 fixed steps ----

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_kreaInit(JNIEnv* env, jobject, jstring modelDir, jstring libDir) {
    std::lock_guard<std::mutex> l(g_mu);
    std::string err;
    if (!g_krea.init(str(env, modelDir), str(env, libDir), &err)) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// width*height ARGB pixels, or null (see lastError). ids: the whole Krea template (KreaTokens).
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_kreaGenerate(JNIEnv* env, jobject, jintArray ids, jlong seed,
                                                                    jint width, jint height, jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    KreaRequest req;
    req.ids = ints(env, ids);
    req.seed = (uint64_t)seed;
    req.width = width;
    req.height = height;
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    g_pipe.release();      // one model on the neural unit at a time
    g_klein.release();
    if (g_qimg) g_qimg->release();
    if (g_fibo) g_fibo->release();
    if (g_moss) g_moss->release();
    if (g_ideogram) g_ideogram->release();
    if (g_wan) g_wan->release();
    req.sampling = takeSampling();
    req.guide = takeGuide();
    g_kreaLast = g_krea.generate(req, [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropModelLoras(env);   // one drawing only
    g_error = g_kreaLast.error;
    if (g_releaseLater) { g_pipe.release(); g_krea.release(); g_releaseLater = false; }
    if (!g_error.empty()) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_kreaLast.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_kreaLast.argb.size(), reinterpret_cast<const jint*>(g_kreaLast.argb.data()));
    return out;
}

// [waiting for block files ms, prompt ms, drawing ms, decode ms] of the last Krea picture.
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_kreaTimes(JNIEnv* env, jobject) {
    double t[4] = {g_kreaLast.msWait, g_kreaLast.msText, g_kreaLast.msDraw, g_kreaLast.msDecode};
    jdoubleArray r = env->NewDoubleArray(4);
    env->SetDoubleArrayRegion(r, 0, 4, t);
    return r;
}

// ---- Qwen-Image 2.1 turbo (qimg.h): its own model folder, 768x768, optional picture to edit ----

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_qwenInit(JNIEnv* env, jobject, jstring modelDir, jstring libDir, jstring drawDir) {
    std::lock_guard<std::mutex> l(g_mu);
    // afresh every time: the app calls this again after a download, which may have switched Standard <-> Small
    delete g_qimg;
    g_qimg = new QwenImage();
    std::string err;
    if (!g_qimg->init(str(env, modelDir), str(env, libDir), &err, str(env, drawDir))) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// width*height ARGB pixels, or null (see lastError). edit: optional 768x768 ARGB picture to change (the ids then carry
// its 576 picture words). progress.onStep(i, 4) as drawing step i starts (0 while reading the prompt).
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_qwenGenerate(JNIEnv* env, jobject, jintArray ids, jlong seed,
                                                                    jint width, jint height, jintArray edit, jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    if (!g_qimg) { g_error = "Qwen-Image is not started"; return nullptr; }
    g_pipe.release();      // one model on the neural unit at a time
    g_klein.release();
    g_krea.release();
    if (g_fibo) g_fibo->release();
    if (g_moss) g_moss->release();
    if (g_ideogram) g_ideogram->release();
    if (g_wan) g_wan->release();
    std::vector<uint8_t> rgb;
    if (edit) {
        std::vector<int32_t> e = ints(env, edit);
        rgb.resize(e.size() * 3);
        for (size_t i = 0; i < e.size(); i++) {
            rgb[i * 3] = (uint8_t)(e[i] >> 16); rgb[i * 3 + 1] = (uint8_t)(e[i] >> 8); rgb[i * 3 + 2] = (uint8_t)e[i];
        }
    }
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    g_qimgLast = QimgResult();
    std::string err;
    g_qimg->sampling = takeSampling();
    g_qimg->guide = takeGuide();
    bool ok = g_qimg->generate(ints(env, ids), (uint64_t)seed, width, height, &g_qimgLast, &err,
                               rgb.empty() ? nullptr : rgb.data(), [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropModelLoras(env);   // one drawing only
    g_error = ok ? "" : err;
    if (g_releaseLater) { g_pipe.release(); g_klein.release(); g_qimg->release(); g_releaseLater = false; }
    if (!ok) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_qimgLast.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_qimgLast.argb.size(), reinterpret_cast<const jint*>(g_qimgLast.argb.data()));
    return out;
}

// [picture ms, prompt (reader) ms, drawing ms (prompt pass + steps), decode ms] of the last Qwen-Image picture.
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_qwenTimes(JNIEnv* env, jobject) {
    double t[4] = {g_qimgLast.msVision, g_qimgLast.msReader, g_qimgLast.msPrefix + g_qimgLast.msSteps, g_qimgLast.msDecode};
    jdoubleArray r = env->NewDoubleArray(4);
    env->SetDoubleArrayRegion(r, 0, 4, t);
    return r;
}

// Total time spent running graphs on the neural unit so far (ns); the usage monitor turns it into a busy share.
// No lock: it must not wait for a running picture.
JNIEXPORT jlong JNICALL Java_com_anima_npu_Engine_npuBusyNs(JNIEnv*, jobject) {
    return (jlong)g_npuBusyNs.load();
}

// Called from the screen thread when the app leaves the screen: never wait for a running picture.
JNIEXPORT void JNICALL Java_com_anima_npu_Engine_stopDrawing(JNIEnv*, jobject, jboolean on) {
    samp::stopFlag() = on;
}

JNIEXPORT void JNICALL Java_com_anima_npu_Engine_release(JNIEnv*, jobject) {
    std::unique_lock<std::mutex> l(g_mu, std::try_to_lock);
    if (!l.owns_lock()) { g_releaseLater = true; return; }
    g_pipe.release();
    g_klein.release();
    g_krea.release();
    if (g_qimg) g_qimg->release();
    if (g_fibo) g_fibo->release();
    if (g_moss) g_moss->release();
    if (g_ideogram) g_ideogram->release();
    if (g_wan) g_wan->release();
}

// ---- Fibo 2.0 edit-turbo (fibo.h): its own model folder, changes a 768x768 picture following an instruction ----

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_fiboInit(JNIEnv* env, jobject, jstring modelDir, jstring libDir) {
    std::lock_guard<std::mutex> l(g_mu);
    delete g_fibo;
    g_fibo = new Fibo();
    std::string err;
    if (!g_fibo->init(str(env, modelDir), str(env, libDir), &err)) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// 768x768 ARGB pixels, or null (see lastError). edit: the 768x768 ARGB picture to change (the ids carry its 576
// picture words). progress.onStep(i, 4) as drawing step i starts (0 while reading).
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_fiboGenerate(JNIEnv* env, jobject, jintArray ids, jlong seed,
                                                                    jintArray edit, jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    if (!g_fibo) { g_error = "Fibo is not started"; return nullptr; }
    g_pipe.release();      // one model on the neural unit at a time
    g_klein.release();
    g_krea.release();
    if (g_qimg) g_qimg->release();
    std::vector<int32_t> e = ints(env, edit);
    if (e.size() != 768u * 768u) { g_error = "Fibo edits 768x768 pictures only"; return nullptr; }
    std::vector<uint8_t> rgb(e.size() * 3);
    for (size_t i = 0; i < e.size(); i++) {
        rgb[i * 3] = (uint8_t)(e[i] >> 16); rgb[i * 3 + 1] = (uint8_t)(e[i] >> 8); rgb[i * 3 + 2] = (uint8_t)e[i];
    }
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    g_fiboLast = FiboResult();
    std::string err;
    g_fibo->sampling = takeSampling();
    g_fibo->guide = takeGuide();
    bool ok = g_fibo->generate(ints(env, ids), (uint64_t)seed, rgb.data(), &g_fiboLast, &err,
                               [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropModelLoras(env);   // one drawing only
    g_error = ok ? "" : err;
    if (g_releaseLater) { g_pipe.release(); g_klein.release(); if (g_qimg) g_qimg->release(); g_fibo->release(); g_releaseLater = false; }
    if (!ok) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_fiboLast.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_fiboLast.argb.size(), reinterpret_cast<const jint*>(g_fiboLast.argb.data()));
    return out;
}

// [picture ms, reader ms, drawing ms (prep + steps), decode ms] of the last Fibo edit.
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_fiboTimes(JNIEnv* env, jobject) {
    double t[4] = {g_fiboLast.msVision, g_fiboLast.msReader, g_fiboLast.msPrep + g_fiboLast.msSteps, g_fiboLast.msDecode};
    jdoubleArray r = env->NewDoubleArray(4);
    env->SetDoubleArrayRegion(r, 0, 4, t);
    return r;
}

// ---- MOSS-Image (moss.h): its own model folder; the prompt arrives already read by llama.cpp ----

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_mossInit(JNIEnv* env, jobject, jstring modelDir, jstring libDir) {
    std::lock_guard<std::mutex> l(g_mu);
    delete g_moss;
    g_moss = new Moss();
    std::string err;
    if (!g_moss->init(str(env, modelDir), str(env, libDir), &err)) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// 768x768 ARGB pixels, or null (see lastError). cond / unc: rows of 4096 numbers (the prompt and the negative or
// empty prompt as read by the reader; unc may be empty when guidance <= 1). progress.onStep(i, 25) as drawing step i starts (0 while preparing).
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_mossGenerate(JNIEnv* env, jobject, jfloatArray cond,
                                                                    jfloatArray unc, jlong seed, jfloat guidance,
                                                                    jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    if (!g_moss) { g_error = "MOSS is not started"; return nullptr; }
    g_pipe.release();      // one model on the neural unit at a time
    if (g_ideogram) g_ideogram->release();
    g_klein.release();
    g_krea.release();
    if (g_qimg) g_qimg->release();
    if (g_fibo) g_fibo->release();
    if (g_wan) g_wan->release();
    auto floats = [&](jfloatArray a) {
        std::vector<float> v(env->GetArrayLength(a));
        env->GetFloatArrayRegion(a, 0, (jsize)v.size(), v.data());
        return v;
    };
    std::vector<float> c = floats(cond), u = floats(unc);
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    g_mossLast = MossResult();
    std::string err;
    g_moss->sampling = takeSampling();
    bool ok = g_moss->generate(c.data(), (int)(c.size() / 4096), u.data(), (int)(u.size() / 4096), (float)guidance, (uint64_t)seed,
                               &g_mossLast, &err, [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropModelLoras(env);   // one drawing only
    g_error = ok ? "" : err;
    if (g_releaseLater) { g_pipe.release(); g_klein.release(); if (g_qimg) g_qimg->release(); g_moss->release(); g_releaseLater = false; }
    if (!ok) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_mossLast.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_mossLast.argb.size(), reinterpret_cast<const jint*>(g_mossLast.argb.data()));
    return out;
}

// ---- Ideogram 4.6 dev (ideogram.h): its own model folder; the prompt arrives already read by llama.cpp ----

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_ideogramInit(JNIEnv* env, jobject, jstring modelDir, jstring libDir) {
    std::lock_guard<std::mutex> l(g_mu);
    if (!g_ideogram) g_ideogram = new Ideogram();
    std::string err;
    if (!g_ideogram->init(str(env, modelDir), str(env, libDir), &err)) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// 768x768 ARGB pixels, or null (see lastError). feats: rows of 53248 numbers (the reader's 13 layers, interleaved);
// edit: the picture to change (768 * 768 ARGB) or null for a new picture. progress.onStep(i, 12) as step i starts.
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_ideogramGenerate(JNIEnv* env, jobject, jfloatArray feats,
                                                                        jintArray edit, jlong seed, jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    if (!g_ideogram) { g_error = "Ideogram is not started"; return nullptr; }
    g_pipe.release();      // one model on the neural unit at a time
    g_klein.release();
    g_krea.release();
    if (g_qimg) g_qimg->release();
    if (g_fibo) g_fibo->release();
    if (g_wan) g_wan->release();
    if (g_moss) g_moss->release();
    std::vector<float> f(env->GetArrayLength(feats));
    env->GetFloatArrayRegion(feats, 0, (jsize)f.size(), f.data());
    std::vector<uint8_t> rgb;
    if (edit) {
        std::vector<int32_t> e = ints(env, edit);
        if (e.size() != 768u * 768u) { g_error = "Ideogram edits 768x768 pictures only"; return nullptr; }
        rgb.resize(e.size() * 3);
        for (size_t i = 0; i < e.size(); i++) {
            rgb[i * 3] = (uint8_t)(e[i] >> 16); rgb[i * 3 + 1] = (uint8_t)(e[i] >> 8); rgb[i * 3 + 2] = (uint8_t)e[i];
        }
    }
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    g_ideogramLast = IdeogramResult();
    std::string err;
    g_ideogram->sampling = takeSampling();
    g_ideogram->guide = takeGuide();
    bool ok = g_ideogram->generate(f.data(), (int)(f.size() / 53248), edit ? rgb.data() : nullptr, (uint64_t)seed,
                                   &g_ideogramLast, &err, [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropModelLoras(env);   // one drawing only
    g_error = ok ? "" : err;
    if (g_releaseLater) { g_pipe.release(); g_klein.release(); if (g_qimg) g_qimg->release(); g_ideogram->release(); g_releaseLater = false; }
    if (!ok) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_ideogramLast.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_ideogramLast.argb.size(), reinterpret_cast<const jint*>(g_ideogramLast.argb.data()));
    return out;
}

// [prompt ms, picture-encode ms, drawing ms, decode ms, ms spent waiting for block files] of the last Ideogram picture.
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_ideogramTimes(JNIEnv* env, jobject) {
    double t[5] = {g_ideogramLast.msText, g_ideogramLast.msEncode, g_ideogramLast.msSteps, g_ideogramLast.msDecode, g_ideogramLast.msLoadWait};
    jdoubleArray r = env->NewDoubleArray(5);
    env->SetDoubleArrayRegion(r, 0, 5, t);
    return r;
}

// [prompt ms, drawing ms, decode ms, ms spent waiting for block files] of the last MOSS picture.
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_mossTimes(JNIEnv* env, jobject) {
    double t[4] = {g_mossLast.msText, g_mossLast.msSteps, g_mossLast.msDecode, g_mossLast.msLoadWait};
    jdoubleArray r = env->NewDoubleArray(4);
    env->SetDoubleArrayRegion(r, 0, 4, t);
    return r;
}

// ---- Wan 2.2 TI2V-5B Turbo (wan.h): a 17-frame clip from a picture; the prompt arrives already read by llama.cpp ----

JNIEXPORT jstring JNICALL Java_com_anima_npu_Engine_wanInit(JNIEnv* env, jobject, jstring modelDir, jstring libDir) {
    std::lock_guard<std::mutex> l(g_mu);
    delete g_wan;
    g_wan = new Wan();
    std::string err;
    if (!g_wan->init(str(env, modelDir), str(env, libDir), &err)) return env->NewStringUTF(err.c_str());
    return nullptr;
}

// frames * 768 * 768 ARGB pixels (frame after frame), or null (see lastError). rows: n x 4096 from the reader;
// rgb: the start picture, 768 x 768 x 3 bytes. progress.onStep(i, 8) as step i starts (0 preparing, 9 decoding).
JNIEXPORT jintArray JNICALL Java_com_anima_npu_Engine_wanGenerate(JNIEnv* env, jobject, jfloatArray rows, jbyteArray rgb,
                                                                   jlong seed, jobject progress) {
    std::lock_guard<std::mutex> l(g_mu);
    if (!g_wan) { g_error = "Wan is not started"; return nullptr; }
    g_pipe.release();      // one model on the neural unit at a time
    g_klein.release();
    g_krea.release();
    if (g_qimg) g_qimg->release();
    if (g_fibo) g_fibo->release();
    if (g_moss) g_moss->release();
    if (g_ideogram) g_ideogram->release();
    std::vector<float> r(env->GetArrayLength(rows));
    env->GetFloatArrayRegion(rows, 0, (jsize)r.size(), r.data());
    std::vector<uint8_t> px(env->GetArrayLength(rgb));
    env->GetByteArrayRegion(rgb, 0, (jsize)px.size(), reinterpret_cast<jbyte*>(px.data()));
    if (px.size() != 768u * 768u * 3u) { g_error = "the start picture must be 768x768"; return nullptr; }
    jmethodID onStep = env->GetMethodID(env->GetObjectClass(progress), "onStep", "(II)V");
    g_wanLast = WanResult();
    std::string err;
    g_wan->sampling = takeSampling();
    g_wan->guide = takeGuide();
    bool ok = g_wan->generate(r.data(), (int)(r.size() / 4096), px.data(), (uint64_t)seed, &g_wanLast, &err,
                              [&](int i, int n) { env->CallVoidMethod(progress, onStep, i, n); });
    dropModelLoras(env);   // one drawing only
    g_error = ok ? "" : err;
    if (g_releaseLater) { g_pipe.release(); g_klein.release(); if (g_qimg) g_qimg->release(); g_wan->release(); g_releaseLater = false; }
    if (!ok) return nullptr;
    jintArray out = env->NewIntArray((jsize)g_wanLast.argb.size());
    env->SetIntArrayRegion(out, 0, (jsize)g_wanLast.argb.size(), reinterpret_cast<const jint*>(g_wanLast.argb.data()));
    return out;
}

// [prepare ms, drawing ms, decode ms, ms waiting for block files] of the last clip.
JNIEXPORT jdoubleArray JNICALL Java_com_anima_npu_Engine_wanTimes(JNIEnv* env, jobject) {
    double t[4] = {g_wanLast.msPrep, g_wanLast.msSteps, g_wanLast.msDecode, g_wanLast.msLoadWait};
    jdoubleArray r = env->NewDoubleArray(4);
    env->SetDoubleArrayRegion(r, 0, 4, t);
    return r;
}

}  // extern "C"
