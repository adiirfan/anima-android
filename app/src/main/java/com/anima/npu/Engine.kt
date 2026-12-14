package com.anima.npu

import java.io.File

fun interface Progress {
    fun onStep(step: Int, total: Int)
}

object Engine {
    init {
        System.loadLibrary("anima")
    }

    /** Files the app needs in its models folder (copied over the cable by push_models.sh). */
    val MODEL_FILES = listOf(
        "text.bin", "part0.bin", "part1.bin", "part2.bin", "part3.bin", "dec.bin", "xlsr.bin", "guide.bin",
        "qwen_embed_q8.raw", "t5_embed_f16.raw", "qwen_tokenizer.json", "t5_tokenizer.json",
    )

    fun missing(modelDir: File): List<String> = MODEL_FILES.filter { !File(modelDir, it).isFile }

    /** Opens the neural unit and maps the lookup tables; returns an error message or null. */
    external fun init(modelDir: String, libDir: String): String?

    /**
     * width*height ARGB pixels, or null (then see [lastError]). [guide]: optional width*height ARGB picture the
     * layout follows, for the first [guideEnd] of the steps at [guideStrength]. [noise] is only for the self-test.
     */
    /**
     * LoRAs for the next [generate] only: Lora.packNpu's 8 fp16 direct buffers (slots A and B of the 4 drawing
     * pieces), held until that drawing ends; null for none. Returns an error, or null.
     */
    external fun setLoras(slots: Array<java.nio.ByteBuffer>?): String?

    /** LoRAs for the next drawing of another model on the AI chip (Lora.packNpuLayout): [pieces] and two buffers
     *  per piece, or nulls for none. Kept for that one drawing. Returns an error, or null. */
    external fun setModelLoras(pieces: IntArray?, slots: Array<java.nio.ByteBuffer>?): String?

    external fun generate(
        qwenIds: IntArray, t5Ids: IntArray, t5Weights: FloatArray, seed: Long, steps: Int, width: Int, height: Int,
        guide: IntArray?, guideStrength: Float, guideEnd: Float, noise: FloatArray?, progress: Progress,
    ): IntArray?

    /** width x height -> 4x on the neural unit (XLSR, tiled), or null. */
    external fun upscale(pixels: IntArray, width: Int, height: Int): IntArray?

    /** Picture sizes ("WxH") the installed model was built for; call after [init]. */
    external fun sizes(): Array<String>

    /** True when the installed model can follow a guide picture. */
    external fun canGuide(): Boolean

    /** [loading ms, prompt ms, drawing ms, decode (or upscale) ms] of the last call. */
    external fun lastTimes(): DoubleArray
    external fun lastLatent(): FloatArray
    external fun lastError(): String

    /** 0 fastest (everything loaded), 1 normal, 2 low, 3 lowest memory (see Pipeline::setMemoryMode). */
    external fun setMemoryMode(mode: Int)

    /** Loading options (bits): 1 map the file, 2 init acceleration, 4 parallel weight copy. */
    external fun setLoadOptions(bits: Int)

    // ---- FLUX.2 klein (its own model folder, models/klein) ----

    /** Opens the Klein files (word table, sizes); returns an error message or null. */
    external fun kleinInit(modelDir: String, libDir: String): String?

    /** width*height ARGB pixels, or null (then see [lastError]). [edit]: optional width*height ARGB picture to change. */
    external fun kleinGenerate(ids: IntArray, seed: Long, steps: Int, width: Int, height: Int, edit: IntArray?, progress: Progress): IntArray?

    /** [loading ms, prompt ms, drawing ms, decode ms] of the last Klein picture. */
    external fun kleinTimes(): DoubleArray
    external fun kleinSetMemoryMode(mode: Int)

    // ---- Krea 2 Turbo (its own model folder, models/krea), 768x768, 8 fixed steps ----

    /** Opens the Krea files (word table, step table); returns an error message or null. */
    external fun kreaInit(modelDir: String, libDir: String): String?

    /** 768x768 ARGB pixels, or null (then see [lastError]). [ids]: the whole Krea template ([KreaTokens]). */
    external fun kreaGenerate(ids: IntArray, seed: Long, width: Int, height: Int, progress: Progress): IntArray?

    /** [waiting for block files ms, prompt ms, drawing ms, decode ms] of the last Krea picture. */
    external fun kreaTimes(): DoubleArray

    // ---- Qwen-Image 2.1 turbo (its own model folder, models/qwen), 768x768 ----

    /** Opens the Qwen-Image files (word table); returns an error message or null. */
    /** drawDir: folder of the drawing model files (sp<k>.bin) to use instead of modelDir's, e.g. Noct Q; "" = modelDir. */
    external fun qwenInit(modelDir: String, libDir: String, drawDir: String): String?

    /**
     * 768*768 ARGB pixels, or null (then see [lastError]). [edit]: optional 768*768 ARGB picture to change, with
     * [ids] from [QwenImageTokens.encode] (edit = true). progress(i, 4) as drawing step i starts, 0 while reading.
     */
    external fun qwenGenerate(ids: IntArray, seed: Long, width: Int, height: Int, edit: IntArray?, progress: Progress): IntArray?

    /** [picture ms (edits), prompt ms, drawing ms, decode ms] of the last Qwen-Image picture. */
    external fun qwenTimes(): DoubleArray

    // ---- Fibo 2.0 edit-turbo (models/qwen/fibo): changes a 768x768 picture following an instruction ----

    /** Opens the Fibo files (word table); returns an error message or null. */
    external fun fiboInit(modelDir: String, libDir: String): String?

    /** 768*768 ARGB pixels, or null (then see [lastError]). [ids] from [QwenImageTokens.encodeFibo]. */
    external fun fiboGenerate(ids: IntArray, seed: Long, edit: IntArray, progress: Progress): IntArray?

    /** [picture ms, reader ms, drawing ms, decode ms] of the last Fibo edit. */
    external fun fiboTimes(): DoubleArray

    // ---- MOSS-Image SFT (models/qwen/moss): draws 768x768 from a prompt read by [MossReader] ----

    /** Checks the MOSS files; returns an error message or null. */
    external fun mossInit(modelDir: String, libDir: String): String?

    /** 768*768 ARGB pixels, or null (then see [lastError]). [cond] / [unc]: rows of 4096 from [MossReader.read];
     *  [guidance] > 1 draws two passes per step (the prompt and [unc]), otherwise [unc] is not used. */
    external fun mossGenerate(cond: FloatArray, unc: FloatArray, seed: Long, guidance: Float, progress: Progress): IntArray?

    /** [prompt ms, drawing ms, decode ms, block-load wait ms] of the last MOSS picture. */
    external fun mossTimes(): DoubleArray

    // ---- Ideogram 4.6 dev (models/ideogram): 768x768 pictures and edits from a prompt read by [IdeogramReader] ----

    /** Checks the Ideogram files; returns an error message or null. */
    external fun ideogramInit(modelDir: String, libDir: String): String?

    /** 768*768 ARGB pixels, or null (then see [lastError]). [feats]: rows of 53248 from [IdeogramReader.read]; [edit]:
     *  the picture to change (768*768 ARGB), or null for a new picture. */
    external fun ideogramGenerate(feats: FloatArray, edit: IntArray?, seed: Long, progress: Progress): IntArray?

    /** [prompt ms, picture-encode ms, drawing ms, decode ms, block-load wait ms] of the last Ideogram picture. */
    external fun ideogramTimes(): DoubleArray

    // ---- Wan 2.2 TI2V-5B Turbo (models/wan): a 17-frame 768x768 clip from a picture, prompt read by [WanReader] ----

    /** Checks the Wan files; returns an error message or null. */
    external fun wanInit(modelDir: String, libDir: String): String?

    /** frames * 768 * 768 ARGB pixels, frame after frame, or null (then see [lastError]). [rows]: n x 4096 from
     *  [WanReader.read]; [rgb]: the start picture, 768 * 768 * 3 bytes. */
    external fun wanGenerate(rows: FloatArray, rgb: ByteArray, seed: Long, progress: Progress): IntArray?

    /** [prepare ms, drawing ms, decode ms, block-load wait ms] of the last clip. */
    external fun wanTimes(): DoubleArray

    /** Total time spent running graphs on the neural unit so far, in ns (for the usage monitor). */
    external fun npuBusyNs(): Long

    /** Frees every piece on the neural unit (called when the app goes to the background). */
    /**
     * The sampling for the next picture only, whichever model draws it: [sampler] -1 for the model's own, else an
     * index into [Sampling.SAMPLERS]; [sigmas] the noise levels of every step (no final 0), null for the model's
     * own; [erFirst] ER-SDE's first level for that model (Sampling.Plan).
     */
    external fun setSampling(sampler: Int, sigmas: DoubleArray?, erFirst: Double)

    /**
     * Guidance for the next AI-chip picture only: [g] above 1 draws each step twice, the second time with the negative
     * prompt as token ids ([ids]) or reader rows ([rows]), whichever that model reads. Anima: [ids] the Qwen ids,
     * [rows] the T5 emphasis weights, [ids2] the T5 ids.
     */
    external fun setGuidance(g: Float, ids: IntArray?, rows: FloatArray?, ids2: IntArray?)

    external fun release()

    /** On: the drawing in progress ends before its next step, with "stopped" (DrawStop). Off before each picture. */
    external fun stopDrawing(on: Boolean)
}
