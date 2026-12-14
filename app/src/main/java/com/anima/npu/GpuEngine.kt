package com.anima.npu

import android.content.Context
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Drawing on the graphics chip instead of the AI chip: the app's own engine (built from ~/ugpu as libugpu.so, a
 * program like libllama-server.so), standard OpenCL only, so it can run on phones without a Snapdragon AI chip.
 * Slower than the AI chip (MOSS on the Fold: ~25 s a step against ~9 s). Each run is its own process: a problem
 * there ends that run, not the app, and all its memory is free again afterwards.
 *
 * MOSS: the reader's rows go in, the engine draws with the 8-step weights (moss_q8.gguf, streamed one block at a
 * time because it is bigger than the phone's free memory), then the small Flux 2 decoder (tae_f2.gguf) makes the
 * picture. Weights live in models/moss/gpu/.
 */
object GpuEngine {
    private const val LIB = "libugpu.so"
    private const val TAG = "ugpu"

    /** MOSS's graphics-chip build: models/moss/gpu (the models page downloads it there, next to the AI-chip build). */
    fun weightsDir(ctx: Context): File = ModelStore.MOSS.gpu!!.modelDir(ctx)
    private fun program(ctx: Context) = File(ctx.applicationInfo.nativeLibraryDir, LIB)

    /** The engine program and MOSS's graphics-chip weights are both on the phone. */
    fun mossReady(ctx: Context) = program(ctx).isFile &&
        File(weightsDir(ctx), "moss_q8.gguf").isFile && File(weightsDir(ctx), "tae_f2.gguf").isFile

    /** MOSS Base's graphics-chip download: the same engine as MOSS-Image, its own drawing file, schedule and guide.txt. */
    fun mossBaseDir(ctx: Context): File = ModelStore.MOSS_BASE.gpu!!.modelDir(ctx)
    fun mossBaseReady(ctx: Context) = program(ctx).isFile &&
        File(mossBaseDir(ctx), "moss_q8.gguf").isFile && File(mossBaseDir(ctx), "tae_f2.gguf").isFile
    fun useForMossBase(ctx: Context) = ModelStore.MOSS_BASE.runsOnGpu(ctx) && mossBaseReady(ctx)

    /** A download's guide.txt ("slg <block> <noise level>") as the engine's skip-layer switch; nothing without one. */
    internal fun slgEnv(guide: String?): Map<String, String> {
        val p = guide?.trim()?.split(Regex("\\s+")) ?: return emptyMap()
        if (p.size != 3 || p[0] != "slg" || p[1].toIntOrNull() == null || p[2].toFloatOrNull() == null) return emptyMap()
        return mapOf("SLG" to "${p[1]} ${p[2]}")
    }

    /** Draw MOSS on the graphics chip: picked on the models page, or the phone has no AI chip the app supports. */
    fun useForMoss(ctx: Context) = ModelStore.MOSS.runsOnGpu(ctx) && mossReady(ctx)

    /** The engine's code for the chip, copied from the app's assets next to the work folders (it is read at start). */
    private fun home(ctx: Context): File {
        val d = File(ctx.filesDir, "ugpu").apply { mkdirs() }
        for (n in listOf("kernels.cl", "tae.cl")) {
            val bytes = ctx.assets.open("ugpu/$n").use { it.readBytes() }
            val f = File(d, n)
            if (!f.isFile || f.length() != bytes.size.toLong() || !f.readBytes().contentEquals(bytes)) {
                f.writeBytes(bytes)
                File(d, "kcache").deleteRecursively()   // programs built from the old code are never used again
            }
        }
        File(d, "kcache").mkdirs()
        return d
    }

    /**
     * Reading a model's blocks from storage as they are needed keeps the graphics chip's memory small whatever the
     * model's size, for a slower step: every block is copied to the chip again each step. Models that only fit that
     * way always do it; Klein and Anima do it on phones with less than [gb] GB of memory and stay loaded on bigger ones.
     */
    private fun streamBelow(ctx: Context, gb: Int): Map<String, String> =
        if (lowMemory(ctx, gb)) mapOf("STREAM" to "1") else emptyMap()

    // ---- which graphics engine: OpenCL (libugpu.so, every model) or Vulkan (libvkugpu.so, the models it knows) ----
    /** 0 automatic, 1 OpenCL, 2 Vulkan (Settings > Graphics engine). */
    fun engineChoice(ctx: Context): Int = ctx.getSharedPreferences("anima", Context.MODE_PRIVATE).getInt("graphicsEngine", 0)
    fun setEngineChoice(ctx: Context, v: Int) = ctx.getSharedPreferences("anima", Context.MODE_PRIVATE).edit().putInt("graphicsEngine", v).apply()
    private const val VKLIB = "libvkugpu.so"
    /** How many drawings Vulkan gave up on and OpenCL drew instead since the app started, and why the last did (for the release check). */
    @Volatile var vulkanFallbacks = 0
    @Volatile var lastFallback: String? = null
    /** The models the Vulkan engine can draw, for the Settings text. */
    const val VULKAN_MODELS = "Anima, Klein, Krea, Qwen-Image, Fibo, MOSS and Wan"
    /**
     * Vulkan draws when picked, or automatically on the chip it was checked on: the Snapdragon 8 Elite Gen 5's
     * graphics chip has a block for 8-bit matrix maths that only Vulkan reaches (about 1.5x faster per step with a
     * model file in 256-input scale blocks; with the older 64-input files it is no faster, and the engine declines).
     * It reads the big models (Qwen, Fibo, Wan, MOSS, Klein, Krea) from storage block by block, so they pass 0; Anima stays
     * whole in memory, so automatic leaves phones under [minGb] on OpenCL for it.
     */
    private fun vulkanAllowed(ctx: Context, minGb: Int): Boolean {
        if (!File(ctx.applicationInfo.nativeLibraryDir, VKLIB).isFile) return false
        return when (engineChoice(ctx)) {
            1 -> false
            2 -> true
            else -> Chip.kind == Chip.Kind.ELITE_GEN5 && !lowMemory(ctx, minGb)
        }
    }

    /**
     * One drawing run: Vulkan when allowed ([env] only), else, or when it declines (automatic: exit 3) or fails, OpenCL
     * with [env] + [clEnv]. [restart] is called before an OpenCL run that follows a Vulkan attempt.
     */
    private fun draw(ctx: Context, args: List<String>, env: Map<String, String>, clEnv: Map<String, String>, minGb: Int,
                     restart: () -> Unit, line: (String) -> Unit) {
        if (vulkanAllowed(ctx, minGb)) {
            val auto = if (engineChoice(ctx) == 0) mapOf("VKAUTO" to "1") else emptyMap()
            try {
                runProgram(ctx, VKLIB, args, env + auto, line)
                return
            } catch (e: Exception) {   // skipped, or a driver that refuses or loses the chip mid-picture: OpenCL draws it
                Log.w(TAG, "Vulkan engine not used, drawing with OpenCL: ${e.message}")
                lastFallback = e.message; vulkanFallbacks++
                restart()
            }
        }
        run(ctx, args, env + clEnv, line)
    }

    fun lowMemory(ctx: Context, gb: Int): Boolean {
        val mi = android.app.ActivityManager.MemoryInfo()
        (ctx.getSystemService(Context.ACTIVITY_SERVICE) as android.app.ActivityManager).getMemoryInfo(mi)
        return mi.totalMem < gb * 1024L * 1024 * 1024
    }

    /** Deletes a finished job's work folder, unless files/keep-work exists (debug: create it with run-as to keep the
     *  engine's inputs for testing by hand; the next job of the same model still replaces it). */
    private fun cleanUp(ctx: Context, work: File) {
        if (!File(ctx.filesDir, "keep-work").exists()) work.deleteRecursively()
    }

    /** Runs the engine once; [line] sees every line it prints. Throws with its last lines when it fails. */
    private fun run(ctx: Context, args: List<String>, env: Map<String, String>, line: (String) -> Unit = {}) =
        // the engine's third argument is how many extra timed repeats to run after the real one (default 1, for
        // benchmarks): the app never wants them, and for the decoders and encoders a repeat doubled their time
        runProgram(ctx, LIB, if (args.size == 2) args + "0" else args, env, line)

    /** Runs [lib] (a program in the app's library folder) once, in the engine's folder. */
    internal fun runProgram(ctx: Context, lib: String, args: List<String>, env: Map<String, String>, line: (String) -> Unit = {}) {
        val home = home(ctx)
        val libs = ctx.applicationInfo.nativeLibraryDir
        val pb = ProcessBuilder(listOf(File(libs, lib).absolutePath) + args).directory(home).redirectErrorStream(true)
        NativeLibs.apply(ctx, pb.environment())
        pb.environment()["KCACHE"] = File(home, "kcache").absolutePath   // built chip programs kept between runs
        // the prompt readers on phones with less than 14 GB: no private copy of the reader's weights (4 to 5 GB for
        // the big readers), they are used straight from the file instead; slower on a long prompt
        if (lowMemory(ctx, 14)) pb.environment()["READER_NOCOPY"] = "1"
        pb.environment().putAll(env)
        DrawStop.check()
        val proc = pb.start()
        DrawStop.watch(proc)
        val last = ArrayDeque<String>()
        try {
            proc.inputStream.bufferedReader().forEachLine { l ->
                if (l.isBlank()) return@forEachLine
                Log.i(TAG, l.take(300))
                last.addLast(l.take(200)); if (last.size > 4) last.removeFirst()
                line(l)
            }
            val code = proc.waitFor()
            DrawStop.check()   // ended by the Stop button
            if (code != 0) error("$lib stopped (code $code): ${last.joinToString(" | ")}")
        } finally {
            DrawStop.watch(null)
            if (proc.isAlive) proc.destroy()
        }
    }

    private fun writeF32(f: File, a: FloatArray) {
        val b = ByteBuffer.allocate(a.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        b.asFloatBuffer().put(a)
        f.writeBytes(b.array())
    }

    internal fun readF32(f: File): FloatArray {
        val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(b.remaining()).also { b.get(it) }
    }

    /** The engine's guidance switch: above 1, every step also runs the negative prompt (nctx.f32) and mixes the two. */
    internal fun guidanceEnv(g: Float): Map<String, String> = if (g > 1f) mapOf("GUIDANCE" to "$g") else emptyMap()

    /** Guidance above 1: [read] runs the prompt reader on the negative prompt into a folder of its own; the ctx.f32 it
     *  writes becomes the engine's nctx.f32 (the negative prompt's rows). */
    private fun readNegative(work: File, read: (File) -> Unit): File {
        val nd = File(work, "neg").apply { mkdirs() }
        read(nd)
        val n = File(work, "nctx.f32")
        if (!File(nd, "ctx.f32").renameTo(n)) error("the negative prompt's reader gave no rows")
        return n
    }

    /** 768 x 768 ARGB pixels. [cond]: the reader's rows (rows x 4096); with guidance [g] above 1, [unc] is the negative
     *  prompt's. [wdir]: MOSS-Image's download, or MOSS Base's (mossBaseDir). Progress counts the steps. */
    fun mossGenerate(ctx: Context, cond: FloatArray, seed: Long, plan: Sampling.Plan, progress: Progress,
                     loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f, unc: FloatArray? = null,
                     wdir: File = weightsDir(ctx)): IntArray {
        val S = 768; val h = S / 16; val w = S / 16; val C = 128; val ctxW = 4096
        val sigmas = File(wdir, "sigmas.txt").takeIf { it.isFile }?.readText()
            ?.split(Regex("\\s+"))?.mapNotNull { it.toFloatOrNull() }?.filter { it > 0f && it <= 1f }
            ?.takeIf { it.isNotEmpty() } ?: listOf(1.0f, 0.968f, 0.926f, 0.871f, 0.791f, 0.671f, 0.463f, 0.024f)
        val nc = cond.size / ctxW
        val work = File(ctx.cacheDir, "ugpu_moss").apply { deleteRecursively(); mkdirs() }
        File(work, "info.txt").writeText("$nc $S $S\n")
        writeF32(File(work, "ctx.f32"), cond)
        val guided = g > 1f && unc != null
        if (guided) writeF32(File(work, "nctx.f32"), unc!!)
        val rnd = java.util.Random(seed)
        writeF32(File(work, "noise.f32"), FloatArray(h * w * C) { rnd.nextGaussian().toFloat() })
        val sg = levels(plan, sigmas.toFloatArray(), false)
        writeF32(File(work, "sigmas.f32"), sg)
        val total = sg.size
        progress.onStep(0, total)
        val home = home(ctx)
        val step = Regex("^draw step (\\d+):")
        draw(ctx, listOf(File(wdir, "moss_q8.gguf").absolutePath, work.absolutePath), mapOf("DRAW" to "1") + samplerEnv(plan) +
            Loras.engineEnv("moss", loras, work) + guidanceEnv(if (guided) g else 1f) +
                (if (guided) slgEnv(File(wdir, "guide.txt").takeIf { it.isFile }?.readText()) else emptyMap()),
            mapOf("STREAM" to "1", "TUNEFILE" to File(home, "moss.tune").absolutePath), 0, { progress.onStep(0, total) }) { l ->
            step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, total) }
        }
        val out = decodeFlux2(ctx, File(work, "draw.f32"), h, w, wdir)
        cleanUp(ctx, work)
        return out
    }

    /** The drawing's latent (h x w rows of 128: each 2 x 2 patch packed into 4 channels) -> ARGB pixels, through the
     *  small Flux 2 decoder. Unpacks (y, x, c32, i, j) -> (2y + i, 2x + j, c32) as ComfyUI's DecoderFlux2. */
    private fun decodeFlux2(ctx: Context, drawn: File, h: Int, w: Int, wdir: File): IntArray {
        val C = 128
        val z = readF32(drawn)
        if (z.size != h * w * C) error("graphics-chip engine gave ${z.size} numbers, not ${h * w * C}")
        val lat = FloatArray(z.size)
        for (y in 0 until h) for (x in 0 until w) for (c in 0 until 32) for (i in 0 until 2) for (j in 0 until 2)
            lat[((2 * y + i) * (2 * w) + 2 * x + j) * 32 + c] = z[((y * w + x) * 32 + c) * 4 + i * 2 + j]
        val dec = File(drawn.parentFile, "dec").apply { deleteRecursively(); mkdirs() }
        writeF32(File(dec, "lat.f32"), lat)
        File(dec, "info.txt").writeText("${2 * h} ${2 * w}\n")
        run(ctx, listOf(File(wdir, "tae_f2.gguf").absolutePath, dec.absolutePath),
            mapOf("TUNEFILE" to File(home(ctx), "tae_f2.tune").absolutePath))
        val rgb = readF32(File(dec, "gpu_rgb.f32"))
        val H = h * 16; val W = w * 16
        if (rgb.size != H * W * 3) error("picture decoder gave ${rgb.size} numbers, not ${H * W * 3}")
        fun px(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
        return IntArray(H * W) { k ->
            (0xFF shl 24) or (px(rgb[3 * k]) shl 16) or (px(rgb[3 * k + 1]) shl 8) or px(rgb[3 * k + 2])
        }
    }

    /** The small encoder's (2h, 2w, 32) as the engines' rows of 128: channel c * 4 + i * 2 + j from cell (i, j). */
    internal fun packFlux2(e: FloatArray, h: Int, w: Int): FloatArray {
        val ref = FloatArray(h * w * 128)
        for (y in 0 until h) for (x in 0 until w) for (c in 0 until 32) for (i in 0 until 2) for (j in 0 until 2)
            ref[((y * w + x) * 32 + c) * 4 + i * 2 + j] = e[((2 * y + i) * (2 * w) + 2 * x + j) * 32 + c]
        return ref
    }

    /** Ideogram's latent rows (128 per row) as Flux.2's: (z - shift) / scale per channel; [table] = latent.f32, 128
     *  scales then 128 shifts (Ideogram = Flux.2 * scale + shift). */
    internal fun ideogramToFlux2(z: FloatArray, table: FloatArray) = FloatArray(z.size) { i -> val k = i % 128; (z[i] - table[128 + k]) / table[k] }

    /** Flux.2 latent rows as Ideogram's (the encoder's output for an edit). */
    internal fun flux2ToIdeogram(z: FloatArray, table: FloatArray) = FloatArray(z.size) { i -> val k = i % 128; z[i] * table[k] + table[128 + k] }

    // ---- Ideogram 4.6 dev ----
    // the reader and latent.f32 are the AI-chip download's files (each download lists them; one copy is kept)
    private const val IDEOGRAM_FILES = "ideogram_q4k.gguf tae_f2.gguf taee_f2.gguf ideogram_reader.gguf latent.f32"

    fun ideogramDir(ctx: Context): File = ModelStore.IDEOGRAM.gpu!!.modelDir(ctx)

    fun ideogramReady(ctx: Context) = program(ctx).isFile && File(ctx.applicationInfo.nativeLibraryDir, "libtexttaps.so").isFile &&
        IDEOGRAM_FILES.split(" ").all { ModelStore.IDEOGRAM.gpu!!.file(ctx, it).isFile }

    /** Ideogram on the graphics chip: picked on the models page, or the phone has no AI-chip build of it. */
    fun useForIdeogram(ctx: Context) = ModelStore.IDEOGRAM.runsOnGpu(ctx) && ideogramReady(ctx)

    /**
     * [width] x [height] ARGB pixels from [feats] (the reader's rows, [IdeogramReader.read]); [edit]: the picture to
     * change ([width] x [height]), or null for a new one. [negFeats]: the negative prompt's rows when [g] > 1. The
     * engines leave out an edit prompt's last three rows themselves, as ComfyUI does.
     */
    fun ideogramGenerate(ctx: Context, feats: FloatArray, edit: IntArray?, seed: Long, plan: Sampling.Plan, width: Int, height: Int,
                         progress: Progress, loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f, negFeats: FloatArray? = null): IntArray {
        val h = height / 16; val w = width / 16; val C = 128
        val wdir = ideogramDir(ctx)
        val table = readF32(ModelStore.IDEOGRAM.gpu!!.file(ctx, "latent.f32"))
        if (table.size != 256) error("latent.f32 holds ${table.size} numbers, not 256")
        val own = File(wdir, "sigmas.txt").takeIf { it.isFile }?.readText()?.split(Regex("\\s+"))?.mapNotNull { it.toFloatOrNull() }
            ?.filter { it > 0f && it <= 1f }?.toFloatArray() ?: Sampling.ideogramLevels(12, width, height).map { it.toFloat() }.filter { it > 0f }.toFloatArray()
        val sg = levels(plan, own, false)
        val total = sg.size
        progress.onStep(0, total)
        val work = File(ctx.cacheDir, "ugpu_ideogram").apply { deleteRecursively(); mkdirs() }
        val home = home(ctx)
        val rows = feats.size / IdeogramReader.ROW
        writeF32(File(work, "ctx.f32"), feats)
        if (g > 1f && negFeats != null) writeF32(File(work, "nctx.f32"), negFeats)
        // an edit: the small encoder (picture in [0, 1], a zero 4th channel), packed 2 x 2, in Ideogram's scale
        if (edit != null) {
            if (edit.size != width * height) error("the picture to edit must be $width x $height")
            val enc = File(work, "enc").apply { mkdirs() }
            val pic = FloatArray(width * height * 4)
            for (i in edit.indices) { val c = edit[i]
                pic[4 * i] = ((c shr 16) and 255) / 255f; pic[4 * i + 1] = ((c shr 8) and 255) / 255f; pic[4 * i + 2] = (c and 255) / 255f }
            writeF32(File(enc, "lat.f32"), pic)
            File(enc, "info.txt").writeText("$height $width\n")
            run(ctx, listOf(File(wdir, "taee_f2.gguf").absolutePath, enc.absolutePath),
                mapOf("TUNEFILE" to File(home, "taee_f2.tune").absolutePath))
            val e = readF32(File(enc, "gpu_rgb.f32"))   // (2h, 2w, 32)
            if (e.size != 4 * h * w * 32) error("picture encoder gave ${e.size} numbers, not ${4 * h * w * 32}")
            writeF32(File(work, "ref.f32"), flux2ToIdeogram(packFlux2(e, h, w), table))
        }
        File(work, "info.txt").writeText(if (edit != null) "$rows $h $w $h $w\n" else "$rows $h $w\n")
        val rnd = java.util.Random(seed)
        writeF32(File(work, "noise.f32"), FloatArray(h * w * C) { rnd.nextGaussian().toFloat() })
        writeF32(File(work, "sigmas.f32"), sg)
        val step = Regex("^draw step (\\d+):")
        draw(ctx, listOf(File(wdir, "ideogram_q4k.gguf").absolutePath, work.absolutePath), mapOf("DRAW" to "1") + samplerEnv(plan) +
            Loras.engineEnv("ideogram", loras, work) + guidanceEnv(g),
            // both engines read the blocks from storage as they go (5.7 GB is more than a phone's graphics memory)
            mapOf("STREAM" to "1", "TUNEFILE" to File(home, "ideogram.tune").absolutePath), 0, { progress.onStep(0, total) }) { l ->
            step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, total) }
        }
        val flux = File(work, "flux2.f32")
        writeF32(flux, ideogramToFlux2(readF32(File(work, "draw.f32")), table))
        val out = decodeFlux2(ctx, flux, h, w, wdir)
        cleanUp(ctx, work)
        return out
    }

    // ---- Fibo 2.0 edit-turbo ----
    private const val FIBO_FILES = "fibo_q8.gguf tae_f2.gguf taee_f2.gguf fibo_reader.gguf fibo_reader_mmproj.gguf"

    /** models/fibo itself when the graphics-chip build was downloaded, else models/fibo/gpu (copied by hand, for testing). */
    fun fiboDir(ctx: Context): File = ModelStore.FIBO.gpu!!.modelDir(ctx)

    fun fiboReady(ctx: Context) = program(ctx).isFile && File(ctx.applicationInfo.nativeLibraryDir, "libfibotaps.so").isFile &&
        FIBO_FILES.split(" ").all { File(fiboDir(ctx), it).isFile }

    /** Fibo on the graphics chip: on request (same switch as MOSS), or on phones without a supported AI chip. */
    fun useForFibo(ctx: Context) = ModelStore.FIBO.runsOnGpu(ctx) && fiboReady(ctx)

    /**
     * Edits [edit] (768 x 768 ARGB) as [instruction] says. The reader (Qwen3-VL-4B, 8-bit, on the processor: its own
     * program, libfibotaps.so) reads the instruction with the picture and hands Fibo 15 of its inner layers; the
     * small Flux 2 encoder turns the picture into the edit's starting rows; the engine draws the 4 steps; the small
     * decoder makes the picture. Progress: 0 while reading, then the 4 steps.
     */
    fun fiboGenerate(ctx: Context, instruction: String, seed: Long, edit: IntArray, plan: Sampling.Plan, progress: Progress,
                     loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f, negative: String = ""): IntArray {
        val S = 768; val h = S / 16; val w = S / 16; val C = 128
        if (edit.size != S * S) error("Fibo edits 768 x 768 pictures")
        val wdir = fiboDir(ctx)
        val sigmas = File(wdir, "sigmas.txt").takeIf { it.isFile }?.readText()
            ?.split(Regex("\\s+"))?.mapNotNull { it.toFloatOrNull() }?.filter { it > 0f && it <= 1f }
            ?.takeIf { it.isNotEmpty() } ?: listOf(1.0f, 0.904531f, 0.759511f, 0.512844f)
        val sg = levels(plan, sigmas.toFloatArray(), false)
        val total = sg.size
        progress.onStep(0, total)
        val work = File(ctx.cacheDir, "ugpu_fibo").apply { deleteRecursively(); mkdirs() }
        val home = home(ctx)
        // 1. the reader: the picture as raw RGB rows, the instruction as a file (any characters survive)
        val rgb = ByteArray(S * S * 3)
        for (i in edit.indices) { val c = edit[i]; rgb[3 * i] = (c shr 16).toByte(); rgb[3 * i + 1] = (c shr 8).toByte(); rgb[3 * i + 2] = c.toByte() }
        File(work, "pic.rgb").writeBytes(rgb)
        File(work, "instr.txt").writeText(instruction.trim())
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8).toString()
        val read = { text: File, out: File ->
            runProgram(ctx, "libfibotaps.so", listOf(File(wdir, "fibo_reader.gguf").absolutePath,
                File(wdir, "fibo_reader_mmproj.gguf").absolutePath, File(work, "pic.rgb").absolutePath, "$S", "$S",
                text.absolutePath, out.absolutePath, threads), emptyMap())
        }
        read(File(work, "instr.txt"), work)
        // guidance: the negative prompt read with the same picture
        if (g > 1f) readNegative(work) { nd -> read(File(nd, "instr.txt").apply { writeText(negative.trim()) }, nd) }
        // 2. the picture's starting rows: the small encoder (picture in [0, 1], a zero 4th channel), packed 2 x 2
        val enc = File(work, "enc").apply { mkdirs() }
        val pic = FloatArray(S * S * 4)
        for (i in edit.indices) { val c = edit[i]
            pic[4 * i] = ((c shr 16) and 255) / 255f; pic[4 * i + 1] = ((c shr 8) and 255) / 255f; pic[4 * i + 2] = (c and 255) / 255f }
        writeF32(File(enc, "lat.f32"), pic)
        File(enc, "info.txt").writeText("$S $S\n")
        run(ctx, listOf(File(wdir, "taee_f2.gguf").absolutePath, enc.absolutePath),
            mapOf("TUNEFILE" to File(home, "taee_f2.tune").absolutePath))
        val e = readF32(File(enc, "gpu_rgb.f32"))   // (2h, 2w, 32)
        if (e.size != 4 * h * w * 32) error("picture encoder gave ${e.size} numbers, not ${4 * h * w * 32}")
        writeF32(File(work, "ref.f32"), packFlux2(e, h, w))
        // 3. the drawing
        val rnd = java.util.Random(seed)
        writeF32(File(work, "noise.f32"), FloatArray(h * w * C) { rnd.nextGaussian().toFloat() })
        writeF32(File(work, "sigmas.f32"), sg)
        val step = Regex("^draw step (\\d+):")
        draw(ctx, listOf(File(wdir, "fibo_q8.gguf").absolutePath, work.absolutePath), mapOf("DRAW" to "1") + samplerEnv(plan) +
            Loras.engineEnv("fibo", loras, work) + guidanceEnv(g),
            // both engines read the blocks from storage as they go (Vulkan: about 1 GB in all instead of 5.4), so every
            // phone may try Vulkan
            mapOf("STREAM" to "1", "TUNEFILE" to File(home, "fibo.tune").absolutePath), 0, { progress.onStep(0, total) }) { l ->
            step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, total) }
        }
        val out = decodeFlux2(ctx, File(work, "draw.f32"), h, w, wdir)
        cleanUp(ctx, work)
        return out
    }

    // ---- Anima ----
    private const val ANIMA_FILES = "anima_q8.gguf anima_q8.cen anima_reader.gguf anima_adapter.gguf tae_w21.gguf qwen_tokenizer.json t5_tokenizer.json"

    fun animaDir(ctx: Context): File = ModelStore.ANIMA.gpu!!.modelDir(ctx)

    fun animaReady(ctx: Context) = program(ctx).isFile && File(ctx.applicationInfo.nativeLibraryDir, "libtexttaps.so").isFile &&
        ANIMA_FILES.split(" ").all { File(animaDir(ctx), it).isFile }

    /** Anima on the graphics chip: picked on the models page, or the phone has no AI-chip build of it. */
    fun useForAnima(ctx: Context) = ModelStore.ANIMA.runsOnGpu(ctx) && animaReady(ctx)

    /** Whether model [id] draws on the graphics chip now (chosen there and its files are in place). */
    fun usesGpu(ctx: Context, id: String) = when (id) {
        "anima" -> useForAnima(ctx); "klein" -> useForKlein(ctx); "krea" -> useForKrea(ctx); "qwen" -> useForQwen(ctx)
        "fibo" -> useForFibo(ctx); "moss" -> useForMoss(ctx); "moss-base" -> useForMossBase(ctx); "wan" -> useForWan(ctx)
        "ideogram" -> useForIdeogram(ctx)
        else -> false
    }

    /**
     * [width] x [height] ARGB pixels. The reader (Qwen3-0.6B, half precision) and Anima's prompt adapter run on the
     * processor (libtexttaps.so, mode anima), the engine draws [steps] steps (8-bit, centred), the small Wan 2.1
     * decoder makes the picture. Progress: 0 while reading, then the steps.
     */
    fun animaGenerate(ctx: Context, qwen: IntArray, t5: IntArray, t5w: FloatArray, seed: Long, plan: Sampling.Plan, width: Int,
                      height: Int, progress: Progress, loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f,
                      negative: Tokens.Result? = null): IntArray {
        val hp = height / 16; val wp = width / 16
        val wdir = animaDir(ctx)
        val steps = plan.steps
        progress.onStep(0, steps)
        val work = File(ctx.cacheDir, "ugpu_anima").apply { deleteRecursively(); mkdirs() }
        val home = home(ctx)
        fun ints(f: File, a: IntArray) {
            val b = ByteBuffer.allocate(a.size * 4).order(ByteOrder.LITTLE_ENDIAN); b.asIntBuffer().put(a); f.writeBytes(b.array())
        }
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8).toString()
        val read = { d: File, qwen: IntArray, t5: IntArray, t5w: FloatArray ->
            ints(File(d, "qwen.i32"), qwen); ints(File(d, "t5.i32"), t5)
            writeF32(File(d, "t5w.f32"), if (t5w.size == t5.size) t5w else FloatArray(t5.size) { 1f })
            runProgram(ctx, "libtexttaps.so", listOf(File(wdir, "anima_reader.gguf").absolutePath, File(d, "qwen.i32").absolutePath,
                d.absolutePath, threads, "anima", File(wdir, "anima_adapter.gguf").absolutePath,
                File(d, "t5.i32").absolutePath, File(d, "t5w.f32").absolutePath), emptyMap())
        }
        read(work, qwen, t5, t5w)
        val guided = g > 1f && negative != null
        if (guided) readNegative(work) { nd -> read(nd, negative!!.qwen, negative.t5, negative.t5Weights) }
        // the noise latent (16, 2hp, 2wp) as patches: 'c (h m) (w n) -> (h w) (c m n)' with a zero 17th channel
        val rnd = java.util.Random(seed)
        val lat = FloatArray(16 * 4 * hp * wp) { rnd.nextGaussian().toFloat() }
        val x = FloatArray(hp * wp * 68)
        for (c in 0 until 16) for (y in 0 until 2 * hp) for (xx in 0 until 2 * wp)
            x[((y / 2) * wp + xx / 2) * 68 + c * 4 + (y % 2) * 2 + xx % 2] = lat[(c * 2 * hp + y) * 2 * wp + xx]
        writeF32(File(work, "patches.f32"), x)
        writeF32(File(work, "sigmas.f32"), levels(plan, animaSigmas(steps), true))
        val step = Regex("^draw step (\\d+):")
        val args = listOf(File(wdir, "anima_q8.gguf").absolutePath, work.absolutePath, "0", "${width}x$height")
        val onLine: (String) -> Unit = { l -> step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, steps) } }
        // chips without fast 8-bit maths (Android 9 era) get each layer turned into 16-bit as it runs: the engine decides
        // LoRAs: the engine adds them while it draws (Loras.engineEnv)
        draw(ctx, args, mapOf("DRAW" to "$steps", "CEN" to File(wdir, "anima_q8.cen").absolutePath) + samplerEnv(plan) +
            Loras.engineEnv("anima", loras, work) + guidanceEnv(if (guided) g else 1f),
            mapOf("TUNEFILE" to File(home, "anima.tune").absolutePath) + streamBelow(ctx, 10), 10, { progress.onStep(0, steps) }, onLine)
        // patches -> (2hp, 2wp, 16), channels innermost, for the small decoder
        val z = readF32(File(work, "draw.f32"))
        if (z.size != hp * wp * 68) error("graphics-chip engine gave ${z.size} numbers, not ${hp * wp * 68}")
        val l2 = FloatArray(4 * hp * wp * 16)
        for (y in 0 until 2 * hp) for (xx in 0 until 2 * wp) for (c in 0 until 16)
            l2[(y * 2 * wp + xx) * 16 + c] = z[((y / 2) * wp + xx / 2) * 68 + c * 4 + (y % 2) * 2 + xx % 2]
        val dec = File(work, "dec").apply { mkdirs() }
        writeF32(File(dec, "lat.f32"), l2)
        File(dec, "info.txt").writeText("${2 * hp} ${2 * wp}\n")
        run(ctx, listOf(File(wdir, "tae_w21.gguf").absolutePath, dec.absolutePath),
            mapOf("TUNEFILE" to File(home, "tae_w21.tune").absolutePath))
        val rgb = readF32(File(dec, "gpu_rgb.f32"))
        if (rgb.size != width * height * 3) error("picture decoder gave ${rgb.size} numbers, not ${width * height * 3}")
        cleanUp(ctx, work)
        fun px(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
        return IntArray(width * height) { k -> (0xFF shl 24) or (px(rgb[3 * k]) shl 16) or (px(rgb[3 * k + 1]) shl 8) or px(rgb[3 * k + 2]) }
    }

    /** The job's noise levels when it chose any (with the final 0 when [zero]), else [own]. */
    private fun levels(plan: Sampling.Plan, own: FloatArray, zero: Boolean): FloatArray = plan.sigmas?.let { s ->
        FloatArray(s.size + if (zero) 1 else 0) { k -> if (k < s.size) s[k].toFloat() else 0f } } ?: own

    /** The engine's sampler: SAMPLER=<name> when the job chose one (its own otherwise), ERFIRST for er_sde. */
    private fun samplerEnv(plan: Sampling.Plan): Map<String, String> =
        if (plan.sampler < 0) emptyMap() else mapOf("SAMPLER" to Sampling.SAMPLERS[plan.sampler], "ERFIRST" to plan.erFirst.toString())

    /** ComfyUI's ModelSamplingDiscreteFlow (shift 3) table + the "simple" scheduler, as the AI-chip route. */
    private fun animaSigmas(steps: Int): FloatArray {
        val tab = FloatArray(1000) { i -> val t = (i + 1) / 1000.0; (3.0 * t / (1.0 + 2.0 * t)).toFloat() }
        val ss = 1000.0 / steps
        return FloatArray(steps + 1) { k -> if (k == steps) 0f else tab[999 - (k * ss).toInt()] }
    }

    // ---- FLUX.2 klein 4B ----
    private const val KLEIN_FILES = "klein_q8.gguf tae_f2.gguf taee_f2.gguf klein_reader.gguf qwen_tokenizer.json"

    fun kleinDir(ctx: Context): File = ModelStore.KLEIN.gpu!!.modelDir(ctx)

    fun kleinReady(ctx: Context) = program(ctx).isFile && File(ctx.applicationInfo.nativeLibraryDir, "libtexttaps.so").isFile &&
        KLEIN_FILES.split(" ").all { File(kleinDir(ctx), it).isFile }

    /** Klein on the graphics chip: picked on the models page, or the phone has no AI-chip build of it. */
    fun useForKlein(ctx: Context) = ModelStore.KLEIN.runsOnGpu(ctx) && kleinReady(ctx)

    /** One rotation row: axis 0 reference index, 1 row, 2 column, 3 prompt index; 16 frequencies each, theta 2000.
     *  Engine order: P = [cos | cos], Q = [-sin | sin] over the 64 pairs. */
    /** Klein's padding rows after [ni] picture rows and prompt [lt], and how many prompt rows get positions: the rows
     *  hold the longer of the prompt and a negative prompt of [ltn] rows (0: none), padded to a multiple of 8. */
    internal fun kleinPromptRows(ni: Int, lt: Int, ltn: Int): Pair<Int, Int> {
        val rows = maxOf(lt, ltn)
        return Pair((ni + rows + 7) / 8 * 8 - ni - lt, rows)
    }

    private fun kleinRope(P: FloatArray, Q: FloatArray, row: Int, id: DoubleArray) {
        for (a in 0 until 4) for (i in 0 until 16) {
            val ang = id[a] * Math.pow(2000.0, -(2.0 * i) / 32.0)
            val k = row * 128 + a * 16 + i
            val c = Math.cos(ang).toFloat(); val sn = Math.sin(ang).toFloat()
            P[k] = c; P[k + 64] = c; Q[k] = -sn; Q[k + 64] = sn
        }
    }

    /**
     * [width] x [height] ARGB pixels from the chat-wrapped prompt [ids] (KleinTokens.encode). The reader (Qwen3-4B,
     * 8-bit, on the processor: libtexttaps.so) gives three of its inner layers; with [edit] (same size) the small
     * Flux 2 encoder turns that picture into extra rows the drawing looks at. Progress: 0 while reading, then the steps.
     */
    fun kleinGenerate(ctx: Context, ids: IntArray, seed: Long, plan: Sampling.Plan, width: Int, height: Int, edit: IntArray?,
                      progress: Progress, loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f,
                      negIds: IntArray? = null): IntArray {
        val h = height / 16; val w = width / 16; val Li = h * w; val C = 128
        if (edit != null && edit.size != width * height) error("the picture to edit has the wrong size")
        val wdir = kleinDir(ctx)
        val steps = plan.steps
        progress.onStep(0, steps)
        val work = File(ctx.cacheDir, "ugpu_klein").apply { deleteRecursively(); mkdirs() }
        val home = home(ctx)
        // 1. the reader
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8).toString()
        val read = { d: File, ids: IntArray ->
            val ib = ByteBuffer.allocate(ids.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            ib.asIntBuffer().put(ids)
            File(d, "ids.i32").writeBytes(ib.array())
            runProgram(ctx, "libtexttaps.so", listOf(File(wdir, "klein_reader.gguf").absolutePath,
                File(d, "ids.i32").absolutePath, d.absolutePath, threads, "klein"), emptyMap())
        }
        read(work, ids)
        val guided = g > 1f && negIds != null
        if (guided) readNegative(work) { nd -> read(nd, negIds!!) }
        // 2. the picture to edit: small encoder (picture in [0, 1], a zero 4th channel), packed 2 x 2 like the drawing
        val Lr = if (edit != null) Li else 0
        if (edit != null) {
            val enc = File(work, "enc").apply { mkdirs() }
            val pic = FloatArray(width * height * 4)
            for (i in edit.indices) { val c = edit[i]
                pic[4 * i] = ((c shr 16) and 255) / 255f; pic[4 * i + 1] = ((c shr 8) and 255) / 255f; pic[4 * i + 2] = (c and 255) / 255f }
            writeF32(File(enc, "lat.f32"), pic)
            File(enc, "info.txt").writeText("$height $width\n")
            run(ctx, listOf(File(wdir, "taee_f2.gguf").absolutePath, enc.absolutePath),
                mapOf("TUNEFILE" to File(home, "taee_f2.tune").absolutePath))
            val e = readF32(File(enc, "gpu_rgb.f32"))   // (2h, 2w, 32)
            if (e.size != 4 * Li * 32) error("picture encoder gave ${e.size} numbers, not ${4 * Li * 32}")
            val ref = FloatArray(Li * C)
            for (y in 0 until h) for (x in 0 until w) for (c in 0 until 32) for (i in 0 until 2) for (j in 0 until 2)
                ref[((y * w + x) * 32 + c) * 4 + i * 2 + j] = e[((2 * y + i) * (2 * w) + 2 * x + j) * 32 + c]
            writeF32(File(work, "ref.f32"), ref)
        }
        // 3. positions, noise, schedule
        val Ni = Li + Lr; val Lt = ids.size
        val (Lp, rows) = kleinPromptRows(Ni, Lt, if (guided) negIds!!.size else 0)
        val N = Ni + Lt + Lp
        val P = FloatArray(N * 128) { 1f }; val Q = FloatArray(N * 128)
        for (r in 0 until (if (edit != null) 2 else 1)) for (y in 0 until h) for (x in 0 until w)
            kleinRope(P, Q, r * Li + y * w + x, doubleArrayOf(if (r == 1) 10.0 else 0.0, y.toDouble(), x.toDouble(), 0.0))
        for (t in 0 until rows) kleinRope(P, Q, Ni + t, doubleArrayOf(0.0, 0.0, 0.0, t.toDouble()))
        writeF32(File(work, "rope_P.f32"), P); writeF32(File(work, "rope_Q.f32"), Q)
        writeF32(File(work, "sigmas.f32"), levels(plan, kleinSigmas(steps, Li), true))
        val rnd = java.util.Random(seed)
        writeF32(File(work, "noise.f32"), FloatArray(Li * C) { rnd.nextGaussian().toFloat() })
        writeF32(File(work, "img.f32"), FloatArray(Ni * C))
        writeF32(File(work, "sigma.f32"), floatArrayOf(1f))
        File(work, "info.txt").writeText("$Ni $Lt $Lp $width $height\n")
        // 4. the drawing, then the small decoder
        val step = Regex("^draw step (\\d+):")
        draw(ctx, listOf(File(wdir, "klein_q8.gguf").absolutePath, work.absolutePath), mapOf("DRAW" to "1") + samplerEnv(plan) +
            Loras.engineEnv("klein", loras, work) + guidanceEnv(if (guided) g else 1f),
            mapOf("TUNEFILE" to File(home, "klein.tune").absolutePath) + streamBelow(ctx, 14), 0, { progress.onStep(0, steps) }) { l ->
            step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, steps) }
        }
        val out = decodeFlux2(ctx, File(work, "draw.f32"), h, w, wdir)
        cleanUp(ctx, work)
        return out
    }

    /** comfy_extras/nodes_flux.py get_schedule (empirical mu), as the AI-chip route. */
    private fun kleinSigmas(steps: Int, seq: Int): FloatArray {
        val a1 = 8.73809524e-05; val b1 = 1.89833333; val a2 = 0.00016927; val b2 = 0.45666666
        val mu = if (seq > 4300) a2 * seq + b2 else {
            val m200 = a2 * seq + b2; val m10 = a1 * seq + b1
            val a = (m200 - m10) / 190.0; a * steps + (m200 - 200.0 * a)
        }
        return FloatArray(steps + 1) { i ->
            val t = 1.0 - i.toDouble() / steps
            if (t <= 0) 0f else (Math.exp(mu) / (Math.exp(mu) + (1.0 / t - 1.0))).toFloat()
        }
    }

    // ---- Qwen-Image 2.1 Turbo ----
    // ---- Krea 2 Turbo (krea_q4.gguf: 4-bit drawing tables in the Vulkan layout (two-level scales), 8-bit maths, model "krea" in the engine; reader = Qwen3-VL-4B through texttaps "krea") ----
    private const val KREA_FILES = "krea_q4.gguf tae_w21.gguf krea_reader.gguf qwen_tokenizer.json"
    private const val KREA_DROP = 34   // template rows before the prompt: the system turn and "<|im_start|>user\n"
    private val KREA_SIGMAS = floatArrayOf(1.0f, 0.9499281f, 0.8877230f, 0.8083667f, 0.7036315f, 0.5590252f, 0.3464282f, 0.0031514f, 0f)

    fun kreaDir(ctx: Context): File = ModelStore.KREA.gpu!!.modelDir(ctx)

    fun kreaReady(ctx: Context) = program(ctx).isFile && File(ctx.applicationInfo.nativeLibraryDir, "libtexttaps.so").isFile &&
        KREA_FILES.split(" ").all { File(kreaDir(ctx), it).isFile }

    /** Krea on the graphics chip: picked on the models page, or the phone has no AI-chip build of it. */
    fun useForKrea(ctx: Context) = ModelStore.KREA.runsOnGpu(ctx) && kreaReady(ctx)

    /**
     * Krea 2 Turbo: the reader's 12 tapped layers (processor), then the engine runs Krea's prompt fusion and the
     * 8 fixed steps (4-bit blocks streamed from storage: 7.8 GB), then the small Wan 2.1 decoder.
     */
    fun kreaGenerate(ctx: Context, ids: IntArray, seed: Long, width: Int, height: Int, plan: Sampling.Plan, progress: Progress,
                     loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f, negIds: IntArray? = null): IntArray {
        val lh = height / 8; val lw = width / 8; val Ni = (lh / 2) * (lw / 2)
        val sg = levels(plan, KREA_SIGMAS, true)
        val steps = sg.size - 1
        val wdir = kreaDir(ctx)
        progress.onStep(0, steps)
        val Lt = ids.size - KREA_DROP
        if (Lt < 1 || ids.size > 512) error("prompt is not in Krea's template, or too long")
        val Lp = (Ni + Lt + 7) / 8 * 8 - Ni - Lt
        val work = File(ctx.cacheDir, "ugpu_krea").apply { deleteRecursively(); mkdirs() }
        val home = home(ctx)
        // 1. the reader: ctx.f32 = the kept rows x 12 tapped layers
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8).toString()
        val read = { d: File, ids: IntArray ->
            val ib = ByteBuffer.allocate(ids.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            ib.asIntBuffer().put(ids)
            File(d, "ids.i32").writeBytes(ib.array())
            runProgram(ctx, "libtexttaps.so", listOf(File(wdir, "krea_reader.gguf").absolutePath,
                File(d, "ids.i32").absolutePath, d.absolutePath, threads, "krea", KREA_DROP.toString()), emptyMap())
            if (File(d, "ctx.f32").length() != (ids.size - KREA_DROP) * 12L * 2560 * 4) error("prompt reader gave the wrong number of rows")
        }
        read(work, ids)
        // guidance: the engine makes room for a longer negative prompt itself
        val guided = g > 1f && negIds != null
        if (guided) {
            if (negIds!!.size - KREA_DROP < 1 || negIds.size > 512) error("negative prompt is not in Krea's template, or too long")
            readNegative(work) { nd -> read(nd, negIds) }
        }
        // 2. noise (16 x h x w, the model's latent space) and the fixed schedule
        val rnd = java.util.Random(seed)
        writeF32(File(work, "noise.f32"), FloatArray(16 * lh * lw) { rnd.nextGaussian().toFloat() })
        writeF32(File(work, "sigmas.f32"), sg)
        File(work, "engine.txt").writeText("$Ni $Lt $Lp $width $height\n")
        // 3. the drawing, then the decoder (draw.f32 is (h, w, 16), as the decoder reads it)
        val step = Regex("^draw step (\\d+):")
        // Vulkan reads the blocks from storage as it goes, OpenCL with STREAM=1: neither needs a big phone
        draw(ctx, listOf(File(wdir, "krea_q4.gguf").absolutePath, work.absolutePath), mapOf("DRAW" to "1") + samplerEnv(plan) +
            Loras.engineEnv("krea", loras, work) + guidanceEnv(if (guided) g else 1f),
            mapOf("STREAM" to "1", "TUNEFILE" to File(home, "krea.tune").absolutePath), 0, { progress.onStep(0, steps) }) { l ->
            step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, steps) }
        }
        val dec = File(work, "dec").apply { mkdirs() }
        if (!File(work, "draw.f32").renameTo(File(dec, "lat.f32"))) error("graphics-chip engine gave no picture")
        File(dec, "info.txt").writeText("$lh $lw\n")
        run(ctx, listOf(File(wdir, "tae_w21.gguf").absolutePath, dec.absolutePath),
            mapOf("TUNEFILE" to File(home, "tae_w21.tune").absolutePath))
        val rgb = readF32(File(dec, "gpu_rgb.f32"))
        if (rgb.size != width * height * 3) error("picture decoder gave ${rgb.size} numbers, not ${width * height * 3}")
        cleanUp(ctx, work)
        fun px(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
        return IntArray(width * height) { k ->
            (0xFF shl 24) or (px(rgb[3 * k]) shl 16) or (px(rgb[3 * k + 1]) shl 8) or px(rgb[3 * k + 2])
        }
    }

    private const val QWEN_FILES = "qwen_q4.gguf tae_qwen.gguf qimg_reader.gguf qwen_tokenizer.json"
    /** Turbo's 8 fixed noise levels (no shift), as the AI-chip route's sigmas.txt; the engine adds the final 0. */
    private val QWEN_SIGMAS = floatArrayOf(1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f)
    private const val QWEN_ROWS = 128   // prompt rows the drawing model holds

    fun qwenDir(ctx: Context): File = ModelStore.QWEN.gpu!!.modelDir(ctx)

    fun qwenReady(ctx: Context) = program(ctx).isFile && File(ctx.applicationInfo.nativeLibraryDir, "libtexttaps.so").isFile &&
        QWEN_FILES.split(" ").all { File(qwenDir(ctx), it).isFile }

    /** Qwen-Image on the graphics chip: picked on the models page, or the phone has no AI-chip build of it. */
    fun useForQwen(ctx: Context) = ModelStore.QWEN.runsOnGpu(ctx) && qwenReady(ctx)

    /**
     * [width] x [height] ARGB pixels from the chat-wrapped prompt [ids] (QwenImageTokens.encode, no picture). The
     * reader (Qwen3-VL-8B's language half, 4-bit, on the processor: libtexttaps.so) gives its last layer before the
     * final norm; the drawing sees the rows from the user turn on (the system turn dropped, as the AI-chip route).
     */
    fun qwenGenerate(ctx: Context, ids: IntArray, seed: Long, width: Int, height: Int, plan: Sampling.Plan, progress: Progress,
                     loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f, negIds: IntArray? = null): IntArray {
        val h = height / 16; val w = width / 16; val Ni = h * w; val C = 64; val D = 4096
        val sg = levels(plan, QWEN_SIGMAS, false)
        val steps = sg.size
        val wdir = qwenDir(ctx)
        progress.onStep(0, steps)
        // the user turn starts at the second <|im_start|>
        fun userStart(ids: IntArray): Int { var seen = 0; for (i in ids.indices) if (ids[i] == 151644 && ++seen == 2) return i; return -1 }
        val s0 = userStart(ids)
        if (s0 < 0) error("prompt is not in the chat template")
        val nc = ids.size - s0
        if (nc > QWEN_ROWS) error("prompt longer than ${QWEN_ROWS - 6} words")
        val guided = g > 1f && negIds != null
        val s0n = if (guided) userStart(negIds!!) else 0
        if (s0n < 0) error("negative prompt is not in the chat template")
        if (guided && negIds!!.size - s0n > QWEN_ROWS) error("negative prompt longer than ${QWEN_ROWS - 6} words")
        val work = File(ctx.cacheDir, "ugpu_qwen").apply { deleteRecursively(); mkdirs() }
        val home = home(ctx)
        // 1. the reader
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8).toString()
        // the reader on [ids] into [d]; the user turn's rows (from [s0]), zero rows up to QWEN_ROWS, into [out]
        val read = { d: File, ids: IntArray, s0: Int, out: File ->
            val ib = ByteBuffer.allocate(ids.size * 4).order(ByteOrder.LITTLE_ENDIAN)
            ib.asIntBuffer().put(ids)
            File(d, "ids.i32").writeBytes(ib.array())
            runProgram(ctx, "libtexttaps.so", listOf(File(wdir, "qimg_reader.gguf").absolutePath,
                File(d, "ids.i32").absolutePath, d.absolutePath, threads, "qimg"), emptyMap())
            val hid = readF32(File(d, "hidden.f32"))
            if (hid.size != ids.size * D) error("prompt reader gave ${hid.size} numbers, not ${ids.size * D}")
            val c = FloatArray(QWEN_ROWS * D)
            System.arraycopy(hid, s0 * D, c, 0, (ids.size - s0) * D)
            writeF32(out, c)
            File(d, "hidden.f32").delete()
        }
        read(work, ids, s0, File(work, "ctx.f32"))
        if (guided) {   // the negative prompt's rows and their real length
            val nd = File(work, "neg").apply { mkdirs() }
            read(nd, negIds!!, s0n, File(work, "nctx.f32"))
            File(work, "nctx.txt").writeText("${negIds.size - s0n}\n")
        }
        // 2. noise and schedule
        val rnd = java.util.Random(seed)
        writeF32(File(work, "noise.f32"), FloatArray(Ni * C) { rnd.nextGaussian().toFloat() })
        writeF32(File(work, "sigmas.f32"), sg)
        File(work, "info.txt").writeText("$nc $width $height\n")
        // 3. the drawing (blocks streamed from storage: the whole model would not fit next to the app), then the decoder
        val step = Regex("^draw step (\\d+):")
        draw(ctx, listOf(File(wdir, "qwen_q4.gguf").absolutePath, work.absolutePath), mapOf("DRAW" to "1") + samplerEnv(plan) +
            Loras.engineEnv("qwen", loras, work) + guidanceEnv(if (guided) g else 1f),
            mapOf("STREAM" to "1", "TUNEFILE" to File(home, "qwen.tune").absolutePath), 0, { progress.onStep(0, steps) }) { l ->
            step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, steps) }
        }
        val z = readF32(File(work, "draw.f32"))
        if (z.size != Ni * C) error("graphics-chip engine gave ${z.size} numbers, not ${Ni * C}")
        val dec = File(work, "dec").apply { mkdirs() }
        File(work, "draw.f32").renameTo(File(dec, "lat.f32"))   // rows (y, x, 64) are the decoder's input as they are
        File(dec, "info.txt").writeText("$h $w\n")
        run(ctx, listOf(File(wdir, "tae_qwen.gguf").absolutePath, dec.absolutePath),
            mapOf("TUNEFILE" to File(home, "tae_qwen.tune").absolutePath))
        val rgb = readF32(File(dec, "gpu_rgb.f32"))
        if (rgb.size != width * height * 3) error("picture decoder gave ${rgb.size} numbers, not ${width * height * 3}")
        cleanUp(ctx, work)
        fun px(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
        return IntArray(width * height) { k ->
            (0xFF shl 24) or (px(rgb[3 * k]) shl 16) or (px(rgb[3 * k + 1]) shl 8) or px(rgb[3 * k + 2])
        }
    }

    // ---- Wan 2.2 TI2V-5B Turbo: picture to clip ----
    private const val WAN_FILES = "wan_q8.gguf wanenc.gguf tae_w22.gguf umt5_reader.gguf"
    /** Turbo's 4 levels; each step predicts the clean clip and re-noises it (the engine's default "lcm" sampler). */
    private val WAN_SIGMAS = floatArrayOf(1.0f, 0.9375f, 0.833333f, 0.625f, 0f)
    private const val WAN_PROMPT_ROWS = 512   // ComfyUI pads the prompt to 512 rows with zeros
    // the 5B model's latents are rescaled per channel (ComfyUI latent_formats.Wan22): model = (raw - mean) / std
    private val WAN_MEAN = floatArrayOf(-0.2289f, -0.0052f, -0.1323f, -0.2339f, -0.2799f, 0.0174f, 0.1838f, 0.1557f, -0.1382f, 0.0542f, 0.2813f, 0.0891f, 0.1570f, -0.0098f, 0.0375f, -0.1825f, -0.2246f, -0.1207f, -0.0698f, 0.5109f, 0.2665f, -0.2108f, -0.2158f, 0.2502f, -0.2055f, -0.0322f, 0.1109f, 0.1567f, -0.0729f, 0.0899f, -0.2799f, -0.1230f, -0.0313f, -0.1649f, 0.0117f, 0.0723f, -0.2839f, -0.2083f, -0.0520f, 0.3748f, 0.0152f, 0.1957f, 0.1433f, -0.2944f, 0.3573f, -0.0548f, -0.1681f, -0.0667f)
    private val WAN_STD = floatArrayOf(0.4765f, 1.0364f, 0.4514f, 1.1677f, 0.5313f, 0.4990f, 0.4818f, 0.5013f, 0.8158f, 1.0344f, 0.5894f, 1.0901f, 0.6885f, 0.6165f, 0.8454f, 0.4978f, 0.5759f, 0.3523f, 0.7135f, 0.6804f, 0.5833f, 1.4146f, 0.8986f, 0.5659f, 0.7069f, 0.5338f, 0.4889f, 0.4917f, 0.4069f, 0.4999f, 0.6866f, 0.4093f, 0.5709f, 0.6065f, 0.6415f, 0.4944f, 0.5726f, 1.2042f, 0.5458f, 1.6887f, 0.3971f, 1.0600f, 0.3943f, 0.5537f, 0.5444f, 0.4089f, 0.7468f, 0.7744f)

    fun wanDir(ctx: Context): File = ModelStore.WAN.gpu!!.modelDir(ctx)

    fun wanReady(ctx: Context) = program(ctx).isFile && WAN_FILES.split(" ").all { File(wanDir(ctx), it).isFile }

    /** Wan on the graphics chip: picked on the models page, or the phone has no AI-chip build of it. */
    fun useForWan(ctx: Context) = ModelStore.WAN.runsOnGpu(ctx) && wanReady(ctx)

    /**
     * Frames per clip: frames.txt in the graphics folder (4n + 1), else 49 (3 s at 16 per second), the same clip as the
     * AI chip's 3-second set (the graphics download has no frames.txt).
     */
    fun wanFrames(ctx: Context): Int =
        File(wanDir(ctx), "frames.txt").takeIf { it.isFile }?.readText()?.trim()?.toIntOrNull()?.takeIf { it >= 5 && (it - 1) % 4 == 0 } ?: 49

    /**
     * A clip from the start picture [start] (768 x 768 ARGB) and the prompt's reader rows [rows] (n x 4096, WanReader).
     * The full Wan VAE encoder (wanenc) makes the picture's latent frame, the engine draws the clip with that frame
     * held, and the small decoder (lighttaew2_2) gives every frame. Returns the frames, 768 x 768 ARGB each.
     */
    fun wanGenerate(ctx: Context, rows: FloatArray, start: IntArray, seed: Long, plan: Sampling.Plan, progress: Progress,
                    loras: List<Pair<File, Float>> = emptyList(), g: Float = 1f, negRows: FloatArray? = null): List<IntArray> {
        val W = 768; val H = 768; val D = 4096
        if (start.size != W * H) error("the start picture must be 768 x 768")
        val FR = wanFrames(ctx); val T = (FR - 1) / 4 + 1
        val hl = H / 16; val wl = W / 16; val Hp = hl / 2; val Wp = wl / 2; val L = T * Hp * Wp
        val sg = levels(plan, WAN_SIGMAS, true)
        val steps = sg.size - 1
        val wdir = wanDir(ctx)
        progress.onStep(0, steps)
        val work = File(ctx.cacheDir, "ugpu_wan").apply { deleteRecursively(); mkdirs() }
        val home = home(ctx)
        // 1. the start picture -> raw latent mu (hl, wl, 48): input = picture * 2 - 1, unshuffled 2 x 2 (c * 4 + dy * 2 + dx)
        val enc = File(work, "enc").apply { mkdirs() }
        val h2 = H / 2; val w2 = W / 2
        val pin = FloatArray(h2 * w2 * 12)
        for (y in 0 until H) for (x in 0 until W) {
            val c = start[y * W + x]
            val v = floatArrayOf(((c shr 16) and 255) / 255f, ((c shr 8) and 255) / 255f, (c and 255) / 255f)
            for (ch in 0 until 3) pin[((y / 2) * w2 + x / 2) * 12 + ch * 4 + (y % 2) * 2 + (x % 2)] = v[ch] * 2f - 1f
        }
        writeF32(File(enc, "lat.f32"), pin)
        File(enc, "info.txt").writeText("$h2 $w2\n")
        run(ctx, listOf(File(wdir, "wanenc.gguf").absolutePath, enc.absolutePath), mapOf("TUNEFILE" to File(home, "wanenc.tune").absolutePath))
        val mu = readF32(File(enc, "gpu_rgb.f32"))
        if (mu.size != hl * wl * 48) error("start-picture encoder gave ${mu.size} numbers, not ${hl * wl * 48}")
        // 2. its frame as the model's patches (hp, wp) x [c][dy][dx], rescaled
        val first = FloatArray(Hp * Wp * 192)
        for (hp in 0 until Hp) for (wp in 0 until Wp) for (c in 0 until 48) for (dy in 0 until 2) for (dx in 0 until 2)
            first[(hp * Wp + wp) * 192 + c * 4 + dy * 2 + dx] = (mu[((2 * hp + dy) * wl + 2 * wp + dx) * 48 + c] - WAN_MEAN[c]) / WAN_STD[c]
        writeF32(File(work, "first.f32"), first)
        // 3. prompt rows (zero rows up to 512), positions (frame, row, column: 44 / 42 / 42 channels, theta 10000),
        //    noise, levels
        fun padded(rows: FloatArray) = FloatArray(WAN_PROMPT_ROWS * D).also {
            System.arraycopy(rows, 0, it, 0, minOf(rows.size / D, WAN_PROMPT_ROWS) * D)
        }
        writeF32(File(work, "ctx.f32"), padded(rows))
        val guided = g > 1f && negRows != null
        if (guided) writeF32(File(work, "nctx.f32"), padded(negRows!!))
        val P = FloatArray(L * 128); val Q = FloatArray(L * 128)
        val dims = intArrayOf(44, 42, 42)
        var n = 0
        for (t in 0 until T) for (y in 0 until Hp) for (x in 0 until Wp) {
            var k = 0
            for ((a, pos) in intArrayOf(t, y, x).withIndex()) for (i in 0 until dims[a] / 2) {
                val ang = pos * Math.pow(10000.0, -2.0 * i / dims[a])
                val co = Math.cos(ang).toFloat(); val si = Math.sin(ang).toFloat()
                P[n * 128 + k] = co; P[n * 128 + 64 + k] = co; Q[n * 128 + k] = -si; Q[n * 128 + 64 + k] = si
                k++
            }
            n++
        }
        writeF32(File(work, "rope_P.f32"), P); writeF32(File(work, "rope_Q.f32"), Q)
        val rnd = java.util.Random(seed)
        val noise = FloatArray(L * 192) { rnd.nextGaussian().toFloat() }
        writeF32(File(work, "noise.f32"), noise)
        writeF32(File(work, "img.f32"), noise)   // read by the engine's one-step check only
        writeF32(File(work, "sigmas.f32"), sg)
        writeF32(File(work, "sigma.f32"), floatArrayOf(1f))
        File(work, "info.txt").writeText("$L $WAN_PROMPT_ROWS $T $Hp $Wp $W $H $FR\n")
        // 4. the drawing (blocks streamed from storage), then every frame through the small decoder
        val step = Regex("^draw step (\\d+):")
        draw(ctx, listOf(File(wdir, "wan_q8.gguf").absolutePath, work.absolutePath),
            mapOf("DRAW" to "1", "SEED" to (seed and 0x7fffffff).toString()) + samplerEnv(plan) + Loras.engineEnv("wan", loras, work) +
                guidanceEnv(if (guided) g else 1f),
            mapOf("STREAM" to "1", "TUNEFILE" to File(home, "wan.tune").absolutePath), 0, { progress.onStep(0, steps) }) { l ->
            step.find(l)?.let { progress.onStep(it.groupValues[1].toInt() + 1, steps) }
        }
        val z = readF32(File(work, "draw.f32"))
        if (z.size != L * 192) error("graphics-chip engine gave ${z.size} numbers, not ${L * 192}")
        val dec = File(work, "dec").apply { mkdirs() }
        val lat = FloatArray(T * hl * wl * 48)
        for (t in 0 until T) for (hp in 0 until Hp) for (wp in 0 until Wp) for (ch in 0 until 48) for (dy in 0 until 2) for (dx in 0 until 2)
            lat[((t * hl + 2 * hp + dy) * wl + 2 * wp + dx) * 48 + ch] =
                z[((t * Hp + hp) * Wp + wp) * 192 + ch * 4 + dy * 2 + dx] * WAN_STD[ch] + WAN_MEAN[ch]
        writeF32(File(dec, "lat.f32"), lat)
        File(dec, "info.txt").writeText("$hl $wl $T\n")
        run(ctx, listOf(File(wdir, "tae_w22.gguf").absolutePath, dec.absolutePath), mapOf("TUNEFILE" to File(home, "tae_w22.tune").absolutePath))
        // one frame at a time: the whole 49-frame clip as floats is 347 MB, more than the app's memory allowance
        val NP = W * H
        val out = File(dec, "gpu_rgb.f32")
        if (out.length() != FR.toLong() * NP * 3 * 4) error("clip decoder gave ${out.length() / 4} numbers, not ${FR.toLong() * NP * 3}")
        fun px(v: Float) = (v.coerceIn(0f, 1f) * 255f + 0.5f).toInt()
        val frames = ArrayList<IntArray>(FR)
        java.io.RandomAccessFile(out, "r").use { raf ->
            val buf = ByteBuffer.allocate(NP * 3 * 4).order(ByteOrder.LITTLE_ENDIAN)
            val fl = buf.asFloatBuffer()
            for (f in 0 until FR) {
                buf.clear()
                val at = f.toLong() * NP * 3 * 4
                while (buf.hasRemaining()) if (raf.channel.read(buf, at + buf.position()) < 0) error("clip decoder output ended early")
                frames.add(IntArray(NP) { k -> val o = k * 3
                    (0xFF shl 24) or (px(fl.get(o)) shl 16) or (px(fl.get(o + 1)) shl 8) or px(fl.get(o + 2)) })
            }
        }
        cleanUp(ctx, work)
        return frames
    }
}
