package com.anima.npu

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** Draws one queued job with the right engine and saves the picture to the gallery. */
object Drawer {
    /** Anima's AI-chip LoRA slots of the last drawing with LoRAs, by what they were made from (Lora.packNpu). */
    @Volatile private var npuSlotsCache: Pair<String, Array<java.nio.ByteBuffer>>? = null
    /** The same for the other models (Lora.packNpuLayout): their pieces and slots. */
    @Volatile private var modelSlotsCache: Pair<String, Pair<IntArray, Array<java.nio.ByteBuffer>>>? = null

    /** LoRAs for [model]'s next drawing on the AI chip: laid into its download's slots and handed to the engine, or
     *  cleared when there are none. */
    private fun npuModelLoras(ctx: Context, model: String, loras: List<Pair<File, Float>>, drawDir: File? = null) {
        if (loras.none { it.second != 0f }) { modelSlotsCache = null; Engine.setModelLoras(null, null); return }
        val spec = LoraModels.byId(model) ?: error("$model can't use LoRAs")
        // the folder of the drawing files (Qwen's Noct Q keeps its own beside Qwen's)
        val dir = drawDir ?: ModelStore.byId(model).modelDir(ctx)
        val lay = Lora.npuLayout(dir) ?: error(Loras.refusal(model, false)!!)
        // the same LoRAs at the same strengths as last time: the slots made then
        val key = "$model ${dir.absolutePath} ${File(dir, "lora_slots.json").lastModified()} " +
            loras.joinToString { (f, st) -> "${f.absolutePath}:${f.length()}:${f.lastModified()}:$st" }
        val t0 = System.currentTimeMillis()
        val (pieces, bufs) = modelSlotsCache?.takeIf { it.first == key }?.second ?: try {
            modelSlotsCache = null   // let the old buffers go before making new ones
            Lora.packNpuLayout(loras.map { (f, st) -> Lora.scan(f, spec) to st.toDouble() }, lay, spec, File(ctx.cacheDir, "lora_slots.bin")).also { modelSlotsCache = key to it }
        } catch (e: IllegalArgumentException) { error(e.message ?: "This LoRA does not fit ${spec.title}") }
        android.util.Log.i("anima", "$model LoRA slots ready in ${System.currentTimeMillis() - t0} ms (${pieces.size} pieces)")
        Engine.setModelLoras(pieces, bufs)?.let { error(it) }
    }
    data class Result(val bitmap: Bitmap, val entry: Gallery.Entry, val ms: Long)

    /** [progress] gets (step, total): step 0 while reading the prompt. Throws with the engine's message on failure. */
    suspend fun draw(ctx: Context, j: Job, progress: (Int, Int) -> Unit): Result = withContext(Dispatchers.Default) {
        // LoRAs the chosen chip or model cannot draw yet: say so before anything loads
        if (j.loras.isNotEmpty()) Loras.refusal(j.model, GpuEngine.usesGpu(ctx, j.model), Loras.npuReady(ctx, j.model))?.let { error(it) }
        val loras = Loras.resolve(ctx, j.loras)   // the files, each with its strength (the engine adds them while drawing)
        val err = when (j.model) {
            "klein" -> if (GpuEngine.useForKlein(ctx)) null else Engines.ensureKlein()
            "krea" -> if (GpuEngine.useForKrea(ctx)) null else Engines.ensureKrea()
            "qwen" -> if (GpuEngine.useForQwen(ctx)) null else Engines.ensureQwen(j.qwenDrawing)
            "fibo" -> if (GpuEngine.useForFibo(ctx)) null else Engines.ensureFibo()
            "moss" -> if (GpuEngine.useForMoss(ctx)) null else Engines.ensureMoss(ModelStore.MOSS)
            "moss-base" -> if (GpuEngine.useForMossBase(ctx)) null else Engines.ensureMoss(ModelStore.MOSS_BASE)
            "ideogram" -> if (GpuEngine.useForIdeogram(ctx)) null else Engines.ensureIdeogram()
            "wan" -> if (GpuEngine.useForWan(ctx)) null else Engines.ensureWan()
            "upscale" -> null
            else -> if (GpuEngine.useForAnima(ctx)) null else Engines.ensureAnima()
        }
        if (err != null) error("Could not start: $err")
        // Klein: 512 with the 8 Elite AI-chip build, 768 on Gen 5 and on the graphics chip (see kleinTier)
        val (w, h) = jobSize(ctx, j.model, j.tier, j.shape)
        val src = j.sourceFile?.let { BitmapFactory.decodeFile(File(Queue.dir(ctx), it).absolutePath) }
        // steps, sampler and noise levels: the model's own unless the job chose others
        val plan = DrawSettings.plan(ctx, j, w, h)
        if (plan.sigmas != null && DrawSettings.fixedSteps(ctx, j.model))
            error("This Krea download only has its own 8 steps: update Krea on the models page to change steps or the schedule")
        // just before an AI-chip drawing; a Stop pressed while the prompt was read ends it here
        val ai = { DrawStop.check(); Engine.setSampling(plan.sampler, plan.sigmas, plan.erFirst) }
        // the job's guidance for a model that reads its negative prompt as token ids, just before its drawing
        val guide = { job: Job, tokens: (String) -> IntArray ->
            val g = resolvedGuidance(job.model, job.guidance)
            Engine.setGuidance(g, if (g > 1f) tokens(job.negative.trim()) else null, null, null)
        }
        val p = Progress { i, n -> progress(i, n) }
        val t0 = System.currentTimeMillis()
        if (j.model == "upscale") {   // the source picture 4x bigger, saved as a new picture
            val s = src ?: error("Nothing to upscale: the picture is missing")
            val t = System.currentTimeMillis()
            val big = Upscaler.upscale(ctx, s)
            val ms = System.currentTimeMillis() - t
            return@withContext Result(big, Gallery.save(ctx, big, j.prompt, j.seed, 0, ms, kind = "edit"), ms)
        }
        if (j.model == "wan") {
            val e = src?.let { guidePixels(it, w, h) } ?: error("Wan makes a clip from a picture: choose a picture to animate")
            val rgb = ByteArray(w * h * 3)
            for (i in e.indices) { val c = e[i]; rgb[3 * i] = (c shr 16).toByte(); rgb[3 * i + 1] = (c shr 8).toByte(); rgb[3 * i + 2] = c.toByte() }
            val gpu = GpuEngine.useForWan(ctx)
            // each build carries its own copy of the prompt reader (it runs on the processor either way)
            val wdir = if (gpu) GpuEngine.wanDir(ctx) else ModelStore.WAN.modelDir(ctx)
            val rows = WanReader.read(ctx, wdir, j.prompt)
            val g = resolvedGuidance(j.model, j.guidance)
            val neg = if (g > 1f) WanReader.read(ctx, wdir, j.negative.trim()) else null
            val frames = if (gpu) {
                Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                GpuEngine.wanGenerate(ctx, rows, e, j.seed, plan, p, loras, g, neg)
            } else {
                ai(); npuModelLoras(ctx, "wan", loras); Engine.setGuidance(g, null, neg, null)
                val all = Engine.wanGenerate(rows, rgb, j.seed, p) ?: error(Engine.lastError())
                List(all.size / (w * h)) { f -> all.copyOfRange(f * w * h, (f + 1) * w * h) }
            }
            val ms = System.currentTimeMillis() - t0
            val entry = Gallery.saveVideo(ctx, frames, w, h, j.prompt, j.seed, plan.steps, ms, j.sampler, j.scheduler, j.loras)
            return@withContext Result(Bitmap.createBitmap(frames[0], w, h, Bitmap.Config.ARGB_8888), entry, ms)
        }
        val px = when (j.model) {
            "moss", "moss-base" -> {
                // either may draw on the graphics chip, with the same guidance as on the AI chip
                val base = j.model == "moss-base"
                val gpu = if (base) GpuEngine.useForMossBase(ctx) else GpuEngine.useForMoss(ctx)
                val store = if (base) ModelStore.MOSS_BASE else ModelStore.MOSS
                val g = resolvedGuidance(j.model, j.guidance)
                // each download lists the reader; one copy is kept and the others borrow it (SharedFiles)
                val (cond, unc) = MossReader.read(ctx, if (gpu) store.gpu!! else store, j.prompt,
                    MossReader.secondPrompt(g, j.negative), aiChip = Chip.supported)
                if (gpu) {
                    Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                    GpuEngine.mossGenerate(ctx, cond, j.seed, plan, p, loras, g, unc,
                        if (base) GpuEngine.mossBaseDir(ctx) else GpuEngine.weightsDir(ctx))
                } else { ai(); npuModelLoras(ctx, j.model, loras); Engine.mossGenerate(cond, unc, j.seed, g, p) }
            }
            "ideogram" -> {   // either chip, with the same guidance and LoRAs; a picture to edit is optional
                val e = src?.let { guidePixels(it, w, h) }
                val gpu = GpuEngine.useForIdeogram(ctx)
                // each download lists the reader; one copy is kept and the others borrow it (SharedFiles)
                val store = if (gpu) ModelStore.IDEOGRAM.gpu!! else ModelStore.IDEOGRAM
                val feats = IdeogramReader.read(ctx, store, j.prompt, aiChip = Chip.supported)
                val g = resolvedGuidance(j.model, j.guidance)
                val neg = if (g > 1f) IdeogramReader.readNegative(ctx, store, j.negative, aiChip = Chip.supported) else null
                if (gpu) {
                    Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                    GpuEngine.ideogramGenerate(ctx, feats, e, j.seed, plan, w, h, p, loras, g, neg)
                } else {
                    ai(); npuModelLoras(ctx, "ideogram", loras); Engine.setGuidance(g, null, neg, null)
                    Engine.ideogramGenerate(feats, e, j.seed, p)
                        ?.also { android.util.Log.i("anima", "ideogram times: " + Engine.ideogramTimes().joinToString { "%.0f".format(it) }) }
                }
                    // an edit: what it did not mean to change comes back from the original (Ideogram's snapback)
                    ?.let { px -> if (e != null) Snapback.apply(px, e, w, h) else px }
            }
            "fibo" -> {
                val e = src?.let { guidePixels(it, w, h) } ?: error("Fibo only edits pictures: choose a picture to edit")
                if (GpuEngine.useForFibo(ctx)) {
                    Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                    GpuEngine.fiboGenerate(ctx, j.prompt, j.seed, e, plan, p, loras, resolvedGuidance(j.model, j.guidance), j.negative)
                } else { ai(); npuModelLoras(ctx, "fibo", loras); guide(j) { QwenImageTokens.encodeFibo(it) }; Engine.fiboGenerate(QwenImageTokens.encodeFibo(j.prompt), j.seed, e, p) }
            }
            "qwen" -> if (GpuEngine.useForQwen(ctx)) {
                if (src != null) error("Editing with Qwen-Image needs the AI-chip version: the graphics-chip version only draws from text")
                Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                QwenImageTokens.init(GpuEngine.qwenDir(ctx))   // the graphics download carries its own word list
                val g = resolvedGuidance(j.model, j.guidance)
                GpuEngine.qwenGenerate(ctx, QwenImageTokens.encode(j.prompt, false), j.seed, w, h, plan, p, loras, g,
                    if (g > 1f) QwenImageTokens.encode(j.negative.trim(), false) else null)
            } else {
                val e = if (ModelStore.QWEN.installed(ctx) == "small") null else src?.let { guidePixels(it, w, h) }
                ai()
                val qd = ModelStore.QWEN.modelDir(ctx)
                npuModelLoras(ctx, "qwen", loras, if (j.qwenDrawing == "noctq") File(qd, NOCTQ_DIR) else qd)
                if (e == null) guide(j) { QwenImageTokens.encode(it, false) }   // no guidance for edits: see guidanceSpec
                Engine.qwenGenerate(QwenImageTokens.encode(j.prompt, e != null), j.seed, w, h, e, p)
            }
            "klein" -> if (GpuEngine.useForKlein(ctx)) {
                Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                KleinTokens.init(GpuEngine.kleinDir(ctx))   // the graphics download carries its own word list
                val g = resolvedGuidance(j.model, j.guidance)
                GpuEngine.kleinGenerate(ctx, KleinTokens.encode(j.prompt), j.seed, plan, w, h, src?.let { guidePixels(it, w, h) }, p, loras,
                    g, if (g > 1f) KleinTokens.encode(j.negative.trim()) else null)
            } else { ai(); npuModelLoras(ctx, "klein", loras); guide(j) { KleinTokens.encode(it) }; Engine.kleinGenerate(KleinTokens.encode(j.prompt), j.seed, plan.steps, w, h, src?.let { guidePixels(it, w, h) }, p) }
            "krea" -> {
                if (src != null) error("Krea only draws from text: clear the picture to edit")
                if (GpuEngine.useForKrea(ctx)) {
                    Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                    KreaTokens.init(GpuEngine.kreaDir(ctx))   // the graphics download carries its own word list
                    val g = resolvedGuidance(j.model, j.guidance)
                    GpuEngine.kreaGenerate(ctx, KreaTokens.encode(j.prompt), j.seed, w, h, plan, p, loras, g,
                        if (g > 1f) KreaTokens.encode(j.negative.trim()) else null)
                } else { ai(); npuModelLoras(ctx, "krea", loras); guide(j) { KreaTokens.encode(it) }; Engine.kreaGenerate(KreaTokens.encode(j.prompt), j.seed, w, h, p) }
            }
            else -> if (GpuEngine.useForAnima(ctx)) {
                if (src != null) error("Guide pictures need Anima on the AI chip")
                Engines.release()   // whatever the AI chip still holds: the graphics chip needs the memory
                Tokens.init(GpuEngine.animaDir(ctx))   // the graphics download carries its own word lists
                val t = Tokens.encode(j.prompt)
                val g = resolvedGuidance(j.model, j.guidance)
                GpuEngine.animaGenerate(ctx, t.qwen, t.t5, t.t5Weights, j.seed, plan, w, h, p, loras, g,
                    if (g > 1f) Tokens.encode(j.negative.trim()) else null)
            } else {
                val t = Tokens.encode(j.prompt)
                ai()
                // LoRAs on the AI chip: laid into the download's LoRA slots, handed over for this drawing only
                val tPack = System.currentTimeMillis()
                val slots = if (loras.none { it.second != 0f }) null else {
                    val sl = Lora.npuSlots(ModelStore.ANIMA.modelDir(ctx)) ?: error(Loras.refusal("anima", false)!!)
                    // the same LoRAs at the same strengths as last time: the slots made then
                    val key = "${sl.rank} ${sl.cuts} ${sl.s} " + loras.joinToString { (f, st) -> "${f.absolutePath}:${f.length()}:${f.lastModified()}:$st" }
                    npuSlotsCache?.takeIf { it.first == key }?.second ?: try {
                        npuSlotsCache = null   // let the old buffers go before making new ones
                        Lora.packNpu(loras.map { (f, st) -> Lora.scan(f, LoraModels.ANIMA) to st.toDouble() }, sl)
                            .also { npuSlotsCache = key to it }
                    } catch (e: IllegalArgumentException) { error(e.message ?: "This LoRA does not fit Anima") }
                }
                if (slots == null) npuSlotsCache = null
                if (slots != null) android.util.Log.i("anima", "LoRA slots ready in ${System.currentTimeMillis() - tPack} ms")
                Engine.setLoras(slots)?.let { error(it) }
                val g = resolvedGuidance(j.model, j.guidance)
                if (g > 1f) Tokens.encode(j.negative.trim()).let { n -> Engine.setGuidance(g, n.qwen, n.t5Weights, n.t5) }
                Engine.generate(t.qwen, t.t5, t.t5Weights, j.seed, plan.steps, w, h, src?.let { guidePixels(it, w, h) },
                    j.guideStrength, j.guideEnd, null, p)
                    .also { Engine.lastTimes().let { t -> android.util.Log.i("anima", "times: " + t.joinToString { "%.0f".format(it) }) } }
            }
        } ?: error(Engine.lastError())
        var bmp = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
        // Settings: "Upscale every new picture" (skipped without Anima, which holds the upscaler)
        if (Upscaler.auto(ctx) && Upscaler.available(ctx)) bmp = Upscaler.upscale(ctx, bmp)
        val ms = System.currentTimeMillis() - t0
        // the gallery's Edits filter: a picture made from another one by an editing model (Anima's guide picture only
        // guides the layout, so that drawing stays a Picture)
        val kind = if (j.sourceFile != null && j.model in setOf("klein", "qwen", "fibo", "ideogram")) "edit" else "picture"
        val entry = Gallery.save(ctx, bmp, j.prompt, j.seed, plan.steps, ms, kind, j.sampler, j.scheduler, j.loras)
        Result(bmp, entry, ms)
    }
}
