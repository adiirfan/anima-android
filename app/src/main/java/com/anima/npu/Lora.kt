package com.anima.npu

import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A user's LoRA (.safetensors): finds which model it is for (LoraModels), checks its layers against that model, and
 * turns them into what each chip takes. The graphics engines get a simple file of the layers in their own tables;
 * Anima's AI-chip build would take two packed inputs per piece ("slots": every layer computes W x + (x A) B).
 * Both use the strength the user picked; layers the engines have no place for (the modulation, the prompt adapter)
 * are counted and left out.
 */
object Lora {
    /** One tensor of a .safetensors file: where its numbers are, counted from the start of the data. */
    class Entry(val dtype: String, val shape: List<Long>, val begin: Long, val end: Long)

    /** Anima's layers whose output goes straight into the residual stream: its AI-chip build scales those by 1/S. */
    private val TO_RESIDUAL = setOf("self_attn_output_proj", "cross_attn_output_proj", "mlp_layer2")
    /** The AI-chip slots' rows of A and columns of B per Anima block. */
    val SLOT_ROWS = LoraModels.ANIMA.layers.sumOf { it.inputs }
    val SLOT_COLS = LoraModels.ANIMA.layers.sumOf { it.outputs }

    class Layer(val block: Int, val spec: LayerSpec, val rank: Int, val alpha: Double, val down: Entry, val up: Entry) {
        /** The layer's name inside a block, kohya style ("self_attn_q_proj"). */
        val name get() = spec.path.substringAfter("{i}.").replace('.', '_')
    }

    class Found(val file: File, val dataStart: Long, val model: ModelSpec, val layers: List<Layer>, val skipped: Int) {
        val maxRank get() = layers.maxOf { it.rank }
    }

    // ---- reading .safetensors ----

    private val SIZES = mapOf("F64" to 8, "F32" to 4, "F16" to 2, "BF16" to 2, "I64" to 8, "I32" to 4, "I16" to 2,
        "I8" to 1, "U8" to 1, "BOOL" to 1, "F8_E4M3" to 1, "F8_E5M2" to 1)

    private fun notSafetensors(): Nothing = throw IllegalArgumentException("This is not a .safetensors LoRA file, or it is damaged.")

    /** The file's tensors by name, and where their data starts. */
    fun header(f: File): Pair<Map<String, Entry>, Long> {
        val len = f.length()
        if (len < 10) notSafetensors()
        RandomAccessFile(f, "r").use { raf ->
            val b8 = ByteArray(8); raf.readFully(b8)
            val n = ByteBuffer.wrap(b8).order(ByteOrder.LITTLE_ENDIAN).long
            if (n < 2 || n > 100_000_000 || n > len - 8) notSafetensors()
            val hb = ByteArray(n.toInt()); raf.readFully(hb)
            val json = try { JSONObject(String(hb, Charsets.UTF_8)) } catch (e: Exception) { notSafetensors() }
            val start = 8 + n
            val out = HashMap<String, Entry>()
            for (k in json.keys()) {
                if (k == "__metadata__") continue
                val o = json.optJSONObject(k) ?: notSafetensors()
                val dtype = o.optString("dtype"); val size = SIZES[dtype] ?: notSafetensors()
                val sh = o.optJSONArray("shape") ?: notSafetensors()
                val shape = (0 until sh.length()).map { sh.getLong(it) }
                val offs = o.optJSONArray("data_offsets") ?: notSafetensors()
                if (offs.length() != 2) notSafetensors()
                val b = offs.getLong(0); val e = offs.getLong(1)
                val count = shape.fold(1L) { a, x -> a * x }
                if (b < 0 || e < b || e > len - start || e - b != count * size) notSafetensors()
                out[k] = Entry(dtype, shape, b, e)
            }
            return out to start
        }
    }

    private fun half(h: Int): Float {
        val s = (h shr 15) and 1; val e = (h shr 10) and 0x1f; val m = h and 0x3ff
        val v = when (e) {
            0 -> m / 1024f * 2f.pow(-14)
            31 -> if (m == 0) Float.POSITIVE_INFINITY else Float.NaN
            else -> (1 + m / 1024f) * 2f.pow(e - 15)
        }
        return if (s == 1) -v else v
    }
    private fun Float.pow(p: Int) = Math.pow(this.toDouble(), p.toDouble()).toFloat()

    /** A tensor's numbers as floats (the number types LoRA files use). */
    fun floats(raf: RandomAccessFile, dataStart: Long, e: Entry): FloatArray {
        val bytes = ByteArray((e.end - e.begin).toInt())
        raf.seek(dataStart + e.begin); raf.readFully(bytes)
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val n = (e.shape.fold(1L) { a, x -> a * x }).toInt()
        return when (e.dtype) {
            "F32" -> FloatArray(n) { bb.getFloat(it * 4) }
            "F16" -> FloatArray(n) { half(bb.getShort(it * 2).toInt() and 0xffff) }
            "BF16" -> FloatArray(n) { Float.fromBits((bb.getShort(it * 2).toInt() and 0xffff) shl 16) }
            "F64" -> FloatArray(n) { bb.getDouble(it * 8).toFloat() }
            "I64" -> FloatArray(n) { bb.getLong(it * 8).toFloat() }
            "I32" -> FloatArray(n) { bb.getInt(it * 4).toFloat() }
            else -> throw IllegalArgumentException("This LoRA stores its numbers as ${e.dtype}, which the app cannot read yet.")
        }
    }

    // ---- finding the layers ----

    private val SUFFIX = Regex("""^(.+)\.(lora_A\.weight|lora_B\.weight|lora_down\.weight|lora_up\.weight|alpha)$""")
    private val PREFIXES = listOf("base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "unet.")
    private val OTHER_TYPES = listOf(Regex("""\.lokr_""") to "LoKr", Regex("""\.hada_""") to "LoHa",
        Regex("""\.dora_scale$""") to "DoRA", Regex("""\.oft_""") to "OFT", Regex("""\.lora_mid\.""") to "LoCon",
        Regex("""\.diff(_b)?$""") to "a full-weight difference")

    /** Every name a model's layers go by in LoRA files (kohya "lora_unet_" + path with "_", the dotted path, aliases). */
    private val names = java.util.WeakHashMap<ModelSpec, Map<String, Pair<LayerSpec, Int>>>()
    private fun namesOf(m: ModelSpec): Map<String, Pair<LayerSpec, Int>> = synchronized(names) {
        names.getOrPut(m) {
            val out = HashMap<String, Pair<LayerSpec, Int>>()
            for (spec in m.layers) for (i in 0 until spec.count) for (path in listOf(spec.path) + spec.aliases) {
                val p = path.replace("{i}", i.toString())
                out[p] = spec to i
                out["lora_unet_" + p.replace('.', '_')] = spec to i
            }
            out
        }
    }
    private fun lookup(m: ModelSpec, base: String): Pair<LayerSpec, Int>? {
        val n = namesOf(m)
        n[base]?.let { return it }
        val stripped = PREFIXES.firstOrNull { base.startsWith(it) }?.let { base.removePrefix(it) } ?: return null
        return n[stripped]
    }

    private class Parts { var down: Entry? = null; var up: Entry? = null; var alpha: Entry? = null }

    /** The file's LoRA layers by name (the key without its ending), refusing the LoRA types that cannot be added. */
    private fun parts(tensors: Map<String, Entry>): Map<String, Parts> {
        for (k in tensors.keys) for ((mark, type) in OTHER_TYPES)
            if (mark.containsMatchIn(k)) throw IllegalArgumentException("This is a $type file. The app can only use plain LoRAs.")
        val out = LinkedHashMap<String, Parts>()
        for ((k, e) in tensors) {
            val m = SUFFIX.find(k) ?: continue
            val p = out.getOrPut(m.groupValues[1]) { Parts() }
            when (m.groupValues[2]) {
                "lora_down.weight", "lora_A.weight" -> p.down = e
                "lora_up.weight", "lora_B.weight" -> p.up = e
                else -> p.alpha = e
            }
        }
        return out.filterValues { it.down != null || it.up != null }
    }

    /** [parts] read against [m]: its layers (sizes checked; throws on a mismatch) and how many it leaves out. */
    private fun against(m: ModelSpec, parts: Map<String, Parts>, f: File, start: Long, raf: RandomAccessFile): Found {
        val layers = ArrayList<Layer>(); var skipped = 0
        for ((base, p) in parts) {
            val hit = lookup(m, base)
            if (hit == null) { skipped++; continue }
            val (s, block) = hit
            val where = "Block $block ${s.path.substringAfter("{i}.")}"
            val down = p.down ?: throw IllegalArgumentException("$where has only half of its LoRA (no down part).")
            val up = p.up ?: throw IllegalArgumentException("$where has only half of its LoRA (no up part).")
            if (down.shape.size != 2 || up.shape.size != 2) throw IllegalArgumentException("$where is not a plain LoRA layer.")
            val r = down.shape[0].toInt()
            if (down.shape[1] != s.inputs.toLong()) throw IllegalArgumentException(
                "$where has ${down.shape[1]} inputs here, but ${m.title}'s has ${s.inputs}: this LoRA was made for a different model.")
            if (up.shape[0] != s.outputs.toLong()) throw IllegalArgumentException(
                "$where has ${up.shape[0]} outputs here, but ${m.title}'s has ${s.outputs}: this LoRA was made for a different model.")
            if (up.shape[1] != r.toLong() || r < 1 || r > 1024) throw IllegalArgumentException("$where: its two halves do not fit together.")
            val alpha = p.alpha?.let { a ->
                if (a.shape.fold(1L) { x, y -> x * y } != 1L) throw IllegalArgumentException("$where has an odd alpha.")
                floats(raf, start, a)[0].toDouble()
            } ?: r.toDouble()
            layers.add(Layer(block, s, r, alpha, down, up))
        }
        if (layers.isEmpty()) throw IllegalArgumentException("This file has no layers ${m.title} can use.")
        val order = m.layers.withIndex().associate { it.value to it.index }
        layers.sortWith(compareBy({ it.block }, { order[it.spec] }))
        return Found(f, start, m, layers, skipped)
    }

    /** Reads [f]'s layer list against model [m] (the numbers are read later, a layer at a time). */
    fun scan(f: File, m: ModelSpec): Found {
        val (tensors, start) = header(f)
        val p = parts(tensors)
        return RandomAccessFile(f, "r").use { against(m, p, f, start, it) }
    }

    /**
     * Which model [f] is for: the one that takes the most of its layers (the first in the app's order on a tie). A
     * model whose names match but whose sizes do not is out; when that leaves none, its size message is the reason.
     */
    fun detect(f: File): Pair<ModelSpec, Found> {
        val (tensors, start) = header(f)
        val p = parts(tensors)
        RandomAccessFile(f, "r").use { raf ->
            var best: Found? = null; var why: Pair<Int, String>? = null
            for (m in LoraModels.ALL) {
                val hits = p.keys.count { lookup(m, it) != null }
                if (hits == 0) continue
                try {
                    val found = against(m, p, f, start, raf)
                    if (best == null || found.layers.size > best.layers.size) best = found
                } catch (e: IllegalArgumentException) {
                    if (why == null || hits > why.first) why = hits to (e.message ?: "")
                }
            }
            best?.let { return it.model to it }
            throw IllegalArgumentException(why?.second
                ?: "This LoRA doesn't match any model in the app. It may be made for a different model, or another version of one.")
        }
    }

    /** Reads [f]'s layer list for whichever model it is for. */
    fun scan(f: File): Found = detect(f).second

    // ---- what the chips take ----

    /**
     * The graphics engines' LoRA file for a set of LoRAs of model [m], each with its strength: "ULORA01\n", int32
     * count, then per entry int32 name length, name (the engine's table, "3.sa_qkv"), int32 first row, rank, rows,
     * inputs, float down[rank][inputs], float up[rows][rank]. One entry per place a layer lands (a table, its first
     * row, which of the layer's rows and input columns): the layer's rows put in the engine's order, zeros between.
     * Several LoRAs on the same place become one entry of their ranks added up (downs stacked, ups side by side, each
     * up times alpha / rank * its strength), which adds exactly their sum. A strength of 0 leaves that LoRA out.
     */
    fun writeGpu(m: ModelSpec, set: List<Pair<Found, Double>>, out: File) {
        val used = set.filter { it.second != 0.0 }
        require(used.all { it.first.model.id == m.id }) { "every LoRA of a drawing must be for ${m.title}" }
        val rafs = used.map { RandomAccessFile(it.first.file, "r") }
        try {
            val order = m.layers.withIndex().associate { it.value to it.index }
            // (block, layer, target) -> the parts on it, in the set's order: (which LoRA, its layer)
            val groups = java.util.TreeMap<Triple<Int, Int, Int>, MutableList<Pair<Int, Layer>>>(
                compareBy<Triple<Int, Int, Int>>({ it.first }, { it.second }, { it.third }))
            used.forEachIndexed { i, (f, _) ->
                for (l in f.layers) for (ti in l.spec.targets.indices)
                    groups.getOrPut(Triple(l.block, order[l.spec]!!, ti)) { ArrayList() }.add(i to l)
            }
            BufferedOutputStream(FileOutputStream(out), 1 shl 20).use { os ->
                fun ints(vararg v: Int) {
                    val b = ByteBuffer.allocate(4 * v.size).order(ByteOrder.LITTLE_ENDIAN); v.forEach { b.putInt(it) }; os.write(b.array())
                }
                fun floats(v: FloatArray) {
                    val b = ByteBuffer.allocate(4 * v.size).order(ByteOrder.LITTLE_ENDIAN); v.forEach { b.putFloat(it) }; os.write(b.array())
                }
                os.write("ULORA01\n".toByteArray())
                ints(groups.size)
                for ((place, parts) in groups) {
                    val spec = m.layers[place.second]; val t = spec.targets[place.third]
                    val s0 = t.srcFrom; val s1 = if (t.srcTo < 0) spec.outputs else t.srcTo
                    val c0 = t.colFrom; val c1 = if (t.colTo < 0) spec.inputs else t.colTo
                    val k = c1 - c0; val rows = t.perm.span(s1 - s0)
                    val rank = parts.sumOf { it.second.rank }
                    val name = t.table.replace("{i}", (place.first + t.block).toString()).toByteArray()
                    ints(name.size); os.write(name)
                    ints(t.row, rank, rows, k)
                    val down = FloatArray(rank * k); val up = FloatArray(rows * rank)
                    var r0 = 0
                    for ((i, l) in parts) {
                        val d = floats(rafs[i], used[i].first.dataStart, l.down)
                        val u = floats(rafs[i], used[i].first.dataStart, l.up)
                        val scale = (l.alpha / l.rank * used[i].second).toFloat()
                        for (j in 0 until l.rank) System.arraycopy(d, j * spec.inputs + c0, down, (r0 + j) * k, k)
                        for (o in s0 until s1) {
                            val e = t.perm.dest(o - s0, m.headDim, s1 - s0)
                            for (j in 0 until l.rank) up[e * rank + r0 + j] = u[o * l.rank + j] * scale
                        }
                        r0 += l.rank
                    }
                    floats(down); floats(up)
                }
            }
        } finally { rafs.forEach { it.close() } }
    }

    /**
     * About how much graphics-chip memory the engines take for [set] on [m] (strength 0 left out): per engine table,
     * one fp16 A (rank x inputs) and one fp16 B over the rows the LoRAs reach (rank x rows), the rank of all the parts on
     * it padded to 16 as the engines do.
     */
    fun gpuBytes(m: ModelSpec, set: List<Pair<Found, Double>>): Long {
        class T(var rank: Int = 0, var rows: Int = 0, var k: Int = 0)
        val tables = HashMap<String, T>()
        for ((f, st) in set) {
            if (st == 0.0) continue
            for (l in f.layers) for (t in l.spec.targets) {
                val s0 = t.srcFrom; val s1 = if (t.srcTo < 0) l.spec.outputs else t.srcTo
                val c0 = t.colFrom; val c1 = if (t.colTo < 0) l.spec.inputs else t.colTo
                val e = tables.getOrPut(t.table.replace("{i}", (l.block + t.block).toString())) { T() }
                e.rank += l.rank; e.rows = maxOf(e.rows, t.row + t.perm.span(s1 - s0)); e.k = c1 - c0
            }
        }
        return tables.values.sumOf { val r = (it.rank + 15) / 16 * 16L; 2L * (r * it.rows + r * it.k) }
    }

    /** A set of LoRAs, all for the same model. */
    fun writeGpu(set: List<Pair<Found, Double>>, out: File) = writeGpu(set.first().first.model, set, out)

    /** One LoRA at [strength]. */
    fun writeGpu(found: Found, strength: Double, out: File) = writeGpu(found.model, listOf(found to strength), out)

    /**
     * The AI chip's two LoRA inputs for blocks [lo, hi) built with slots of [rank]: la (blocks x [SLOT_ROWS], rank),
     * every layer's down transposed and stacked by rows; lb (rank, blocks x [SLOT_COLS]), every up transposed and
     * stacked by columns, times alpha / rank * [strength] (and / [s], the build's residual scale, for layers that write
     * straight into the residual). Unused rows and columns stay zero.
     */
    fun packSlots(found: Found, lo: Int, hi: Int, rank: Int, strength: Double, s: Double): Pair<FloatArray, FloatArray> {
        found.maxRank.let { if (it > rank) throw IllegalArgumentException(
            "This LoRA has rank $it, and the AI-chip files take at most rank $rank. Use the graphics chip for it.") }
        val nb = hi - lo
        val cols = nb * SLOT_COLS
        val la = FloatArray(nb * SLOT_ROWS * rank)
        val lb = FloatArray(rank * cols)
        RandomAccessFile(found.file, "r").use { raf ->
            for (l in found.layers) {
                if (l.block < lo || l.block >= hi) continue
                val j = l.block - lo
                val at = LoraModels.ANIMA.layers.indexOf(l.spec)
                require(at >= 0) { "the AI-chip slots are Anima's" }
                val ra = j * SLOT_ROWS + LoraModels.ANIMA.layers.take(at).sumOf { it.inputs }
                val cb = j * SLOT_COLS + LoraModels.ANIMA.layers.take(at).sumOf { it.outputs }
                val sp = l.spec
                val down = floats(raf, found.dataStart, l.down)   // (r, in)
                val up = floats(raf, found.dataStart, l.up)       // (out, r)
                val scale = (l.alpha / l.rank * strength / (if (l.name in TO_RESIDUAL) s else 1.0)).toFloat()
                for (r in 0 until l.rank) {
                    for (k in 0 until sp.inputs) la[(ra + k) * rank + r] = down[r * sp.inputs + k]
                    for (o in 0 until sp.outputs) lb[r * cols + cb + o] = up[o * l.rank + r] * scale
                }
            }
        }
        return la to lb
    }
    /**
     * The LoRA slots of an Anima AI-chip download, from the lora_slots.json beside its pieces ([rank] of the slots,
     * [cuts]: the blocks each piece holds, [s]: the build's residual scale), or null when the download has none.
     */
    class NpuSlots(val rank: Int, val cuts: List<Int>, val s: Double)

    fun npuSlots(dir: File): NpuSlots? {
        val f = File(dir, "lora_slots.json")
        if (!f.isFile) return null
        return try {
            val o = JSONObject(f.readText())
            val c = o.getJSONArray("cuts")
            NpuSlots(o.getInt("rank"), List(c.length()) { c.getInt(it) }, o.optDouble("s", 256.0))
        } catch (e: Exception) { null }
    }

    /** A float as fp16 bits (round to nearest even), as the AI chip takes the slots. */
    fun half(v: Float): Short {
        val b = java.lang.Float.floatToRawIntBits(v)
        val sign = (b ushr 16) and 0x8000
        val exp = (b ushr 23) and 0xff
        var man = b and 0x7fffff
        if (exp == 0xff) return (sign or 0x7c00 or (if (man != 0) 0x200 else 0)).toShort()
        val e = exp - 127 + 15
        if (e >= 0x1f) return (sign or 0x7c00).toShort()
        if (e <= 0) {
            if (e < -10) return sign.toShort()
            man = man or 0x800000
            val shift = 14 - e
            var h = man ushr shift
            val rem = man and ((1 shl shift) - 1); val halfway = 1 shl (shift - 1)
            if (rem > halfway || (rem == halfway && (h and 1) != 0)) h++
            return (sign or h).toShort()
        }
        var h = (e shl 10) or (man ushr 13)
        val rem = man and 0x1fff
        if (rem > 0x1000 || (rem == 0x1000 && (h and 1) != 0)) h++
        return (sign or h).toShort()
    }

    /**
     * Anima's LoRA slots for every AI-chip piece, ready for Engine.setLoras: [A0, B0, A1, B1, ...] as fp16 direct
     * buffers laid out as [packSlots] does. Several LoRAs sit side by side in the rank (each layer's ranks add up);
     * more than the slots hold is refused. Strength 0 is left out.
     */
    fun packNpu(set: List<Pair<Found, Double>>, slots: NpuSlots): Array<ByteBuffer> {
        val used = set.filter { it.second != 0.0 }
        val rank = slots.rank
        val layers = LoraModels.ANIMA.layers
        // each (block, layer)'s ranks together
        val sum = HashMap<Long, Int>()
        for ((f, _) in used) for (l in f.layers) {
            val key = l.block * 64L + layers.indexOf(l.spec)
            sum[key] = (sum[key] ?: 0) + l.rank
        }
        sum.values.maxOrNull()?.let { if (it > rank) throw IllegalArgumentException(
            (if (used.size > 1) "These LoRAs together have" else "This LoRA has") +
            " rank $it, and Anima on the AI chip takes at most $rank. Use fewer LoRAs, or draw Anima on the graphics chip.") }
        val out = ArrayList<ByteBuffer>()
        val start = HashMap<Long, Int>()
        val rafs = used.map { RandomAccessFile(it.first.file, "r") }
        try {
            for ((lo, hi) in slots.cuts.zipWithNext()) {
                val nb = hi - lo
                val cols = nb * SLOT_COLS
                val a = ShortArray(nb * SLOT_ROWS * rank); val b = ShortArray(rank * cols)
                used.forEachIndexed { i, (found, strength) ->
                    for (l in found.layers) {
                        if (l.block < lo || l.block >= hi) continue
                        val j = l.block - lo
                        val at = layers.indexOf(l.spec)
                        val key = l.block * 64L + at
                        val r0 = start[key] ?: 0
                        start[key] = r0 + l.rank
                        val ra = j * SLOT_ROWS + layers.take(at).sumOf { it.inputs }
                        val cb = j * SLOT_COLS + layers.take(at).sumOf { it.outputs }
                        val sp = l.spec
                        val down = floats(rafs[i], found.dataStart, l.down)   // (r, in)
                        val up = floats(rafs[i], found.dataStart, l.up)       // (out, r)
                        val scale = (l.alpha / l.rank * strength / (if (l.name in TO_RESIDUAL) slots.s else 1.0)).toFloat()
                        for (r in 0 until l.rank) {
                            for (k in 0 until sp.inputs) a[(ra + k) * rank + r0 + r] = half(down[r * sp.inputs + k])
                            val row = (r0 + r) * cols + cb
                            for (o in 0 until sp.outputs) b[row + o] = half(up[o * l.rank + r] * scale)
                        }
                    }
                }
                for (arr in listOf(a, b)) out += ByteBuffer.allocateDirect(arr.size * 2).order(ByteOrder.nativeOrder())
                    .also { it.asShortBuffer().put(arr) }
            }
        } finally { rafs.forEach { it.close() } }
        return out.toTypedArray()
    }

    /**
     * The LoRA slots of another model's AI-chip download (lora_slots.json version 2, beside its pieces): the [rank], and
     * per drawing piece (its number = the one in its file name, part3.bin -> 3) the LoRA layers it holds, in order, as
     * (layer path as in [LoraModels], block). Each piece maps the slots onto its own weights, so they are packed in
     * the LoRA file's layout with no per-model scales.
     */
    class NpuLayout(val rank: Int, val pieces: List<Pair<Int, List<Pair<String, Int>>>>)

    fun npuLayout(dir: File): NpuLayout? {
        val f = File(dir, "lora_slots.json")
        if (!f.isFile) return null
        return try {
            val o = JSONObject(f.readText())
            if (o.optInt("version", 1) != 2) return null
            val p = o.getJSONObject("pieces")
            // a file name without a number (Fibo's fprep.bin) has its number in "ids"
            val ids = o.optJSONObject("ids")
            val pieces = p.keys().asSequence().map { name ->
                val e = p.getJSONArray(name)
                val n = ids?.optInt(name, -1)?.takeIf { it >= 0 }
                    ?: Regex("\\d+").find(name)?.value?.toInt() ?: error("piece $name has no number")
                n to List(e.length()) { i -> e.getJSONArray(i).let { it.getString(0) to it.getInt(1) } }
            }.sortedBy { it.first }.toList()
            NpuLayout(o.getInt("rank"), pieces)
        } catch (e: Exception) { null }
    }

    /**
     * The slots of every piece for [set] (LoRA, strength), ready for Engine.setModelLoras: the piece numbers, and
     * [A, B] per piece as fp16 direct buffers (A: rows = the piece's layers' inputs one after another x rank; B: rank x
     * their outputs). Several LoRAs sit side by side in the rank; more than the slots hold is refused.
     */
    /**
     * The slots of every piece of [lay] for [set]: [A0, B0, A1, B1, ...] as fp16 buffers for Engine.setModelLoras.
     * With [scratch], the buffers are mapped from that file (removed again once mapped) instead of taken from the
     * app's Java memory, which on Android also holds direct buffers: a rank-128 Ideogram set is ~1.1 GB, more than
     * that memory's 512 MB.
     */
    fun packNpuLayout(set: List<Pair<Found, Double>>, lay: NpuLayout, model: ModelSpec, scratch: File? = null): Pair<IntArray, Array<ByteBuffer>> {
        val used = set.filter { it.second != 0.0 }
        val rank = lay.rank
        val spec = model.layers.associateBy { it.path }
        val sum = HashMap<Pair<String, Int>, Int>()
        for ((f, _) in used) for (l in f.layers) { val k = l.spec.path to l.block; sum[k] = (sum[k] ?: 0) + l.rank }
        sum.values.maxOrNull()?.let { if (it > rank) throw IllegalArgumentException(
            (if (used.size > 1) "These LoRAs together have" else "This LoRA has") +
            " rank $it, and ${model.title} on the AI chip takes at most $rank. Use fewer LoRAs, or " +
            if (model.gpuBuild) "draw ${model.title} on the graphics chip." else "ones of lower rank.") }
        val out = ArrayList<ByteBuffer>()
        // each piece's A and B sizes in values, for the scratch file's layout
        val sizes = lay.pieces.flatMap { (_, entries) ->
            var rows = 0L; var cols = 0L
            for (e in entries) spec[e.first]?.let { rows += it.inputs; cols += it.outputs }
            listOf(rows * rank, rank * cols)
        }
        val maps = scratch?.let { mapScratch(it, sizes) }
        val rafs = used.map { RandomAccessFile(it.first.file, "r") }
        try {
            for ((_, entries) in lay.pieces) {
                // where each (layer, block) region starts
                val at = HashMap<Pair<String, Int>, Pair<Int, Int>>()
                var rows = 0; var cols = 0
                for (e in entries) {
                    val sp = spec[e.first] ?: throw IllegalArgumentException("This ${model.title} download has a LoRA layer the app does not know: ${e.first}")
                    at[e] = rows to cols; rows += sp.inputs; cols += sp.outputs
                }
                val a = ShortArray(rows * rank); val b = ShortArray(rank * cols)
                val start = HashMap<Pair<String, Int>, Int>()
                used.forEachIndexed { i, (found, strength) ->
                    for (l in found.layers) {
                        val key = l.spec.path to l.block
                        val (ra, cb) = at[key] ?: continue
                        val r0 = start[key] ?: 0
                        start[key] = r0 + l.rank
                        val sp = l.spec
                        val down = floats(rafs[i], found.dataStart, l.down)   // (r, in)
                        val up = floats(rafs[i], found.dataStart, l.up)       // (out, r)
                        val scale = (l.alpha / l.rank * strength).toFloat()
                        for (r in 0 until l.rank) {
                            for (k in 0 until sp.inputs) a[(ra + k) * rank + r0 + r] = half(down[r * sp.inputs + k])
                            val row = (r0 + r) * cols + cb
                            for (o in 0 until sp.outputs) b[row + o] = half(up[o * l.rank + r] * scale)
                        }
                    }
                }
                for (arr in listOf(a, b)) out += (maps?.get(out.size) ?: ByteBuffer.allocateDirect(arr.size * 2).order(ByteOrder.nativeOrder()))
                    .also { it.asShortBuffer().put(arr) }
            }
        } finally { rafs.forEach { it.close() } }
        return lay.pieces.map { it.first }.toIntArray() to out.toTypedArray()
    }

    /** Buffers of [sizes] fp16 values each, mapped one after another from [f], which is removed once they are mapped. */
    private fun mapScratch(f: File, sizes: List<Long>): List<ByteBuffer> {
        f.delete()
        return try {
            RandomAccessFile(f, "rw").use { raf ->
                raf.setLength(sizes.sum() * 2)
                var at = 0L
                sizes.map { n -> raf.channel.map(java.nio.channels.FileChannel.MapMode.READ_WRITE, at, n * 2).order(ByteOrder.nativeOrder()).also { at += n * 2 } }
            }
        } finally { f.delete() }
    }
}
