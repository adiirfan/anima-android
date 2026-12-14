package com.anima.npu

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import org.json.JSONObject
import java.io.File
import java.io.InputStream

/**
 * The user's LoRA library (copies of the .safetensors files they added, in the app's own storage, each filed under
 * the model it is for in index.json), and the file the graphics engines read for a drawing's set (engineEnv).
 */
object Loras {
    fun dir(ctx: Context) = File(ctx.filesDir, "loras").apply { mkdirs() }

    /**
     * A LoRA in the library: its [file] name in the folder (its lasting id), the [model] id it is for, how it is
     * shown, its rank, size, and how many of its layers the app uses and leaves out.
     */
    data class LoraInfo(val file: String, val model: String, val title: String, val rank: Int, val bytes: Long,
                        val used: Int, val skipped: Int)

    private const val INDEX = "index.json"
    private val lock = Any()

    private fun loadIndex(d: File): JSONObject = try {
        File(d, INDEX).takeIf { it.isFile }?.let { JSONObject(it.readText()) } ?: JSONObject()
    } catch (e: Exception) { JSONObject() }

    private fun saveIndex(d: File, o: JSONObject) {
        val tmp = File(d, "$INDEX.part")
        tmp.writeText(o.toString())
        if (!tmp.renameTo(File(d, INDEX))) { File(d, INDEX).delete(); tmp.renameTo(File(d, INDEX)) }
    }

    private fun entryFor(f: File, found: Lora.Found, keepTitle: String?) = JSONObject()
        .put("model", found.model.id).put("rank", found.maxRank).put("bytes", f.length()).put("date", f.lastModified())
        .put("used", found.layers.size).put("skipped", found.skipped)
        .apply { if (keepTitle != null) put("title", keepTitle) }

    private fun infoOf(name: String, e: JSONObject) = LoraInfo(name, e.getString("model"),
        e.optString("title").ifEmpty { title(name) }, e.getInt("rank"), e.getLong("bytes"), e.getInt("used"), e.getInt("skipped"))

    /**
     * Every LoRA in [d], in name order. The index there remembers what each file is; a file it does not know, or
     * whose size or date changed, is read again (only its list of layers, which is quick). A file no model takes is
     * left out of the list.
     */
    fun infos(d: File): List<LoraInfo> = synchronized(lock) {
        val idx = loadIndex(d)
        val files = d.listFiles { f -> f.isFile && f.name.endsWith(".safetensors") }?.sortedBy { it.name.lowercase() } ?: emptyList()
        var changed = false
        val out = ArrayList<LoraInfo>()
        for (f in files) {
            val e = idx.optJSONObject(f.name)
            if (e != null && e.optLong("bytes") == f.length() && e.optLong("date") == f.lastModified() && e.has("model")) {
                out.add(infoOf(f.name, e)); continue
            }
            val keep = e?.optString("title")?.ifEmpty { null }
            val found = try { Lora.detect(f).second } catch (x: Exception) {
                if (e != null) { idx.remove(f.name); changed = true }
                continue
            }
            val ne = entryFor(f, found, keep)
            idx.put(f.name, ne); changed = true
            out.add(infoOf(f.name, ne))
        }
        val names = files.map { it.name }.toSet()
        for (k in idx.keys().asSequence().toList()) if (k !in names) { idx.remove(k); changed = true }
        if (changed) saveIndex(d, idx)
        out
    }
    fun infos(ctx: Context) = infos(dir(ctx))

    /** The LoRAs model [model] takes (MOSS Base takes those filed under MOSS-Image). */
    fun forModel(d: File, model: String) = LoraModels.filedUnder(model).let { m -> infos(d).filter { it.model == m } }
    fun forModel(ctx: Context, model: String) = forModel(dir(ctx), model)

    fun file(ctx: Context, name: String): File? = File(dir(ctx), name).takeIf { name.isNotEmpty() && '/' !in name && it.isFile }

    /** How a LoRA is shown when the library has no name for it: its file name without the ending. */
    fun title(name: String) = name.removeSuffix(".safetensors")

    /** How the LoRA in file [name] is shown: the name it was given, else its file name. */
    fun title(d: File, name: String): String = synchronized(lock) {
        loadIndex(d).optJSONObject(name)?.optString("title")?.ifEmpty { null } ?: title(name)
    }
    fun title(ctx: Context, name: String) = title(dir(ctx), name)

    /** Shows the LoRA in [file] as [newTitle] (blank: its file name again). The file keeps its name. */
    fun rename(d: File, file: String, newTitle: String) {
        infos(d)
        synchronized(lock) {
            val idx = loadIndex(d)
            val e = idx.optJSONObject(file) ?: return
            val t = newTitle.trim().take(80)
            if (t.isEmpty() || t == title(file)) e.remove("title") else e.put("title", t)
            saveIndex(d, idx)
        }
    }
    fun rename(ctx: Context, file: String, newTitle: String) = rename(dir(ctx), file, newTitle)

    /**
     * Why a drawing with LoRAs on [model] cannot go ahead, or null when it can: LoRAs are drawn on the graphics chip
     * only (the AI-chip builds have no place for them yet), and only by models whose LoRA layers are all mapped.
     */
    fun refusal(model: String, onGpu: Boolean, npuSlots: Boolean = false): String? {
        val m = LoraModels.byId(model) ?: return "$model can't use LoRAs"
        return refusal(m, onGpu, npuSlots)
    }

    /** The model's AI-chip download has room for LoRAs: Anima's own slots file (Lora.npuSlots), or another model's
     *  layout of them (Lora.npuLayout). */
    fun npuReady(ctx: Context, model: String) =
        if (model == "anima") Lora.npuSlots(ModelStore.ANIMA.modelDir(ctx)) != null
        else LoraModels.byId(model) != null && runCatching { Lora.npuLayout(ModelStore.byId(model).modelDir(ctx)) }.getOrNull() != null

    /** As above for a model's LoRA layers: on the graphics chip, and its engines' LoRA support checked. */
    fun refusal(m: ModelSpec, onGpu: Boolean, npuSlots: Boolean = false): String? {
        if (!onGpu && !npuSlots) return if (m.id == "anima")
            "This Anima download has no room for LoRAs on the AI chip: update Anima on the models page, or switch it to the graphics chip"
            else if (!m.gpuBuild) "This ${m.title} download has no room for LoRAs"
            else "LoRAs need ${m.title} on the graphics chip: switch it on the models page"
        if (!m.ready) return "LoRAs don't work with ${m.title} yet"
        return null
    }

    /** A file name for [display] in [d]: plain characters only, ending .safetensors, never one already there. */
    fun freeName(d: File, display: String): String {
        val base = display.removeSuffix(".safetensors").replace(Regex("[^A-Za-z0-9._-]"), "_").trim('.', '_').ifEmpty { "lora" }.take(80)
        var name = "$base.safetensors"; var n = 2
        while (File(d, name).exists()) name = "$base-${n++}.safetensors"
        return name
    }

    /**
     * Copies [input] (a file called [display]) into [d], checked first: a file no model in the app can use is not
     * kept, and the exception says why. Returns where it was filed.
     */
    fun add(d: File, display: String, input: InputStream): LoraInfo {
        val name = synchronized(lock) { freeName(d, display).also { File(d, it).writeBytes(ByteArray(0)) } }
        val tmp = File(d, "$name.part")
        try {
            input.use { i -> tmp.outputStream().use { o -> i.copyTo(o, 1 shl 20) } }
            Lora.detect(tmp)
            File(d, name).delete()
            if (!tmp.renameTo(File(d, name))) error("Could not save the LoRA")
        } catch (t: Throwable) { File(d, name).delete(); throw t } finally { tmp.delete() }
        return infos(d).first { it.file == name }
    }

    /** Copies the picked file into the library (see the other [add]). */
    fun add(ctx: Context, uri: Uri): LoraInfo {
        val display = ctx.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null } ?: "lora.safetensors"
        return add(dir(ctx), display, ctx.contentResolver.openInputStream(uri) ?: error("Could not open the file"))
    }

    /** Deletes the LoRA in [name] from [d] and forgets it. */
    fun remove(d: File, name: String) {
        if (name.isNotEmpty() && '/' !in name) File(d, name).delete()
        synchronized(lock) {
            val idx = loadIndex(d)
            if (idx.has(name)) { idx.remove(name); saveIndex(d, idx) }
        }
    }

    fun remove(ctx: Context, name: String) = remove(dir(ctx), name)

    /** The files of a job's LoRAs in [d], each with its strength; stops on one no longer in the list. */
    fun resolve(d: File, uses: List<LoraUse>): List<Pair<File, Float>> = uses.map { u ->
        val f = File(d, u.name)
        if (u.name.isEmpty() || '/' in u.name || !f.isFile) throw IllegalStateException("The LoRA \"${title(u.name)}\" is no longer in the app: pick it again")
        f to u.strength
    }
    fun resolve(ctx: Context, uses: List<LoraUse>) = resolve(dir(ctx), uses)

    /** The most graphics-chip memory a drawing's LoRAs may take (Lora.gpuBytes): a guess until it is measured on a phone. */
    const val GPU_LIMIT = 1_500_000_000L

    /**
     * The graphics engines' setting for a drawing with [set] on [model]: the set written to [work]/lora.ulora (every
     * LoRA read against that model; the engine adds them while it draws), or nothing when no LoRA has a strength.
     */
    fun engineEnv(model: String, set: List<Pair<File, Float>>, work: File, limit: Long = GPU_LIMIT): Map<String, String> {
        val used = set.filter { it.second != 0f }
        if (used.isEmpty()) return emptyMap()
        val spec = LoraModels.byId(model) ?: throw IllegalStateException("$model can't use LoRAs")
        val found = used.map { (f, st) ->
            val fd = try { Lora.scan(f, spec) } catch (e: IllegalArgumentException) {
                throw IllegalStateException("The LoRA \"${title(f.name)}\" does not fit ${spec.title}: ${e.message}")
            }
            fd to st.toDouble()
        }
        val need = Lora.gpuBytes(spec, found)
        if (need > limit) throw IllegalStateException("These LoRAs together need about ${(need + 50_000_000) / 100_000_000 / 10.0} GB " +
            "on the graphics chip, more than the ${limit / 100_000_000 / 10.0} GB it can spare. Use fewer LoRAs, or smaller ones.")
        val out = File(work, "lora.ulora")
        Lora.writeGpu(spec, found, out)
        return mapOf("LORA" to out.absolutePath)
    }
}
