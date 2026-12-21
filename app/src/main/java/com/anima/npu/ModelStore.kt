package com.anima.npu

import android.app.DownloadManager
import android.content.Context
import android.net.Uri
import kotlinx.coroutines.delay
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest

/**
 * Downloads the model files from Hugging Face into files/models.
 *
 * The list of files (name, size, sha256) comes from manifest.json in the model repo, so the files can be
 * updated without a new app. Downloads go through Android's DownloadManager: it resumes after network
 * drops, keeps going while the app is in the background, and runs in its own process (opening the
 * neural unit costs our process its hostname lookups, see the Mihon notes). Each file lands as
 * <name>.part, is checked against the manifest, then renamed, so a broken file never reaches the engine.
 */
class ModelStore(
    val id: String, val title: String, val licence: String,
    private val eliteUrl: String,   // the file list for Snapdragon 8 Elite (Hexagon v79)
    private val gen5Url: String?,   // the same for 8 Elite Gen 5 (Hexagon v81); null when not built for it yet
    private val sub: String,  // folder under files/models ("" for Anima, which predates the others)
    private val gpuUrl: String? = null,   // a graphics-chip build (the app's own engine, any phone), if any
    private val onGpu: Boolean = false,   // this store is the graphics-chip build of the model [baseId]
    val baseId: String = id,
    /** The same downloaded files run on either chip (the chat models: llama.cpp reads them on the AI chip or the
     *  graphics chip), so there is no separate graphics-chip download. */
    val sameFilesOnGpu: Boolean = false,
    /** The file lists for the Snapdragon 8 Gen 3 (v75) and 8 Gen 2 (v73), for the models built for them (Anima). */
    private val gen3Url: String? = null,
    private val gen2Url: String? = null,
) {
    /**
     * Where this build's file list is, or null when there is none for this phone: the AI-chip build of the phone's
     * Snapdragon, or the graphics-chip build (one for every phone).
     */
    val manifestUrl: String?
        get() = if (onGpu) gpuUrl else when (Chip.kind) {
            Chip.Kind.ELITE -> eliteUrl
            Chip.Kind.ELITE_GEN5 -> gen5Url
            // the chat models' llama.cpp has no AI-chip support for these chips: their files run on the graphics chip
            Chip.Kind.GEN3 -> if (sameFilesOnGpu) eliteUrl else gen3Url
            Chip.Kind.GEN2 -> if (sameFilesOnGpu) eliteUrl else gen2Url
            Chip.Kind.UNSUPPORTED -> if (sameFilesOnGpu) eliteUrl else null
        }

    /** This store is a graphics-chip build. */
    val onGraphicsChip get() = onGpu

    /** Whether this phone can download this build. */
    val available get() = manifestUrl != null
    /** This build's Hugging Face page (the repo its files come from). */
    val pageUrl: String? get() = manifestUrl?.substringBefore("/resolve/")

    /** The model's graphics-chip build, in models/<model>/gpu/, or null when the model has none. */
    val gpu: ModelStore? by lazy {
        if (onGpu || gpuUrl == null) null
        else ModelStore("$id-gpu", title, licence, eliteUrl, gen5Url, "${sub.ifEmpty { "anima/" }}gpu/", gpuUrl, true, id)
    }

    /** The AI-chip build exists for this phone (shown as a choice only then). */
    val aiChip get() = !onGpu && manifestUrl != null && !(sameFilesOnGpu && !Chip.supported)

    /** This phone can run the model one way or the other. */
    val offered get() = available || gpu?.available == true

    private fun prefs(ctx: Context) = ctx.getSharedPreferences("anima", Context.MODE_PRIVATE)

    /**
     * The model draws on the graphics chip: the user picked it on the models page, or there is no AI-chip build
     * for this phone. Until the user picks, a build that is already downloaded wins, the AI chip first.
     */
    fun runsOnGpu(ctx: Context): Boolean {
        if (sameFilesOnGpu) return !aiChip || prefs(ctx).getString("runtime_$id", null) == "gpu"
        val g = gpu ?: return false
        if (!aiChip) return true
        prefs(ctx).getString("runtime_$id", null)?.let { return it == "gpu" && g.available }
        return installed(ctx) == null && g.installed(ctx) != null
    }

    fun setRunsOnGpu(ctx: Context, on: Boolean) {
        prefs(ctx).edit().putString("runtime_$id", if (on) "gpu" else "npu").apply()
    }

    /** The build that draws: this one or its graphics-chip twin. */
    fun active(ctx: Context): ModelStore = if (runsOnGpu(ctx)) gpu ?: this else this   // chat models: same files, no twin

    companion object {
        // cuts off list fetches that run past their overall deadline (see fetchSmall)
        private val deadlines = java.util.concurrent.Executors.newSingleThreadScheduledExecutor { r ->
            Thread(r, "list-deadline").apply { isDaemon = true }
        }

        /**
         * Reads a small file (a model list) at [url] over the app's own connection. Gives up when the server says
         * nothing for [timeoutMs], when the whole fetch passes [totalMs], or after [maxHops] redirects; any status but
         * 200 is an error naming the status. The overall limit matters on Android: its connection tries each of a
         * server's addresses in turn, each with the full [timeoutMs], so a blocked route otherwise waits minutes.
         * Redirects are followed here, 308 included, because not every Android version's connection follows those.
         */
        internal fun fetchSmall(url: String, timeoutMs: Int = 15_000, totalMs: Long = 30_000, maxHops: Int = 5,
                                maxBytes: Int = 4 shl 20): String {
            val end = System.nanoTime() + totalMs * 1_000_000
            val late = java.util.concurrent.atomic.AtomicBoolean(false)
            var u = url
            repeat(maxHops + 1) {
                val left = (end - System.nanoTime()) / 1_000_000
                if (left <= 0) error("no answer from the server within ${totalMs / 1000} s")
                val c = java.net.URL(u).openConnection() as java.net.HttpURLConnection
                // closing the connection from another thread is what stops a connect or read in progress
                val cut = deadlines.schedule({ late.set(true); c.disconnect() }, left, java.util.concurrent.TimeUnit.MILLISECONDS)
                try {
                    val limit = minOf(timeoutMs.toLong(), left).toInt().coerceAtLeast(1)
                    c.instanceFollowRedirects = false; c.connectTimeout = limit; c.readTimeout = limit
                    val code = c.responseCode
                    val loc = c.getHeaderField("Location")
                    if (code in 300..399 && loc != null) { u = java.net.URI(u).resolve(loc).toString(); return@repeat }
                    if (code != 200) error("the server answered $code for $u")
                    val out = java.io.ByteArrayOutputStream()
                    c.inputStream.use { s ->
                        val buf = ByteArray(64 shl 10)
                        while (true) {
                            val n = s.read(buf); if (n < 0) break
                            out.write(buf, 0, n)
                            if (out.size() > maxBytes) error("the list at $u is larger than expected")
                            if (System.nanoTime() > end) error("no answer from the server within ${totalMs / 1000} s")
                        }
                    }
                    return out.toString("UTF-8")
                } catch (e: Exception) {
                    if (late.get()) error("no answer from the server within ${totalMs / 1000} s")
                    throw e
                } finally { cut.cancel(false); c.disconnect() }
            }
            error("too many redirects from $url")
        }

        private const val HF = "https://huggingface.co/sebekblessing"
        // the chat models are plain llama.cpp files that run on either chip: one repo of their own
        private const val CHAT = "$HF/anima-chat-models/resolve/main"
        val ANIMA = ModelStore(
            "anima", "Anima",
            "Anima is licensed for non-commercial use (CircleStone Labs Non-Commercial License). Pictures you make may be used for anything.",
            // multi-size + guide set; manifest.json stays for older app builds
            "$HF/anima-qnn-8elite/resolve/main/manifest2.json", "$HF/anima-qnn-8elite-gen5/resolve/main/manifest2.json", "",
            // manifest2: the drawing file in scale blocks of 256 (the Vulkan engine's fast layout); manifest.json keeps
            // the blocks-of-64 file for older app builds, whose graphics engine reads only that
            "$HF/anima-gpu/resolve/main/manifest2.json",
            gen3Url = "$HF/anima-qnn-8gen3/resolve/main/manifest2.json", gen2Url = "$HF/anima-qnn-8gen2/resolve/main/manifest2.json")
        val KLEIN = ModelStore(
            "klein", "FLUX.2 klein 4B",
            "FLUX.2 [klein] 4B is released by Black Forest Labs under the Apache 2.0 licence.",
            // Gen 5: manifest3 lists the LoRA-only parts (files/lora/), which only this app can draw; older apps keep reading manifest.json
            "$HF/klein-4b-qnn-8elite/resolve/main/manifest.json", "$HF/klein-4b-qnn-8elite-gen5/resolve/main/manifest3.json", "klein/",
            "$HF/klein-4b-gpu/resolve/main/manifest2.json")   // manifest2: the Vulkan layout (256-input blocks), as Anima
        val KREA = ModelStore(
            "krea", "Krea 2 Turbo",
            "Krea 2 is released by Krea under the Krea 2 Community License.",
            "$HF/krea-2-turbo-qnn-8elite/resolve/main/manifest.json", "$HF/krea-2-turbo-qnn-8elite-gen5/resolve/main/manifest.json", "krea/",
            "$HF/krea-2-turbo-gpu/resolve/main/manifest.json")
        val QWEN = ModelStore(
            "qwen", "Qwen-Image 2.1",
            "Qwen-Image 2.1 is released under the Qwen Research License: non-commercial use only. Built with Qwen.",
            "$HF/qwen-image-2.1-qnn-8elite/resolve/main/manifest.json", "$HF/qwen-image-2.1-qnn-8elite-gen5/resolve/main/manifest.json", "qwen/",
            "$HF/qwen-image-2.1-gpu/resolve/main/manifest2.json")
        val FIBO = ModelStore(
            "fibo", "Fibo 2.0 edit",
            "Fibo 2.0 is released by Bria under CC BY-NC 4.0: non-commercial use only.",
            "$HF/fibo-qnn-8elite/resolve/main/manifest.json", "$HF/fibo-qnn-8elite-gen5/resolve/main/manifest.json", "fibo/",
            "$HF/fibo-gpu/resolve/main/manifest2.json")
        val MOSS = ModelStore(
            "moss", "MOSS-Image",
            "MOSS-Image and its 8-step add-on are released under the Apache 2.0 licence.",
            "$HF/moss-qnn-8elite/resolve/main/manifest.json", "$HF/moss-qnn-8elite-gen5/resolve/main/manifest.json", "moss/",
            "$HF/moss-gpu/resolve/main/manifest2.json")   // manifest2: the Vulkan layout (256-input blocks), as Anima
        val MOSS_BASE = ModelStore(
            "moss-base", "MOSS Base",
            "MOSS-Image Base is released under the Apache 2.0 licence.",
            "$HF/moss-base-qnn-8elite/resolve/main/manifest.json", "$HF/moss-base-qnn-8elite-gen5/resolve/main/manifest.json", "moss-base/",
            "$HF/moss-base-gpu/resolve/main/manifest2.json")   // the same engine and layout as MOSS-Image's
        val IDEOGRAM = ModelStore(
            "ideogram", "Ideogram 4.6",
            "Ideogram 4.6 dev is released by Ideogram under the Ideogram Model License: non-commercial use only.",
            "$HF/ideogram-4.6-qnn-8elite/resolve/main/manifest.json", "$HF/ideogram-4.6-qnn-8elite-gen5/resolve/main/manifest.json", "ideogram/",
            "$HF/ideogram-4.6-gpu/resolve/main/manifest2.json")   // 4-bit, the Vulkan layout; the reader is the AI-chip download's
        val WAN = ModelStore(
            "wan", "Wan 2.2 clips",
            "Wan 2.2 (Alibaba), its LightTAE decoder and the umT5 prompt reader are released under the Apache 2.0 " +
                "licence. The Turbo version's page names no licence.",
            "$HF/wan22-qnn-8elite/resolve/main/manifest.json", "$HF/wan22-qnn-8elite-gen5/resolve/main/manifest.json", "wan/",
            "$HF/wan22-gpu/resolve/main/manifest2.json")
        val LING = ModelStore(
            "ling", "Ling-3.0-tiny (chat)",
            "Ling-3.0-tiny is released by inclusionAI under the MIT licence.",
            "$CHAT/ling/manifest.json", "$CHAT/ling/manifest.json", "ling/", sameFilesOnGpu = true)
        val SMALLCHAT = ModelStore(
            "smallchat", "Qwen3.5 0.8B (small chat)",
            "Qwen3.5 0.8B is released by the Qwen team (Alibaba) under the Apache 2.0 licence.",
            "$CHAT/smallchat/manifest.json", "$CHAT/smallchat/manifest.json", "smallchat/", sameFilesOnGpu = true)
        val ALL = listOf(ANIMA, KLEIN, KREA, QWEN, FIBO, MOSS, MOSS_BASE, IDEOGRAM, WAN, LING, SMALLCHAT)
        /** The picture models, for the Create screen's picker. */
        val PICTURE = listOf(ANIMA, KLEIN, KREA, QWEN, FIBO, MOSS, MOSS_BASE, IDEOGRAM)
        /** The first-run setup's lists: what makes pictures (and clips), and the chat models. */
        val SETUP_PICTURE = listOf(ANIMA, MOSS, MOSS_BASE, IDEOGRAM, FIBO, WAN, QWEN, KLEIN, KREA)
        val SETUP_CHAT = listOf(LING, SMALLCHAT)
        /** The chat models this phone can use: without the AI chip only the small one, on the processor. */
        val chatHere get() = if (LocalLing.onProcessor) listOf(SMALLCHAT) else SETUP_CHAT
        fun byId(id: String) = ALL.firstOrNull { it.id == id } ?: ALL.mapNotNull { it.gpu }.first { it.id == id }
    }

    data class FileInfo(val path: String, val name: String, val size: Long, val sha256: String)
    data class Variant(val id: String, val label: String, val about: String, val files: List<FileInfo>)
    /**
     * A model's file list. [version] goes up whenever its files change on Hugging Face, and [notes] says what
     * changed; an update downloads only the files whose checksum changed, never the whole model again.
     */
    data class Manifest(
        val base: String, val shared: List<FileInfo>, val variants: List<Variant>, val version: Int = 1, val notes: String = "",
    ) {
        fun variant(id: String) = variants.first { it.id == id }
        fun bytes(id: String) = (shared + variant(id).files).sumOf { it.size }
    }

    fun modelDir(ctx: Context) = File(ctx.getExternalFilesDir(null), "models/$sub")
    private fun manifestFile(ctx: Context) = File(modelDir(ctx), "manifest.json")
    private fun variantFile(ctx: Context) = File(modelDir(ctx), "variant.txt")
    // name -> sha256 of every file as installed, so a changed manifest shows up as an update
    private fun installedFile(ctx: Context) = File(modelDir(ctx), "installed.json")
    // the manifest version the installed files came from (absent = 1, the lists before versions existed)
    private fun versionFile(ctx: Context) = File(modelDir(ctx), "version.txt")

    /** The installed files' version number. */
    fun installedVersion(ctx: Context): Int = versionFile(ctx).takeIf { it.isFile }?.readText()?.trim()?.toIntOrNull() ?: 1

    /** When every installed file already matches [m] (nothing to update), the installed files are [m]'s version. */
    fun noteVersion(ctx: Context, m: Manifest) {
        if (installed(ctx) != null && m.version > installedVersion(ctx) && outdated(ctx, m).isEmpty())
            versionFile(ctx).writeText(m.version.toString())
    }

    /** Every other AI-chip model's folder and record, for files models share (SharedFiles). */
    private fun others(ctx: Context): Map<String, Pair<File, Map<String, String>>> =
        ALL.filter { it.id != id && !it.onGpu }.associate { it.id to (it.modelDir(ctx) to it.installedShas(ctx)) }

    private fun writeRecord(ctx: Context, record: Map<String, String>) =
        installedFile(ctx).writeText(JSONObject(record).toString())

    /** Where this model's file [name] is: its own folder, or the folder of the model it borrows the file from. */
    fun file(ctx: Context, name: String): File =
        SharedFiles.resolve(name, modelDir(ctx), installedShas(ctx), others(ctx)) ?: File(modelDir(ctx), name)

    private fun installedShas(ctx: Context): Map<String, String> =
        installedFile(ctx).takeIf { it.isFile }?.let { f ->
            runCatching { JSONObject(f.readText()).let { o -> o.keys().asSequence().associateWith { o.getString(it) } } }.getOrNull()
        } ?: emptyMap()

    /** Files of the installed variant that differ from [m] (new model files on Hugging Face). */
    fun outdated(ctx: Context, m: Manifest): List<FileInfo> {
        val id = installed(ctx) ?: return emptyList()
        if (m.variants.none { it.id == id }) return emptyList()
        val have = installedShas(ctx)
        val dir = modelDir(ctx)
        val others = others(ctx)
        // a borrowed file counts as the lender's checksum (a new reader for MOSS-Image is an update for MOSS Base too)
        return (m.shared + m.variant(id).files).filter { f ->
            val entry = have[f.name]
            if (entry == null) File(dir, f.name).length() != f.size
            else SharedFiles.effectiveSha(entry, f.name, others) != f.sha256
        }
    }

    fun cachedManifest(ctx: Context): Manifest? =
        manifestFile(ctx).takeIf { it.isFile }?.let { runCatching { parse(it.readText()) }.getOrNull() }

    internal fun parse(s: String): Manifest {
        val o = JSONObject(s)
        fun files(a: org.json.JSONArray) = List(a.length()) { i ->
            val f = a.getJSONObject(i)
            FileInfo(f.getString("path"), f.getString("name"), f.getLong("size"), f.getString("sha256"))
        }
        val v = o.getJSONObject("variants")
        val variants = v.keys().asSequence().map { k ->
            val x = v.getJSONObject(k)
            Variant(k, x.getString("label"), x.getString("about"), files(x.getJSONArray("files")))
        }.toList()
        return Manifest(o.getString("base"), files(o.getJSONArray("shared")), variants, o.optInt("version", 1), o.optString("notes", ""))
    }

    /**
     * The installed variant id, or null when nothing complete is installed. Judged by the record of what was
     * installed (installed.json), not by the current manifest, so newer files on Hugging Face show up as an
     * update instead of making the installed model look broken.
     */
    fun installed(ctx: Context): String? {
        val id = variantFile(ctx).takeIf { it.isFile }?.readText()?.trim() ?: return null
        val dir = modelDir(ctx)
        val record = installedShas(ctx)
        if (record.isNotEmpty()) {
            val others = others(ctx)
            return if (record.keys.all { SharedFiles.resolve(it, dir, record, others) != null }) id else null
        }
        // Installed before the record existed: accept it if it matches the cached manifest, and write the record.
        val m = cachedManifest(ctx) ?: return null
        if (m.variants.none { it.id == id }) return null
        val files = m.shared + m.variant(id).files
        if (!files.all { File(dir, it.name).length() == it.size }) return null
        installedFile(ctx).writeText(JSONObject(files.associate { it.name to it.sha256 }).toString())
        return id
    }

    /**
     * Removes this build's files (not the other build's folder inside it). The caller frees the engines first.
     * The cached file list stays, so the page can still say how big a new download would be.
     */
    fun delete(ctx: Context) {
        variantFile(ctx).delete()   // first: a half-deleted model must never look installed
        handOverBorrowed(ctx, installedShas(ctx))
        modelDir(ctx).listFiles()?.filter { it.isFile && it.name != "manifest.json" }?.forEach { it.delete() }
    }

    /** Moves the files of [mine] that other models borrow into their folders, and records them as theirs. */
    private fun handOverBorrowed(ctx: Context, mine: Map<String, String>) {
        val updated = SharedFiles.handOver(id, modelDir(ctx), mine, others(ctx))
        for ((otherId, record) in updated) ALL.first { it.id == otherId }.writeRecord(ctx, record)
    }

    /**
     * Phones without the AI chip used to get the graphics-chip build straight into models/<model>/. It now lives
     * in models/<model>/gpu/ next to the AI-chip build; moves the files there once (a rename, no copying).
     */
    fun moveOldGpuInstall(ctx: Context) {
        val g = gpu ?: return
        val dir = modelDir(ctx)
        if (variantFile(ctx).takeIf { it.isFile }?.readText()?.trim() != "gpu") return
        val to = g.modelDir(ctx).apply { mkdirs() }
        dir.listFiles()?.filter { it.isFile }?.forEach { it.renameTo(File(to, it.name)) }
    }

    private fun dm(ctx: Context) = ctx.getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager

    // [visible]: a notification while it downloads. The model lists checked on every launch are not shown: seven
    // of them flashing past each time the app opened looked like it was downloading something.
    private suspend fun enqueue(ctx: Context, url: String, name: String, title: String, visible: Boolean = true): Long {
        File(modelDir(ctx), name).delete()
        val target = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { Mirror.resolve(ctx, url) }
        val req = DownloadManager.Request(Uri.parse(target))
            .setTitle(title)
            .setNotificationVisibility(if (visible) DownloadManager.Request.VISIBILITY_VISIBLE else DownloadManager.Request.VISIBILITY_HIDDEN)
            .setDestinationInExternalFilesDir(ctx, null, "models/$sub$name")
        return dm(ctx).enqueue(req)
    }

    /** (bytes so far, status) for each id; status is a DownloadManager.STATUS_* value. */
    private fun query(ctx: Context, ids: List<Long>): Map<Long, Pair<Long, Int>> {
        val out = HashMap<Long, Pair<Long, Int>>()
        if (ids.isEmpty()) return out
        dm(ctx).query(DownloadManager.Query().setFilterById(*ids.toLongArray())).use { c ->
            val idCol = c.getColumnIndexOrThrow(DownloadManager.COLUMN_ID)
            val soFar = c.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR)
            val st = c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS)
            while (c.moveToNext()) out[c.getLong(idCol)] = c.getLong(soFar) to c.getInt(st)
        }
        return out
    }

    /** This app's transfers in Android's download service that have not failed: (id, address, status). */
    private fun ours(ctx: Context): List<Triple<Long, String, Int>> {
        val out = ArrayList<Triple<Long, String, Int>>()
        dm(ctx).query(DownloadManager.Query().setFilterByStatus(DownloadManager.STATUS_PENDING or DownloadManager.STATUS_RUNNING or
            DownloadManager.STATUS_PAUSED or DownloadManager.STATUS_SUCCESSFUL)).use { c ->
            val idCol = c.getColumnIndexOrThrow(DownloadManager.COLUMN_ID)
            val uCol = c.getColumnIndexOrThrow(DownloadManager.COLUMN_URI)
            val sCol = c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS)
            while (c.moveToNext()) out += Triple(c.getLong(idCol), c.getString(uCol) ?: "", c.getInt(sCol))
        }
        return out
    }

    private suspend fun waitFor(ctx: Context, ids: List<Long>, onBytes: (Long) -> Unit) {
        while (true) {
            val q = query(ctx, ids)
            if (q.size < ids.size) error("download cancelled")
            q.values.firstOrNull { it.second == DownloadManager.STATUS_FAILED }?.let { error("a download failed — check the connection and try again") }
            onBytes(q.values.sumOf { it.first })
            if (q.values.all { it.second == DownloadManager.STATUS_SUCCESSFUL }) return
            delay(500)
        }
    }

    /**
     * Fetches the current manifest from Hugging Face (or the mirror) and caches it. The app reads the list itself rather
     * than through Android's download service: that service waits without end when it cannot reach the server (it
     * can also take a different network route than the app, e.g. outside a VPN that covers only this app), which left
     * the download screen on "Checking…" for good. Here a blocked route fails within the time limit.
     */
    suspend fun fetchManifest(ctx: Context): Manifest {
        val dir = modelDir(ctx).apply { mkdirs() }
        val url = manifestUrl ?: error("$title is not available for ${Chip.label}")
        // strays from older app builds, which fetched the list through the download service
        dir.listFiles()?.filter { Regex("manifest\\.json(-\\d+)?\\.part").matches(it.name) }?.forEach { it.delete() }
        val text = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) { fetchSmall(Mirror.rewrite(ctx, url)) }
        val m = parse(text)
        // a file of its own first: two screens may check the same model at once
        val part = File.createTempFile("manifest", ".tmp", dir)
        part.writeText(text)
        if (!part.renameTo(manifestFile(ctx))) part.delete()
        return m
    }

    private fun sha256(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { s ->
            val buf = ByteArray(1 shl 20)
            while (true) { val n = s.read(buf); if (n < 0) break; md.update(buf, 0, n) }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    /**
     * Downloads whatever [variant] still needs (files already present with the right size are kept),
     * checks every new file, then marks the variant installed and removes the other variant's leftovers.
     * [progress] gets (done bytes, total bytes, what is happening).
     */
    suspend fun install(ctx: Context, m: Manifest, variant: String, progress: (Long, Long, String) -> Unit) {
        val dir = modelDir(ctx).apply { mkdirs() }
        val switching = variantFile(ctx).takeIf { it.isFile }?.readText()?.trim() != variant
        val wanted = m.shared + m.variant(variant).files
        val shas = installedShas(ctx)
        // A file is kept only if it has the right size and (when its checksum is on record) the right checksum.
        // Drawing pieces of different variants share names, so they are never kept when switching.
        var need = wanted.filter { f ->
            val have = File(dir, f.name)
            val sameSha = shas[f.name]?.let { it == f.sha256 } ?: true
            !(have.length() == f.size && sameSha && (!switching || f in m.shared))
        }
        // files another installed model already holds with the same checksum: borrowed, not downloaded again
        val others = others(ctx)
        val borrowed = need.mapNotNull { f -> SharedFiles.borrowable(f.name, f.sha256, others)?.let { f.name to it } }.toMap()
        need = need.filter { it.name !in borrowed }
        val total = need.sumOf { it.size }
        // Android's download service keeps going when the app is closed or updated: a transfer of the same file that
        // is still alive (started before the app restarted, by this build or an older one) is picked up, not redone
        val live = ours(ctx)
        val ids = need.map { f ->
            val url = m.base + f.path
            val part = File(dir, f.name + ".part")
            live.firstOrNull { (_, u, st) -> (u == url || u == Mirror.rewrite(url, on = true)) && (st != DownloadManager.STATUS_SUCCESSFUL || part.length() == f.size) }?.first
                ?: enqueue(ctx, url, f.name + ".part", "$title: ${f.name}")
        }
        try {
            waitFor(ctx, ids) { progress(it, total, "Downloading") }
        } catch (e: Exception) {
            dm(ctx).remove(*ids.toLongArray())
            throw e
        }
        for ((i, f) in need.withIndex()) {
            progress(total, total, "Checking ${i + 1} of ${need.size}")
            val part = File(dir, f.name + ".part")
            if (part.length() != f.size || sha256(part) != f.sha256) {
                part.delete()
                error("${f.name} arrived damaged — please download again")
            }
        }
        variantFile(ctx).delete()  // half-switched state must not look installed
        for (f in need) File(dir, f.name + ".part").renameTo(File(dir, f.name))
        val before = installedShas(ctx)
        writeRecord(ctx, wanted.associate { it.name to (borrowed[it.name]?.let { l -> SharedFiles.borrowEntry(l) } ?: it.sha256) })
        versionFile(ctx).writeText(m.version.toString())
        variantFile(ctx).writeText(variant)
        // files the installed set no longer uses (the 16-bit word table once the 8-bit one is in, 311 MB)
        val keep = wanted.map { it.name }.toSet() + setOf("manifest.json", "installed.json", "variant.txt", "version.txt")
        val leftovers = dir.listFiles()?.filter { it.isFile && it.name !in keep && !it.name.endsWith(".part") }.orEmpty()
        // a leftover another model still borrows goes to that model instead of being deleted
        handOverBorrowed(ctx, before.filterKeys { k -> leftovers.any { it.name == k } })
        leftovers.filter { it.isFile }.forEach { it.delete() }
    }
}
