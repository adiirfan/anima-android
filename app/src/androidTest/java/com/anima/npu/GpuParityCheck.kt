package com.anima.npu

import android.content.Context
import android.graphics.Bitmap
import android.os.PowerManager
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertNotNull
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Not part of the release check: draws every model on the graphics chip with the app's own drawing code (Drawer.draw,
 * what the queue runs), no screen and no taps, for checking the graphics chip has the same features as the AI chip.
 * Pictures, times and the engines' inputs and outputs go to files/parity/ in the app's external folder.
 *
 *   install: -e models anima,klein,...   graphics-chip downloads, with the app's own installer; a folder holding
 *            manifest.local.json (a download not uploaded yet, its big files copied in by cable) installs from that
 *   draw:    -e jobs ideogram-plain,ideogram-guided,...   (see JOBS); -e source <file in the queue folder> for edits
 */
@RunWith(AndroidJUnit4::class)
class GpuParityCheck {
    private val ctx: Context get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val args get() = InstrumentationRegistry.getArguments()
    private fun out() = File(ctx.getExternalFilesDir(null), "parity").apply { mkdirs() }
    private fun say(s: String) { Log.i(TAG, s); File(out(), "log.txt").appendText(s + "\n") }

    @Test fun install() = runBlocking {
        val ids = args.getString("models")?.split(",")?.filter { it.isNotBlank() } ?: return@runBlocking
        for (id in ids) {
            val store = ModelStore.byId(id).gpu ?: error("$id has no graphics-chip download")
            val local = File(store.modelDir(ctx), "manifest.local.json")
            val m = if (local.isFile) store.parse(local.readText().also { File(store.modelDir(ctx), "manifest.json").writeText(it) })
                else store.fetchManifest(ctx)
            var last = 0L
            val t0 = System.currentTimeMillis()
            store.install(ctx, m, m.variants.first().id) { done, total, what ->
                if (System.currentTimeMillis() - last > 30_000) { last = System.currentTimeMillis(); say("$id: $what ${done shr 20} of ${total shr 20} MB") }
            }
            assertNotNull("$id did not install", store.installed(ctx))
            say("$id installed in ${(System.currentTimeMillis() - t0) / 1000} s")
        }
    }

    /** label -> (model, guidance, negative, LoRA, edit, engine: 0 the app's choice, 1 OpenCL, 2 Vulkan) */
    private data class Spec(val model: String, val guidance: Float, val lora: String? = null, val edit: Boolean = false, val engine: Int = 0)

    private val JOBS = buildMap {
        for (m in listOf("anima", "klein", "krea", "qwen", "moss", "moss-base", "wan", "ideogram")) {
            // Wan animates a picture: it gets the edit picture
            put("$m-plain", Spec(m, 1f, edit = m == "wan"))
            put("$m-guided", Spec(m, if (m.startsWith("moss")) 0f else 3f, edit = m == "wan"))   // MOSS: its own guided strength
        }
        put("fibo-plain", Spec("fibo", 1f, edit = true))
        put("fibo-guided", Spec("fibo", 3f, edit = true))
        put("ideogram-edit", Spec("ideogram", 1f, edit = true))
        put("ideogram-lora", Spec("ideogram", 1f, lora = "yearbook.safetensors"))
        put("ideogram-opencl", Spec("ideogram", 1f, engine = 1))
        put("ideogram-guided-opencl", Spec("ideogram", 3f, engine = 1))
        put("moss-base-opencl", Spec("moss-base", 0f, engine = 1))
    }

    private fun prompt(s: Spec) = when {
        s.model == "wan" -> "the fox turns its head and looks around, snow falling"
        s.edit -> "make the fox's tail white"
        s.lora != null -> "a yearbook photo of a smiling woman with curly hair"
        else -> "a red fox sitting in deep snow in a winter forest at sunset, photo"
    }

    @Test fun draw() = runBlocking {
        val labels = args.getString("jobs")?.split(",")?.filter { it.isNotBlank() } ?: return@runBlocking
        val prefs = ctx.getSharedPreferences("anima", Context.MODE_PRIVATE)
        // the phone's own choices go to a file before anything changes: a run stopped partway (killed, cable pulled)
        // never reaches the finally below, and the next run puts them back from the file first
        val saved = File(ctx.filesDir, "parity-prefs.json")
        val before = if (saved.exists()) readPrefs(saved).also { restore(prefs, it); say("restored the settings a stopped run left") }
            else prefs.all.toMap().also { writePrefs(saved, it) }
        val keep = File(ctx.filesDir, "keep-work").apply { writeText("") }
        val lock = (ctx.getSystemService(Context.POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "anima:paritycheck").apply { acquire(6 * 3600_000L) }
        Queue.init(ctx)
        try {
            for (label in labels) {
                val s = JOBS[label] ?: error("no job $label")
                val store = ModelStore.byId(s.model)
                store.setRunsOnGpu(ctx, true)
                GpuEngine.setEngineChoice(ctx, s.engine)
                val fallbacks = GpuEngine.vulkanFallbacks
                val j = Job("parity-$label", System.currentTimeMillis(), s.model, "qwen", prompt(s), 42L, if (s.model == "anima") 8 else 0, 0, 0, 1f, 0.5f,
                    if (s.edit) args.getString("source") ?: error("edits need -e source") else null, "create",
                    loras = listOfNotNull(s.lora?.let { LoraUse(it, 1f) }), guidance = s.guidance,
                    negative = "blurry, low quality, watermark, text")   // Anima's jobs carry their step count (the app's default 8)
                val t0 = System.currentTimeMillis()
                val r = runCatching { Drawer.draw(ctx, j) { _, _ -> } }
                val ms = System.currentTimeMillis() - t0
                r.exceptionOrNull()?.let { say("FAIL $label after ${ms / 1000} s: ${it.message?.take(400)}"); continue }
                val res = r.getOrThrow()
                File(out(), "$label.png").outputStream().use { res.bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
                val engine = when { !GpuEngine.usesGpu(ctx, s.model) -> "AI chip"; GpuEngine.vulkanFallbacks > fallbacks -> "OpenCL (Vulkan gave up: ${GpuEngine.lastFallback?.take(200)})"
                    s.engine == 1 -> "OpenCL"; else -> "app's choice" }
                say("PASS $label ${ms / 1000} s, ${res.bitmap.width}x${res.bitmap.height}, engine $engine")
                // the engine's inputs and output, to draw the same on a computer and compare
                ctx.cacheDir.listFiles()?.filter { it.isDirectory && it.name.startsWith("ugpu_") && it.lastModified() >= t0 - 1000 }
                    ?.forEach { w -> w.copyRecursively(File(out(), "$label-work/${w.name}"), overwrite = true) }
                Gallery.delete(ctx, res.entry)
            }
        } finally {
            keep.delete()
            lock.release()
            restore(prefs, before)   // the phone's own choices back
            saved.delete()
        }
    }

    private fun restore(prefs: android.content.SharedPreferences, before: Map<String, Any?>) {
        prefs.edit().apply {
            for (k in prefs.all.keys) if (k !in before) remove(k)
            for ((k, v) in before) when (v) { is String -> putString(k, v); is Int -> putInt(k, v); is Boolean -> putBoolean(k, v)
                is Float -> putFloat(k, v); is Long -> putLong(k, v) }
        }.commit()
    }

    // each value keeps its kind, so an Int comes back an Int (a plain JSON number would not say which)
    private fun writePrefs(f: File, m: Map<String, Any?>) = f.writeText(org.json.JSONObject().apply {
        for ((k, v) in m) when (v) { is String -> put(k, "s:$v"); is Int -> put(k, "i:$v"); is Boolean -> put(k, "b:$v")
            is Float -> put(k, "f:$v"); is Long -> put(k, "l:$v") }
    }.toString())

    private fun readPrefs(f: File): Map<String, Any?> = org.json.JSONObject(f.readText()).let { o ->
        o.keys().asSequence().associateWith { k -> val s = o.getString(k); val v = s.substring(2)
            when (s[0]) { 'i' -> v.toInt(); 'b' -> v.toBoolean(); 'f' -> v.toFloat(); 'l' -> v.toLong(); else -> v } }
    }

    private companion object { const val TAG = "GpuParityCheck" }
}
