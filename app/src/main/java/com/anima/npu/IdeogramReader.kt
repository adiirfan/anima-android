package com.anima.npu

import android.content.Context
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File

/**
 * Ideogram 4.6's reader: Qwen3-VL-8B's language half (models/ideogram/ideogram_reader.gguf, 4-bit with an importance
 * matrix, the word-picking table taken out: 4.5 GB), on the AI chip. Per word it gives 13 of its layers (every third
 * from the first, and the last) side by side, 53248 numbers, as ComfyUI's Ideogram reader does. Run by the app's reader
 * program (libtexttaps.so, mode "ideogram", the prompt as text) for one prompt, so its memory is free before drawing.
 * On the Fold (2026-12-13) it loads in about 8 s and reads any prompt in under half a second; on the processor a long
 * prompt took 16 s.
 */
object IdeogramReader {
    const val FILE = "ideogram_reader.gguf"
    const val ROW = 53248

    /** The reader's template. An edit reads the same text: the drawing leaves out its last three words itself. */
    fun text(prompt: String) = "<|im_start|>user\n${prompt.trim()}<|im_end|>\n<|im_start|>assistant\n"

    /** The rows for [prompt] (n x 53248). [say] gets progress lines for the screen. */
    fun read(ctx: Context, store: ModelStore, prompt: String, say: (String) -> Unit = {}, aiChip: Boolean = true): FloatArray {
        val model = store.file(ctx, FILE)
        if (!model.isFile) error("Ideogram reader missing: ${model.path}")
        LocalLing.stop()   // the chat model's memory first: this reader is 4.5 GB
        val work = File(ctx.cacheDir, "ideogram_reader").apply { deleteRecursively(); mkdirs() }
        try {
            File(work, "prompt.txt").writeText(text(prompt))
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 8).toString()
            val env = if (aiChip) mapOf("READER_HTP" to "1", "ADSP_LIBRARY_PATH" to ctx.applicationInfo.nativeLibraryDir) else emptyMap()
            say("Loading the Ideogram reader…")
            GpuEngine.runProgram(ctx, "libtexttaps.so", listOf(model.absolutePath, File(work, "prompt.txt").absolutePath,
                work.absolutePath, threads, "ideogram"), env) { l -> if (l.startsWith("loaded in")) say("Reading the prompt…") }
            val rows = GpuEngine.readF32(File(work, "ctx.f32"))
            if (rows.isEmpty() || rows.size % ROW != 0) error("Ideogram reader gave ${rows.size} numbers, not rows of $ROW")
            return rows
        } finally {
            work.deleteRecursively()
        }
    }

    /**
     * The negative prompt's rows for guidance. Kept in the model's folder with its text, so the next picture with the
     * same negative prompt skips the reader's second load (about 8 s).
     */
    fun readNegative(ctx: Context, store: ModelStore, negative: String, say: (String) -> Unit = {}, aiChip: Boolean = true): FloatArray {
        val dir = store.modelDir(ctx)
        val cache = File(dir, "negative_rows.f32")
        val label = File(dir, "negative_text.txt")
        val text = negative.trim()
        if (runCatching { label.readText() }.getOrNull() == text) runCatching { load(cache) }.getOrNull()?.let { return it }
        val rows = read(ctx, store, text, say, aiChip)
        DataOutputStream(cache.outputStream().buffered()).use { o -> o.writeInt(rows.size); for (v in rows) o.writeFloat(v) }
        label.writeText(text)
        return rows
    }

    private fun load(f: File): FloatArray = DataInputStream(f.inputStream().buffered()).use { i -> FloatArray(i.readInt()) { i.readFloat() } }
}
