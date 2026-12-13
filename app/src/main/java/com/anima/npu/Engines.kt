package com.anima.npu

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File

/**
 * The three drawing engines' start-up state, shared by the Create screen and the queue service. Starting an
 * engine opens its files and word tables; the pieces themselves load on the AI chip when a picture needs them, and
 * [release] gives that memory back without forgetting what was started.
 */
object Engines {
    private lateinit var app: Context
    private val lock = Mutex()
    private var anima = false
    private var klein = false
    private var krea = false
    private var qwen: String? = null   // the Qwen drawing model it was started with ("qwen" or "noctq")
    private var fibo = false
    private var mossDir: String? = null   // the MOSS folder the engine has loaded, if any
    private var ideogram = false
    private var wan = false
    var memoryMode = 1
        private set
    private var memOverride = -1
    private var loadOpts = -1

    @Synchronized fun init(ctx: Context, memOverride: Int = -1, loadOpts: Int = -1) {
        if (::app.isInitialized && memOverride < 0 && loadOpts < 0) return
        app = ctx.applicationContext
        this.memOverride = memOverride
        this.loadOpts = loadOpts
        memoryMode = app.getSharedPreferences("anima", Context.MODE_PRIVATE).getInt("memoryMode", 1)
    }

    private val modelDir get() = File(app.getExternalFilesDir(null), "models")
    private val libDir get() = app.applicationInfo.nativeLibraryDir

    suspend fun ensureAnima(): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            if (anima) return@withContext null
            Engine.init(modelDir.absolutePath, libDir)?.let { return@withContext it }
            Engine.setMemoryMode(if (memOverride >= 0) memOverride else memoryMode)
            if (loadOpts >= 0) Engine.setLoadOptions(loadOpts)
            Tokens.init(modelDir)
            anima = true
            null
        }
    }

    suspend fun ensureKlein(): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            if (klein) return@withContext null
            val dir = ModelStore.KLEIN.modelDir(app)
            Engine.kleinInit(dir.absolutePath, libDir)?.let { return@withContext it }
            Engine.kleinSetMemoryMode(memoryMode)
            KleinTokens.init(dir)
            klein = true
            null
        }
    }

    suspend fun ensureKrea(): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            if (krea) return@withContext null
            val dir = ModelStore.KREA.modelDir(app)
            // debug builds: with files/krea-dump present, every picture's stage outputs go to cache/krea_dump (krea.cpp)
            if (BuildConfig.DEBUG && java.io.File(app.filesDir, "krea-dump").exists()) {
                val d = java.io.File(app.cacheDir, "krea_dump").apply { mkdirs() }
                android.system.Os.setenv("KREA_DUMP", d.absolutePath, true)
            }
            Engine.kreaInit(dir.absolutePath, libDir)?.let { return@withContext it }
            KreaTokens.init(dir)
            krea = true
            null
        }
    }

    /** [drawing]: "qwen" (Qwen-Image 2.1) or "noctq" (qwen/noctq/); switching restarts Qwen with the other files. */
    suspend fun ensureQwen(drawing: String): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            if (qwen == drawing) return@withContext null
            val dir = ModelStore.QWEN.modelDir(app)
            val draw = if (drawing == "noctq") File(dir, NOCTQ_DIR) else dir
            if (qwen != null) Engine.release()   // the other drawing model's pieces leave the AI chip
            qwen = null
            Engine.qwenInit(dir.absolutePath, libDir, draw.absolutePath)?.let { return@withContext it }
            QwenImageTokens.init(dir)
            qwen = drawing
            null
        }
    }

    /** Fibo 2.0 edit, from its own folder (it reads prompts with Qwen's word list, a copy of which is in that folder). */
    suspend fun ensureFibo(): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            if (fibo) return@withContext null
            val dir = ModelStore.FIBO.modelDir(app)
            Engine.fiboInit(dir.absolutePath, libDir)?.let { return@withContext it }
            QwenImageTokens.init(dir)
            fibo = true
            null
        }
    }

    /** MOSS-Image or MOSS Base, from [store]'s folder (the reader runs per picture in [MossReader]). One is
     *  loaded at a time: asking for the other starts it from its own folder. */
    suspend fun ensureMoss(store: ModelStore): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            val dir = store.modelDir(app).absolutePath
            if (mossDir == dir) return@withContext null
            mossDir = null
            Engine.mossInit(dir, libDir)?.let { return@withContext it }
            mossDir = dir
            null
        }
    }

    /** Ideogram 4.6 dev, from its own folder (the reader runs per picture in [IdeogramReader]). */
    suspend fun ensureIdeogram(): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            if (ideogram) return@withContext null
            Engine.ideogramInit(ModelStore.IDEOGRAM.modelDir(app).absolutePath, libDir)?.let { return@withContext it }
            ideogram = true
            null
        }
    }

    /** Wan 2.2 clips, from their own folder (the prompt reader is llama.cpp, started per clip by [WanReader]). */
    suspend fun ensureWan(): String? = lock.withLock {
        withContext(Dispatchers.Default) {
            if (wan) return@withContext null
            Engine.wanInit(ModelStore.WAN.modelDir(app).absolutePath, libDir)?.let { return@withContext it }
            wan = true
            null
        }
    }

    fun setMemoryMode(m: Int) {
        memoryMode = m
        if (anima) Engine.setMemoryMode(m)
        if (klein) Engine.kleinSetMemoryMode(m)
    }

    /** After a model download: the engine reads its files afresh next time. */
    fun invalidate(model: String) {
        when (model) { "klein" -> klein = false; "krea" -> krea = false; "qwen" -> qwen = null; "fibo" -> fibo = false; "moss", "moss-base" -> mossDir = null; "ideogram" -> ideogram = false; "wan" -> wan = false; else -> anima = false }
    }

    fun release() = Engine.release()
}
