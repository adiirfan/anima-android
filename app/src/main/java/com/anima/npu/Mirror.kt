package com.anima.npu

import android.content.Context
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.mutableStateOf

/**
 * Downloads through hf-mirror.com instead of huggingface.co, for places where Hugging Face cannot be reached
 * (mainland China). Off by default; switched in Settings. Only Hugging Face addresses are changed.
 */
object Mirror {
    private const val HF = "https://huggingface.co/"
    private const val MIRROR = "https://hf-mirror.com/"
    private var state: MutableState<Boolean>? = null

    private fun st(ctx: Context) = state ?: mutableStateOf(
        ctx.getSharedPreferences("anima", Context.MODE_PRIVATE).getBoolean("hfMirror", false)).also { state = it }

    fun on(ctx: Context) = st(ctx).value

    fun set(ctx: Context, on: Boolean) {
        st(ctx).value = on
        ctx.getSharedPreferences("anima", Context.MODE_PRIVATE).edit().putBoolean("hfMirror", on).apply()
    }

    fun rewrite(url: String, on: Boolean): String = if (on && url.startsWith(HF)) MIRROR + url.removePrefix(HF) else url

    fun rewrite(ctx: Context, url: String) = rewrite(url, on(ctx))

    /** Follows 301 and 308 redirects, which Android's download service refuses ("unhandled redirect"); hf-mirror.com
     *  answers visitors outside China with a 308 to Hugging Face. [hop] gives an address's status and Location. */
    internal fun follow(url: String, maxHops: Int = 5, hop: (String) -> Pair<Int, String?>): String {
        var u = url
        repeat(maxHops) {
            val (code, loc) = hop(u)
            if ((code != 301 && code != 308) || loc == null) return u
            u = java.net.URI(u).resolve(loc).toString()
        }
        return u
    }

    /** The address to hand the download service: [url] moved to the mirror when it is on, permanent redirects followed.
     *  Network: call off the main thread. Falls back to the rewritten address when the check fails. */
    fun resolve(ctx: Context, url: String): String {
        val u = rewrite(ctx, url)
        if (u == url) return u
        return runCatching {
            follow(u) { a ->
                val c = java.net.URL(a).openConnection() as java.net.HttpURLConnection
                try {
                    c.instanceFollowRedirects = false; c.requestMethod = "HEAD"; c.connectTimeout = 15_000; c.readTimeout = 15_000
                    c.responseCode to c.getHeaderField("Location")
                } finally { c.disconnect() }
            }
        }.getOrDefault(u)
    }
}
