package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Test

class MirrorTest {
    @Test
    fun huggingFaceAddressesMoveToTheMirror() {
        assertEquals("https://hf-mirror.com/sebekblessing/moss-qnn-8elite/resolve/main/manifest.json",
            Mirror.rewrite("https://huggingface.co/sebekblessing/moss-qnn-8elite/resolve/main/manifest.json", on = true))
    }

    @Test
    fun offLeavesAddressesAlone() {
        val u = "https://huggingface.co/sebekblessing/moss-qnn-8elite/resolve/main/files/md0.bin"
        assertEquals(u, Mirror.rewrite(u, on = false))
    }

    @Test
    fun otherSitesAreNeverRewritten() {
        val u = "https://github.com/adiirfan/anima-android/releases/download/b1/app.apk"
        assertEquals(u, Mirror.rewrite(u, on = true))
        // a look-alike host is not Hugging Face
        val v = "https://huggingface.co.example.com/x"
        assertEquals(v, Mirror.rewrite(v, on = true))
    }

    @Test
    fun permanentRedirectsAreFollowedToTheEnd() {
        val hops = mapOf(
            "https://hf-mirror.com/a/resolve/main/m.json" to (308 to "https://huggingface.co/a/resolve/main/m.json"),
            "https://huggingface.co/a/resolve/main/m.json" to (200 to null))
        assertEquals("https://huggingface.co/a/resolve/main/m.json",
            Mirror.follow("https://hf-mirror.com/a/resolve/main/m.json") { hops.getValue(it) })
    }

    @Test
    fun otherRedirectsAreLeftToTheDownloadService() {
        // 302 and 307 are handled by Android's download service; stop there, as their targets are short-lived
        assertEquals("https://hf-mirror.com/x", Mirror.follow("https://hf-mirror.com/x") { 302 to "https://cdn.example/x?sig=1" })
    }

    @Test
    fun relativeLocationIsResolved() {
        val hops = mapOf("https://hf-mirror.com/a/b" to (308 to "/c/d"), "https://hf-mirror.com/c/d" to (200 to null))
        assertEquals("https://hf-mirror.com/c/d", Mirror.follow("https://hf-mirror.com/a/b") { hops.getValue(it) })
    }

    @Test
    fun aLoopStopsAfterAFewHops() {
        var asked = 0
        Mirror.follow("https://h/a", maxHops = 3) { asked++; if (it.endsWith("a")) 308 to "https://h/b" else 308 to "https://h/a" }
        assertEquals(3, asked)
    }
}
