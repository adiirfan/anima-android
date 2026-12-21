package com.anima.npu

import com.sun.net.httpserver.HttpServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.net.InetSocketAddress
import java.net.ServerSocket
import kotlin.concurrent.thread

class ListFetchTest {
    private fun server(routes: Map<String, Pair<Int, String>>): HttpServer =
        HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
            createContext("/") { ex ->
                val (code, body) = routes[ex.requestURI.path] ?: (404 to "")
                if (code in 300..399) ex.responseHeaders.add("Location", body)
                val bytes = if (code in 300..399) ByteArray(0) else body.toByteArray()
                ex.sendResponseHeaders(code, if (bytes.isEmpty()) -1 else bytes.size.toLong())
                if (bytes.isNotEmpty()) ex.responseBody.use { it.write(bytes) } else ex.close()
            }
            start()
        }

    @Test
    fun aServerThatNeverAnswersGivesUpWithinTheLimit() {
        // accepts the connection, then says nothing: what a blocked or stalled route looks like
        val silent = ServerSocket(0)
        val held = mutableListOf<java.net.Socket>()
        val t = thread(isDaemon = true) { runCatching { while (true) held += silent.accept() } }
        val start = System.nanoTime()
        try {
            ModelStore.fetchSmall("http://127.0.0.1:${silent.localPort}/manifest.json", timeoutMs = 500)
            fail("a silent server must not give a list")
        } catch (e: Exception) {
            val ms = (System.nanoTime() - start) / 1_000_000
            assertTrue("gave up after $ms ms", ms < 3_000)
        } finally { silent.close(); t.interrupt() }
    }

    @Test
    fun permanentRedirectsAreFollowedToTheList() {
        val s = server(mapOf("/a" to (308 to "/b"), "/b" to (200 to "{\"ok\":1}")))
        try {
            assertEquals("{\"ok\":1}", ModelStore.fetchSmall("http://127.0.0.1:${s.address.port}/a"))
        } finally { s.stop(0) }
    }

    @Test
    fun aMissingListIsAnError() {
        val s = server(emptyMap())
        try {
            ModelStore.fetchSmall("http://127.0.0.1:${s.address.port}/manifest.json")
            fail("a missing list must not give text")
        } catch (e: Exception) {
            assertTrue(e.message.orEmpty(), e.message.orEmpty().contains("404"))
        } finally { s.stop(0) }
    }
}
