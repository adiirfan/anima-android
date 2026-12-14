package com.anima.npu

import android.net.Uri
import android.util.Log
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * On the phone, with Anima downloaded: the Stop button ends the picture being drawn within a step or two, the job
 * shows as Cancelled, and the next picture draws normally. Queues its own two jobs and removes them (and the picture
 * the second one makes) afterwards. Run it as tools/release-check.sh does: install both APKs (assembleDebug
 * assembleDebugAndroidTest, adb install -r), then
 *   adb shell am instrument -w -e class com.anima.npu.StopCheck com.anima.npu.test/androidx.test.runner.AndroidJUnitRunner
 * Never through Gradle's connected tests: they uninstall the app afterwards, and Android deletes its models with it.
 */
@RunWith(AndroidJUnit4::class)
class StopCheck {
    private val ctx = InstrumentationRegistry.getInstrumentation().targetContext

    private fun job(id: String, steps: Int) = Job(id, System.currentTimeMillis(), "anima", "qwen",
        "masterpiece, best quality, safe, a red fox sitting in fresh snow", 7L, steps, 1, 0, 1f, 1f, null, "test")

    private fun state(id: String) = Queue.store.all().firstOrNull { it.id == id }

    private fun waitUntil(what: String, ms: Long, ok: () -> Boolean) {
        val end = System.currentTimeMillis() + ms
        while (!ok()) {
            if (System.currentTimeMillis() > end) throw AssertionError("gave up after ${ms / 1000} s waiting for $what")
            Thread.sleep(100)
        }
    }

    @Test fun stopEndsThePictureAndTheNextOneDraws() {
        Queue.init(ctx)
        assumeTrue("Anima is not downloaded", ModelStore.ANIMA.active(ctx).installed(ctx) != null)
        val a = "stopcheck-a"; val b = "stopcheck-b"
        Queue.store.remove(setOf(a, b))
        ActivityScenario.launch(MainActivity::class.java).use {
            try {
                Queue.store.add(job(a, 30))
                QueueService.kick(ctx)
                waitUntil("job a at step 2", 180_000) {
                    QueueService.progress.value.let { (id, t) -> id == a && Regex("step (\\d+) of").find(t)?.groupValues?.get(1)?.toInt()?.let { it >= 2 } == true }
                }
                val t0 = System.currentTimeMillis()
                QueueService.stop(a)
                waitUntil("job a to end", 30_000) { state(a)?.state.let { it != JobState.DRAWING && it != JobState.WAITING } }
                val took = System.currentTimeMillis() - t0
                Log.i("stopcheck", "stopped after $took ms, at '${QueueService.progress.value.second}'")
                assertEquals(JobState.CANCELLED, state(a)?.state)
                assertTrue("took $took ms to stop", took < 15_000)

                Queue.store.add(job(b, 8))
                QueueService.kick(ctx)
                waitUntil("job b to finish", 180_000) { state(b)?.state.let { it == JobState.DONE || it == JobState.FAILED || it == JobState.CANCELLED } }
                assertEquals("job b: ${state(b)?.error}", JobState.DONE, state(b)?.state)
                Log.i("stopcheck", "next picture drew in ${state(b)?.ms} ms")
            } finally {
                state(b)?.resultUri?.let { runCatching { ctx.contentResolver.delete(Uri.parse(it), null, null) } }
                Queue.store.remove(setOf(a, b))
            }
        }
    }
}
