package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class DrawStopTest {
    private val flag = mutableListOf<Boolean>()

    @Before fun setUp() { flag.clear(); DrawStop.native = { flag += it } }

    @Test fun stoppingThePictureBeingDrawnTellsTheEngines() {
        DrawStop.begin("a")
        DrawStop.stop("a")
        assertTrue(DrawStop.stopped("a"))
        assertEquals(listOf(false, true), flag)
    }

    @Test fun stoppingAnotherJobDoesNothing() {
        DrawStop.begin("a")
        DrawStop.stop("b")
        assertFalse(DrawStop.stopped("a"))
        assertEquals(listOf(false), flag)
    }

    @Test fun theNextPictureStartsUnstopped() {
        DrawStop.begin("a"); DrawStop.stop("a")
        DrawStop.begin("b")
        assertFalse(DrawStop.stopped("b"))
        assertEquals(false, flag.last())
    }

    @Test fun checkThrowsOnceStopped() {
        DrawStop.begin("a")
        DrawStop.check()
        DrawStop.stop("a")
        assertEquals("stopped", runCatching { DrawStop.check() }.exceptionOrNull()?.message)
        DrawStop.end()
        DrawStop.check()   // nothing drawing: nothing to stop
    }
}
