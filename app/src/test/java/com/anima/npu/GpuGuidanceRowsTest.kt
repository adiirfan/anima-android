package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Test

class GpuGuidanceRowsTest {
    // Klein's rows: picture, prompt, padding to a multiple of 8; with a negative prompt the rows (and the position
    // table) must also hold the longer of the two prompts
    @Test fun kleinRowsWithoutNegative() = assertEquals(Pair(4, 20), GpuEngine.kleinPromptRows(1024, 20, 0))

    @Test fun kleinRowsCoverTheLongerNegative() {
        val (lp, rows) = GpuEngine.kleinPromptRows(1024, 20, 33)
        assertEquals(33, rows)
        assertEquals(0, (1024 + 20 + lp) % 8)
        assertEquals(true, 20 + lp >= 33)
        assertEquals(20, lp)
    }

    @Test fun kleinRowsWithAShorterNegative() = assertEquals(Pair(4, 20), GpuEngine.kleinPromptRows(1024, 20, 9))

    // the engine reads GUIDANCE only above 1, and the negative prompt's rows only then
    @Test fun guidanceEnvOnlyAboveOne() {
        assertEquals(emptyMap<String, String>(), GpuEngine.guidanceEnv(1f))
        assertEquals(mapOf("GUIDANCE" to "3.5"), GpuEngine.guidanceEnv(3.5f))
    }
}
