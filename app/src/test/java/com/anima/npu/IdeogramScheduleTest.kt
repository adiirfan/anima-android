package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Test

class IdeogramScheduleTest {
    // ComfyUI's Ideogram4Scheduler(12, 768, 768), as make_tables.py wrote it for the phone build (sigmas.txt)
    private val comfy768 = doubleArrayOf(0.99987662, 0.98969197, 0.97415441, 0.95121580, 0.91847980, 0.87282783,
        0.81041861, 0.72696310, 0.61859667, 0.48378834, 0.32652023, 0.15989572)

    @Test
    fun twelveStepsAt768MatchComfyUI() {
        val s = Sampling.ideogramLevels(12, 768, 768)
        assertEquals(12, s.size)
        for (i in s.indices) assertEquals("step $i", comfy768[i], s[i], 1e-6)
    }

    @Test
    fun otherStepCountsStartNearOneAndFall() {
        val s = Sampling.ideogramLevels(20, 768, 768)
        assertEquals(20, s.size)
        assertEquals(0.99987662, s[0], 1e-6)
        for (i in 1 until s.size) assert(s[i] < s[i - 1]) { "level $i does not fall" }
    }

    @Test
    fun fourStepsMatchComfyUIForFastStepLoras() {
        // Ideogram4Scheduler(4, 768, 768): the count fast-step LoRAs such as TurboTime are made for
        val comfy4 = doubleArrayOf(0.99987662, 0.95121580, 0.81041861, 0.48378834)
        val s = Sampling.ideogramLevels(4, 768, 768)
        assertEquals(4, s.size)
        for (i in s.indices) assertEquals("step $i", comfy4[i], s[i], 1e-6)
    }

    @Test
    fun ideogramUsesItsOwnScheduleForItsUsualCount() {
        val m = Sampling.model("ideogram", 12, "euler", 768, 768, 12)
        val own = m.own!!(12)
        for (i in own.indices) assertEquals(comfy768[i], own[i], 1e-6)
    }
}
