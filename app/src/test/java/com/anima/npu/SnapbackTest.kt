package com.anima.npu

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import kotlin.math.sqrt

class SnapbackTest {
    private fun argb(r: Int, g: Int, b: Int) = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    private fun grey(n: Int, v: Int) = IntArray(n) { argb(v, v, v) }

    @Test
    fun unchangedEditGivesTheOriginalBack() {
        val ref = IntArray(64 * 64) { i -> argb(i % 256, (i / 7) % 256, 90) }
        val img = ref.copyOf()
        img[100] = argb(0, 0, 0)   // one pixel: far under the threshold once blurred
        assertArrayEquals(ref, Snapback.apply(img, ref, 64, 64))
    }

    @Test
    fun changedSquareKeepsTheEditAndFarPixelsTheOriginal() {
        val w = 256; val h = 256
        val ref = grey(w * h, 100)
        val img = ref.copyOf()
        for (y in 100 until 140) for (x in 100 until 140) img[y * w + x] = argb(250, 20, 20)
        val out = Snapback.apply(img, ref, w, h)
        assertEquals(img[120 * w + 120], out[120 * w + 120])   // the middle of the change: the edit
        assertEquals(ref[5 * w + 5], out[5 * w + 5])           // a corner, far from it: the original
        assertEquals(ref[250 * w + 250], out[250 * w + 250])
    }

    @Test
    fun distanceToNearestMarkedPixelIsExact() {
        val w = 37; val h = 23
        val core = BooleanArray(w * h)
        for (p in listOf(3 * w + 4, 17 * w + 30, 20 * w + 2)) core[p] = true
        val d = Snapback.distance(core, w, h)
        for (y in 0 until h) for (x in 0 until w) {
            var best = Double.MAX_VALUE
            for (q in core.indices) if (core[q]) {
                val dx = (q % w - x).toDouble(); val dy = (q / w - y).toDouble()
                best = minOf(best, sqrt(dx * dx + dy * dy))
            }
            assertEquals("($x, $y)", best, d[y * w + x], 1e-9)
        }
    }

    @Test
    fun labRoundTripKeepsColours() {
        for (c in listOf(doubleArrayOf(0.2, 0.5, 0.8), doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.03, 0.03, 0.03))) {
            val back = Snapback.labToRgb(Snapback.rgbToLab(c))
            for (k in 0..2) assertEquals(c[k], back[k], 1e-6)
        }
    }
}
