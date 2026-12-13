package com.anima.npu

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Ideogram's snapback for edits (ComfyUI's Ideogram46Snapback, its usual settings): the pixels an edit did not mean to
 * change are put back from the original, so they do not drift over repeated edits. Where the edit differs clearly from
 * the original (mean colour difference of 15 of 255 or more, after a blur of 8 pixels) it is kept; over the next 60
 * pixels it fades into the original; everywhere else the original is used as it was. The edit's colours are first
 * moved to match the original's just outside the changed areas. Pictures are ARGB, both w x h.
 */
object Snapback {
    private const val THRESHOLD = 15.0
    private const val BLUR = 8.0
    private const val FEATHER = 60.0

    fun apply(img: IntArray, ref: IntArray, w: Int, h: Int): IntArray {
        require(img.size == w * h && ref.size == w * h)
        val n = w * h
        val diff = DoubleArray(n) { p ->
            val a = img[p]; val b = ref[p]
            (abs((a shr 16 and 255) - (b shr 16 and 255)) + abs((a shr 8 and 255) - (b shr 8 and 255)) + abs((a and 255) - (b and 255))) / 3.0
        }
        val blurred = blur(diff, w, h, BLUR)
        val core = BooleanArray(n) { blurred[it] >= THRESHOLD }
        if (core.none { it }) return ref.copyOf()
        val dist = distance(core, w, h)
        val alpha = DoubleArray(n) { p -> val a = (1.0 - dist[p] / FEATHER).coerceIn(0.0, 1.0); a * a * (3 - 2 * a) }
        // the colour shift: the mean Lab difference (original - edit) on the ring just outside the changed areas
        val ring = (0 until n).filter { dist[it] > 0 && dist[it] <= maxOf(FEATHER.roundToInt(), 1) }
        val shift = DoubleArray(3)
        val shade = ring.size > 50
        if (shade) {
            for (p in ring) {
                val li = rgbToLab(rgb(img[p])); val lr = rgbToLab(rgb(ref[p]))
                for (k in 0..2) shift[k] += lr[k] - li[k]
            }
            for (k in 0..2) shift[k] /= ring.size
        }
        return IntArray(n) { p ->
            val a = alpha[p]
            if (a <= 0.0) ref[p] else {
                var e = rgb(img[p])
                if (shade) { val l = rgbToLab(e); e = labToRgb(doubleArrayOf(l[0] + shift[0], l[1] + shift[1], l[2] + shift[2])) }
                val r = rgb(ref[p])
                fun ch(k: Int) = ((r[k] + (e[k] - r[k]) * a).coerceIn(0.0, 1.0) * 255.0).roundToInt()
                (0xFF shl 24) or (ch(0) shl 16) or (ch(1) shl 8) or ch(2)
            }
        }
    }

    private fun rgb(c: Int) = doubleArrayOf((c shr 16 and 255) / 255.0, (c shr 8 and 255) / 255.0, (c and 255) / 255.0)

    /** Separable Gaussian blur with OpenCV's kernel size for a float sigma and mirrored edges (kornia "reflect"). */
    internal fun blur(v: DoubleArray, w: Int, h: Int, sigma: Double): DoubleArray {
        val k = (sigma * 8 + 1).roundToInt() or 1
        val half = k / 2
        val ker = DoubleArray(k) { i -> val x = (i - half).toDouble(); exp(-x * x / (2 * sigma * sigma)) }
        val sum = ker.sum(); for (i in ker.indices) ker[i] /= sum
        fun mirror(i: Int, size: Int): Int {
            if (size == 1) return 0
            val period = 2 * (size - 1)
            var j = ((i % period) + period) % period
            if (j >= size) j = period - j
            return j
        }
        val tmp = DoubleArray(v.size)
        for (y in 0 until h) for (x in 0 until w) {
            var s = 0.0
            for (i in 0 until k) s += ker[i] * v[y * w + mirror(x + i - half, w)]
            tmp[y * w + x] = s
        }
        val out = DoubleArray(v.size)
        for (y in 0 until h) for (x in 0 until w) {
            var s = 0.0
            for (i in 0 until k) s += ker[i] * tmp[mirror(y + i - half, h) * w + x]
            out[y * w + x] = s
        }
        return out
    }

    /** Each pixel's exact distance to the nearest marked pixel (0 on them): scipy's distance_transform_edt of the
     *  unmarked pixels, by Felzenszwalb and Huttenlocher's two passes of squared distances. */
    internal fun distance(core: BooleanArray, w: Int, h: Int): DoubleArray {
        val inf = 1e20
        val f = DoubleArray(w * h) { if (core[it]) 0.0 else inf }
        fun pass(get: (Int) -> Double, set: (Int, Double) -> Unit, len: Int) {
            val d = DoubleArray(len); val v = IntArray(len); val z = DoubleArray(len + 1)
            val g = DoubleArray(len) { get(it) }
            var k = 0; v[0] = 0; z[0] = -inf; z[1] = inf
            for (q in 1 until len) {
                var s: Double
                while (true) {
                    s = ((g[q] + q.toDouble() * q) - (g[v[k]] + v[k].toDouble() * v[k])) / (2.0 * q - 2.0 * v[k])
                    if (s <= z[k] && k > 0) k-- else break
                }
                if (s <= z[k]) { v[k] = q; z[k] = -inf; z[k + 1] = inf; continue }   // k == 0 and the new parabola wins everywhere
                k++; v[k] = q; z[k] = s; z[k + 1] = inf
            }
            k = 0
            for (q in 0 until len) {
                while (z[k + 1] < q) k++
                val dq = (q - v[k]).toDouble()
                d[q] = dq * dq + g[v[k]]
            }
            for (q in 0 until len) set(q, d[q])
        }
        for (x in 0 until w) pass({ y -> f[y * w + x] }, { y, d -> f[y * w + x] = d }, h)
        for (y in 0 until h) pass({ x -> f[y * w + x] }, { x, d -> f[y * w + x] = d }, w)
        return DoubleArray(w * h) { sqrt(f[it]) }
    }

    private val WHITE = doubleArrayOf(0.95047, 1.0, 1.08883)

    /** kornia's rgb_to_lab (sRGB 0..1, D65). */
    internal fun rgbToLab(c: DoubleArray): DoubleArray {
        val l = DoubleArray(3) { k -> if (c[k] > 0.04045) ((c[k] + 0.055) / 1.055).pow(2.4) else c[k] / 12.92 }
        val xyz = doubleArrayOf(
            0.412453 * l[0] + 0.357580 * l[1] + 0.180423 * l[2],
            0.212671 * l[0] + 0.715160 * l[1] + 0.072169 * l[2],
            0.019334 * l[0] + 0.119193 * l[1] + 0.950227 * l[2])
        val f = DoubleArray(3) { k -> val t = xyz[k] / WHITE[k]; if (t > 0.008856) t.pow(1.0 / 3.0) else 7.787 * t + 4.0 / 29.0 }
        return doubleArrayOf(116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2]))
    }

    /** kornia's lab_to_rgb, clipped to 0..1. */
    internal fun labToRgb(lab: DoubleArray): DoubleArray {
        val fy = (lab[0] + 16) / 116
        val f = doubleArrayOf(lab[1] / 500 + fy, fy, maxOf(fy - lab[2] / 200, 0.0))
        val xyz = DoubleArray(3) { k -> (if (f[k] > 0.2068966) f[k] * f[k] * f[k] else (f[k] - 4.0 / 29.0) / 7.787) * WHITE[k] }
        val lin = doubleArrayOf(
            3.2404813432005266 * xyz[0] - 1.5371515162713185 * xyz[1] - 0.4985363261688878 * xyz[2],
            -0.9692549499965682 * xyz[0] + 1.8759900014898907 * xyz[1] + 0.0415559265582928 * xyz[2],
            0.0556466391351772 * xyz[0] - 0.2040413383665112 * xyz[1] + 1.0573110696453443 * xyz[2])
        return DoubleArray(3) { k ->
            val x = lin[k]
            (if (x > 0.0031308) 1.055 * x.coerceAtLeast(0.0031308).pow(1 / 2.4) - 0.055 else 12.92 * x).coerceIn(0.0, 1.0)
        }
    }
}
