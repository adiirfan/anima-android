package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import kotlin.math.abs

class SamplingTest {
    private class Case(val c: Sampling.Curve, val name: String, val steps: Int, val want: DoubleArray)

    // ComfyUI's own calculate_sigmas (tools/sampling-check/schedules.py), without the final 0
    private val comfy = listOf(
        Case(Sampling.Curve.Shift(3.0), "simple", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(3.0), "simple", 4, doubleArrayOf(1.0, 0.9, 0.75, 0.5)),
        Case(Sampling.Curve.Shift(3.0), "simple", 9, doubleArrayOf(1.0, 0.9600433, 0.9131456, 0.8573264, 0.7897727, 0.7063493, 0.6007194, 0.4626556, 0.2745098)),
        Case(Sampling.Curve.Shift(3.0), "simple", 20, doubleArrayOf(1.0, 0.9827586, 0.9642857, 0.9444445, 0.923077, 0.9, 0.8749999, 0.8478261, 0.8181818, 0.7857144, 0.75, 0.7105263, 0.6666667, 0.617647, 0.5625, 0.5, 0.4285715, 0.3461539, 0.25, 0.1363636)),
        Case(Sampling.Curve.Shift(3.0), "normal", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(3.0), "normal", 4, doubleArrayOf(1.0, 0.8576924, 0.6021506, 0.008928572)),
        Case(Sampling.Curve.Shift(3.0), "normal", 9, doubleArrayOf(1.0, 0.9546938, 0.900359, 0.833998, 0.7511211, 0.6446863, 0.5029851, 0.3050089, 0.008928572)),
        Case(Sampling.Curve.Shift(3.0), "normal", 20, doubleArrayOf(1.0, 0.9818746, 0.9623857, 0.9413733, 0.9186516, 0.8940031, 0.8671719, 0.8378547, 0.8056892, 0.7702391, 0.7309743, 0.6872438, 0.6382401, 0.582948, 0.5200741, 0.4479443, 0.3643522, 0.2663297, 0.1497872, 0.008928572)),
        Case(Sampling.Curve.Shift(3.0), "beta", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(3.0), "beta", 4, doubleArrayOf(1.0, 0.9335348, 0.7507493, 0.3921714)),
        Case(Sampling.Curve.Shift(3.0), "beta", 9, doubleArrayOf(1.0, 0.9838265, 0.9464945, 0.8877552, 0.8036212, 0.6883116, 0.5335051, 0.3390093, 0.1313869)),
        Case(Sampling.Curve.Shift(3.0), "beta", 20, doubleArrayOf(1.0, 0.9956288, 0.9863013, 0.9729445, 0.9553377, 0.9335348, 0.9075829, 0.8770764, 0.8409491, 0.7990655, 0.7507493, 0.6944146, 0.6309385, 0.5589711, 0.4795918, 0.3921714, 0.2980769, 0.2024221, 0.1136784, 0.04085603)),
        Case(Sampling.Curve.Shift(3.0), "karras", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(3.0), "karras", 4, doubleArrayOf(1.0, 0.2327368, 0.03683169, 0.002994013)),
        Case(Sampling.Curve.Shift(3.0), "karras", 9, doubleArrayOf(1.0, 0.5994279, 0.3450904, 0.1894874, 0.09836145, 0.04771056, 0.02128848, 0.008549519, 0.002994013)),
        Case(Sampling.Curve.Shift(3.0), "karras", 20, doubleArrayOf(1.0, 0.8098191, 0.6515227, 0.5205249, 0.4127847, 0.3247536, 0.2533308, 0.1958183, 0.1498813, 0.1135089, 0.08498075, 0.06283296, 0.04582918, 0.03293258, 0.02328078, 0.01616274, 0.010998, 0.007317767, 0.004747945, 0.002994013)),
        Case(Sampling.Curve.Shift(5.0), "simple", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(5.0), "simple", 4, doubleArrayOf(1.0, 0.9375, 0.8333333, 0.625)),
        Case(Sampling.Curve.Shift(5.0), "simple", 9, doubleArrayOf(1.0, 0.9756366, 0.9460117, 0.9092149, 0.8622829, 0.8003597, 0.7148973, 0.5893235, 0.3867404)),
        Case(Sampling.Curve.Shift(5.0), "simple", 20, doubleArrayOf(1.0, 0.9895833, 0.9782609, 0.9659091, 0.952381, 0.9375, 0.9210526, 0.9027778, 0.8823529, 0.859375, 0.8333333, 0.8035715, 0.7692308, 0.7291666, 0.6818182, 0.625, 0.5555556, 0.46875, 0.3571429, 0.2083333)),
        Case(Sampling.Curve.Shift(5.0), "normal", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(5.0), "normal", 4, doubleArrayOf(1.0, 0.9097071, 0.7173175, 0.02441406)),
        Case(Sampling.Curve.Shift(5.0), "normal", 9, doubleArrayOf(1.0, 0.9723759, 0.9378886, 0.8936177, 0.8347121, 0.7524777, 0.6296342, 0.4262389, 0.02441406)),
        Case(Sampling.Curve.Shift(5.0), "normal", 20, doubleArrayOf(1.0, 0.9890681, 0.9771364, 0.9640613, 0.94967, 0.9337533, 0.9160551, 0.8962586, 0.8739671, 0.8486772, 0.8197401, 0.786306, 0.7472379, 0.7009808, 0.6453494, 0.5771727, 0.4916677, 0.3812664, 0.2332424, 0.02441406)),
        Case(Sampling.Curve.Shift(5.0), "beta", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(5.0), "beta", 4, doubleArrayOf(1.0, 0.9590316, 0.8338881, 0.5181499)),
        Case(Sampling.Curve.Shift(5.0), "beta", 9, doubleArrayOf(1.0, 0.9902326, 0.9671946, 0.9294872, 0.8721282, 0.7863501, 0.6558935, 0.4608586, 0.2013423)),
        Case(Sampling.Curve.Shift(5.0), "beta", 20, doubleArrayOf(1.0, 0.9973727, 0.9917355, 0.9835891, 0.9727151, 0.9590316, 0.9424212, 0.9224319, 0.8980856, 0.8689024, 0.8338881, 0.791116, 0.740212, 0.678702, 0.60567, 0.5181499, 0.4144385, 0.2972561, 0.1761168, 0.06628788)),
        Case(Sampling.Curve.Shift(5.0), "karras", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Shift(5.0), "karras", 4, doubleArrayOf(1.0, 0.2556312, 0.04689823, 0.004980081)),
        Case(Sampling.Curve.Shift(5.0), "karras", 9, doubleArrayOf(1.0, 0.6182244, 0.3688745, 0.2112221, 0.1152476, 0.05937136, 0.02853275, 0.01258521, 0.004980081)),
        Case(Sampling.Curve.Shift(5.0), "karras", 20, doubleArrayOf(1.0, 0.8199808, 0.6684856, 0.5416436, 0.4360169, 0.3485617, 0.2765946, 0.2177589, 0.169994, 0.1315064, 0.1007432, 0.07636658, 0.0572312, 0.04236212, 0.03093531, 0.02225926, 0.01575841, 0.0109579, 0.007469682, 0.004980081)),
        Case(Sampling.Curve.Mu(1.15), "simple", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Mu(1.15), "simple", 4, doubleArrayOf(1.0, 0.9045308, 0.7595109, 0.5128441)),
        Case(Sampling.Curve.Mu(1.15), "simple", 9, doubleArrayOf(1.0, 0.9619314, 0.9170476, 0.8633382, 0.7979165, 0.7164828, 0.6123385, 0.474444, 0.2832206)),
        Case(Sampling.Curve.Mu(1.15), "simple", 20, doubleArrayOf(1.0, 0.9836081, 0.9660138, 0.94708, 0.9266474, 0.9045308, 0.8805131, 0.8543382, 0.8257016, 0.7942392, 0.7595109, 0.7209803, 0.6779867, 0.6297071, 0.575103, 0.5128441, 0.4411998, 0.3578746, 0.2597584, 0.1425294)),
        Case(Sampling.Curve.Mu(1.15), "normal", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Mu(1.15), "normal", 4, doubleArrayOf(1.0, 0.8633764, 0.6124921, 0.000996524)),
        Case(Sampling.Curve.Mu(1.15), "normal", 9, doubleArrayOf(1.0, 0.9567387, 0.9045671, 0.8404166, 0.7596263, 0.6547572, 0.5131596, 0.311442, 0.000996524)),
        Case(Sampling.Curve.Mu(1.15), "normal", 20, doubleArrayOf(1.0, 0.9827188, 0.9640987, 0.9439777, 0.9221667, 0.8984435, 0.8725451, 0.8441579, 0.8129052, 0.77833, 0.7398726, 0.6968402, 0.6483651, 0.5933447, 0.5303576, 0.4575383, 0.3723898, 0.2714912, 0.1500271, 0.000996524)),
        Case(Sampling.Curve.Mu(1.15), "beta", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Mu(1.15), "beta", 4, doubleArrayOf(1.0, 0.9367757, 0.759584, 0.4024983)),
        Case(Sampling.Curve.Mu(1.15), "beta", 9, doubleArrayOf(1.0, 0.9845904, 0.9488037, 0.8925824, 0.811542, 0.6985388, 0.545649, 0.3500697, 0.1352856)),
        Case(Sampling.Curve.Mu(1.15), "beta", 20, doubleArrayOf(1.0, 0.9959757, 0.9871124, 0.9742648, 0.9575174, 0.9367757, 0.9118037, 0.8821617, 0.847311, 0.8066812, 0.759584, 0.7051242, 0.6426232, 0.5713636, 0.4911751, 0.4024983, 0.3069701, 0.2087598, 0.1154854, 0.03903903)),
        Case(Sampling.Curve.Mu(1.15), "karras", 1, doubleArrayOf(1.0)),
        Case(Sampling.Curve.Mu(1.15), "karras", 4, doubleArrayOf(1.0, 0.1635048, 0.01411845, 0.0003157509)),
        Case(Sampling.Curve.Mu(1.15), "karras", 9, doubleArrayOf(1.0, 0.5349982, 0.2691709, 0.1256642, 0.05345028, 0.02018172, 0.006508032, 0.001685994, 0.0003157509)),
        Case(Sampling.Curve.Mu(1.15), "karras", 20, doubleArrayOf(1.0, 0.7736877, 0.5927763, 0.4494072, 0.3368492, 0.2493749, 0.1821411, 0.1310841, 0.09282112, 0.06456048, 0.0440209, 0.02935781, 0.01909756, 0.01207829, 0.007397627, 0.004366543, 0.002469018, 0.001327214, 0.0006715902, 0.0003157509)),
    )

    @Test fun schedulesMatchComfyUI() {
        for (k in comfy) {
            val got = Sampling.schedule(k.c, k.name, k.steps)
            assertEquals("${k.c} ${k.name} ${k.steps}: count", k.want.size, got.size)
            for (i in got.indices) assertEquals("${k.c} ${k.name} ${k.steps}: level $i", k.want[i], got[i], 2e-6 + 1e-5 * k.want[i])
        }
    }

    @Test fun betaInverseIsRight() {
        // scipy.stats.beta.ppf(p, 0.6, 0.6)
        assertEquals(0.5, Sampling.betaPpf(0.5, 0.6, 0.6), 1e-9)
        for (p in listOf(0.01, 0.2, 0.7, 0.95)) assertEquals(p, Sampling.betaCdf(Sampling.betaPpf(p, 0.6, 0.6), 0.6, 0.6), 1e-9)
    }

    private val klein = Sampling.model("klein", 4, "euler", 512, 512, 0)
    private val wan = Sampling.model("wan", 4, "lcm", 768, 768, 0)

    @Test fun theModelsOwnChoiceSendsNothing() {
        val p = Sampling.plan(klein, 0, "", "")
        assertEquals(4, p.steps); assertEquals(-1, p.sampler); assertNull(p.sigmas)
        // naming the model's own sampler is the same as leaving it
        assertEquals(-1, Sampling.plan(wan, 4, "lcm", "").sampler)
        assertEquals(Sampling.SAMPLERS.indexOf("heun"), Sampling.plan(wan, 4, "heun", "").sampler)
    }

    @Test fun ownLevelsForOtherStepCounts() {
        // Anima and Klein work theirs out natively from the step count
        assertNull(Sampling.plan(klein, 9, "", "").sigmas)
        assertEquals(9, Sampling.plan(klein, 9, "", "").steps)
        // Wan's own rule gives its 4 built-in levels back at 4 steps, and spreads the same way at 8
        val w4 = Sampling.model("wan", 4, "lcm", 768, 768, 0).own!!(4)
        val built = doubleArrayOf(1.0, 0.9375, 0.833333, 0.625)
        for (i in 0 until 4) assertEquals(built[i], w4[i], 1e-6)
        assertEquals(8, Sampling.plan(wan, 8, "", "").sigmas!!.size)
        // Fibo: its 4 built-in levels
        val f4 = Sampling.model("fibo", 4, "euler", 768, 768, 0).own!!(4)
        val fb = doubleArrayOf(1.0, 0.904531, 0.759511, 0.512844)
        for (i in 0 until 4) assertEquals(fb[i], f4[i], 1e-6)
        // Krea: its 8 built-in levels (sigmas.txt)
        val k8 = Sampling.model("krea", 8, "euler", 768, 768, 0).own!!(8)
        val kb = doubleArrayOf(1.000000, 0.949928, 0.887723, 0.808367, 0.703631, 0.559025, 0.346428, 0.003151)
        for (i in 0 until 8) assertEquals(kb[i], k8[i], 2e-6)
    }

    @Test fun aSchedulerAlwaysSendsLevels() {
        val p = Sampling.plan(klein, 0, "", "karras")
        assertEquals(4, p.sigmas!!.size)
        assertEquals(1.0, p.sigmas!![0], 1e-6)
        assertEquals(true, p.sigmas!!.toList().zipWithNext().all { (a, b) -> b < a })
    }

    @Test fun stepsStayInRange() {
        assertEquals(Sampling.MAX_STEPS, Sampling.plan(wan, 500, "", "").steps)
        assertEquals(1, Sampling.plan(wan, -3 + 4, "", "").steps)
    }

    @Test fun erSdeStartsJustBelowOne() {
        // MOSS's ER-SDE started at 0.99997997 (shift 5): the same value comes from the curve
        assertEquals(0.99997997, Sampling.Curve.Shift(5.0).erSdeFirst(), 1e-8)
        assertEquals(true, abs(Sampling.Curve.Mu(1.15).erSdeFirst() - 1) < 1e-3)
    }
}
