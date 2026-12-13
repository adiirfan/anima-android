package com.anima.npu

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.pow

/**
 * The drawing's sampler, scheduler and step count. The scheduler picks the noise level of every step; the sampler
 * (native code, sampling.h) moves the picture from one level to the next. Both follow ComfyUI, so a choice here gives
 * the same steps as the same choice there. "" means the model's own (what it was built and tuned for).
 */
object Sampling {
    /** Index = the native sampler number (samp::Kind). */
    val SAMPLERS = listOf("euler", "euler_ancestral", "dpmpp_2m", "heun", "lcm", "er_sde")
    val SCHEDULERS = listOf("simple", "normal", "beta", "karras")
    const val MAX_STEPS = 50

    /** How a model's noise level follows time t in (0, 1] (ComfyUI's model sampling for it). */
    sealed class Curve {
        abstract fun sigma(t: Double): Double
        /** The model's table of levels (ComfyUI model_sampling.sigmas), lowest first. */
        abstract val table: DoubleArray

        /** ModelSamplingDiscreteFlow / AuraFlow / SD3: 1000 levels. */
        data class Shift(val shift: Double) : Curve() {
            override fun sigma(t: Double) = if (shift == 1.0) t else shift * t / (1 + (shift - 1) * t)
            override val table by lazy { DoubleArray(1000) { sigma((it + 1) / 1000.0) } }
        }

        /** ModelSamplingFlux (exponential shift mu): 10000 levels. */
        data class Mu(val mu: Double) : Curve() {
            override fun sigma(t: Double) = if (t <= 0) 0.0 else exp(mu) / (exp(mu) + (1 / t - 1))
            override val table by lazy { DoubleArray(10000) { sigma((it + 1) / 10000.0) } }
        }

        /** ComfyUI percent_to_sigma(1e-4) in float32: where ER-SDE starts instead of exactly 1. */
        fun erSdeFirst(): Double = sigma(1 - 1e-4).toFloat().toDouble()
    }

    /** The levels of every step (no final 0) for a ComfyUI scheduler [name]. */
    fun schedule(c: Curve, name: String, steps: Int): DoubleArray {
        require(steps >= 1)
        val tab = c.table
        return when (name) {
            "simple" -> {
                val ss = tab.size.toDouble() / steps
                DoubleArray(steps) { x -> tab[tab.size - 1 - (x * ss).toInt()] }
            }
            // ComfyUI's normal_scheduler: evenly spaced "timesteps" between the top and bottom levels, each turned
            // into a level again. For flow models the timestep is the level itself, so the curve applies twice; that
            // is what ComfyUI does, so it is kept.
            "normal" -> {
                val start = tab.last(); val end = tab.first()
                DoubleArray(steps) { x -> c.sigma(if (steps == 1) start else start + (end - start) * x / (steps - 1)) }
            }
            "beta" -> {   // alpha = beta = 0.6
                val total = tab.size - 1
                val out = ArrayList<Double>()
                var last = -1.0
                for (x in 0 until steps) {
                    val t = Math.rint(betaPpf(1 - x.toDouble() / steps, 0.6, 0.6) * total)
                    if (t != last) out.add(tab[t.toInt()])
                    last = t
                }
                out.toDoubleArray()
            }
            "karras" -> {   // rho 7 between the model's lowest and highest level
                val lo = tab.first().pow(1 / 7.0); val hi = tab.last().pow(1 / 7.0)
                DoubleArray(steps) { x -> (hi + (if (steps == 1) 0.0 else x.toDouble() / (steps - 1)) * (lo - hi)).pow(7.0) }
            }
            else -> error("unknown scheduler $name")
        }
    }

    /**
     * What one model draws with by default. [own]: its own levels for a step count other than its usual one, or
     * null when the native code already works them out from the step count (Anima, Klein).
     */
    data class Model(
        val name: String, val defaultSteps: Int, val defaultSampler: String, val curve: Curve,
        val own: ((Int) -> DoubleArray)?,
    )

    /** What goes to the engine: [sampler] -1 = the model's own; [sigmas] null = the model's own levels for [steps]. */
    data class Plan(val steps: Int, val sampler: Int, val sigmas: DoubleArray?, val erFirst: Double) {
        override fun equals(other: Any?): Boolean = other is Plan && steps == other.steps && sampler == other.sampler &&
            erFirst == other.erFirst && (sigmas?.contentEquals(other.sigmas) ?: (other.sigmas == null))
        override fun hashCode() = steps * 31 + sampler
    }

    /** [steps] 0 = the model's usual count; [sampler] / [scheduler] "" = the model's own. */
    fun plan(m: Model, steps: Int, sampler: String, scheduler: String): Plan {
        val n = (if (steps <= 0) m.defaultSteps else steps).coerceIn(1, MAX_STEPS)
        val kind = if (sampler.isEmpty() || sampler == m.defaultSampler) -1 else SAMPLERS.indexOf(sampler)
        val sig = when {
            scheduler.isNotEmpty() -> schedule(m.curve, scheduler, n)
            n == m.defaultSteps -> null
            else -> m.own?.invoke(n)
        }
        return Plan(sig?.size ?: n, kind, sig, m.curve.erSdeFirst())
    }

    // ---- the models ----

    /** Evenly spaced times from 1 down (not reaching 0), through the curve: the few-step models' own rule. */
    fun nodes(c: Curve, steps: Int) = DoubleArray(steps) { k -> c.sigma(1 - k.toDouble() / steps) }

    /** comfy_extras/nodes_flux.py get_schedule: Klein's empirical mu for [seq] picture tokens and [steps]. */
    fun kleinMu(steps: Int, seq: Int): Double {
        val a1 = 8.73809524e-05; val b1 = 1.89833333; val a2 = 0.00016927; val b2 = 0.45666666
        if (seq > 4300) return a2 * seq + b2
        val m200 = a2 * seq + b2; val m10 = a1 * seq + b1
        val a = (m200 - m10) / 190.0
        return a * steps + (m200 - 200.0 * a)
    }

    /**
     * [defaultSteps] and [defaultSampler] come from the installed files (they differ between downloads and chips);
     * width x height is the picture size.
     */
    fun model(name: String, defaultSteps: Int, defaultSampler: String, width: Int, height: Int, steps: Int): Model {
        val tokens = (width / 16) * (height / 16)
        return when (name) {
            "klein" -> Model(name, defaultSteps, defaultSampler,
                Curve.Mu(kleinMu(if (steps > 0) steps else defaultSteps, tokens)), null)
            "krea" -> Model(name, defaultSteps, defaultSampler, Curve.Mu(1.15)) { n ->
                // krea_model.sigmas: evenly spaced times from 1 to 1/1000
                DoubleArray(n) { k -> Curve.Mu(1.15).sigma(if (n == 1) 1.0 else 1.0 + (1.0 / 1000 - 1.0) * k / (n - 1)) }
            }
            "qwen" -> {
                val lightning = Curve.Mu(0.5 + 0.4 * (tokens - 256) / (8192.0 - 256.0))
                Model(name, defaultSteps, defaultSampler, Curve.Shift(3.1)) { n -> nodes(lightning, n) }
            }
            "fibo" -> Model(name, defaultSteps, defaultSampler, Curve.Mu(1.15)) { n -> nodes(Curve.Mu(1.15), n) }
            "moss", "moss-base" -> Model(name, defaultSteps, defaultSampler, Curve.Shift(5.0)) { n -> schedule(Curve.Shift(5.0), "simple", n) }
            "wan" -> Model(name, defaultSteps, defaultSampler, Curve.Shift(5.0)) { n -> nodes(Curve.Shift(5.0), n) }
            else -> Model(name, defaultSteps, defaultSampler, Curve.Shift(3.0), null)   // Anima
        }
    }

    // ---- the beta distribution's inverse (scipy.stats.beta.ppf) ----

    private fun lnGamma(x: Double): Double {   // Lanczos, |error| < 2e-10
        val g = doubleArrayOf(76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155,
            0.1208650973866179e-2, -0.5395239384953e-5)
        var y = x; val tmp = x + 5.5 - (x + 0.5) * ln(x + 5.5)
        var ser = 1.000000000190015
        for (c in g) { y += 1; ser += c / y }
        return -tmp + ln(2.5066282746310005 * ser / x)
    }

    private fun betaCf(a: Double, b: Double, x: Double): Double {   // continued fraction (Lentz)
        val tiny = 1e-300
        var c = 1.0; var d = 1 - (a + b) * x / (a + 1)
        if (abs(d) < tiny) d = tiny
        d = 1 / d; var h = d
        for (m in 1..300) {
            val m2 = 2 * m
            var aa = m * (b - m) * x / ((a + m2 - 1) * (a + m2))
            d = 1 + aa * d; if (abs(d) < tiny) d = tiny; c = 1 + aa / c; if (abs(c) < tiny) c = tiny
            d = 1 / d; h *= d * c
            aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))
            d = 1 + aa * d; if (abs(d) < tiny) d = tiny; c = 1 + aa / c; if (abs(c) < tiny) c = tiny
            d = 1 / d
            val del = d * c; h *= del
            if (abs(del - 1) < 1e-15) break
        }
        return h
    }

    /** The regularized incomplete beta function I_x(a, b). */
    fun betaCdf(x: Double, a: Double, b: Double): Double {
        if (x <= 0) return 0.0
        if (x >= 1) return 1.0
        val front = exp(lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * ln(x) + b * ln(1 - x))
        return if (x < (a + 1) / (a + b + 2)) front * betaCf(a, b, x) / a else 1 - front * betaCf(b, a, 1 - x) / b
    }

    fun betaPpf(p: Double, a: Double, b: Double): Double {
        if (p <= 0) return 0.0
        if (p >= 1) return 1.0
        var lo = 0.0; var hi = 1.0
        repeat(200) { val mid = (lo + hi) / 2; if (betaCdf(mid, a, b) < p) lo = mid else hi = mid }
        return (lo + hi) / 2
    }
}
