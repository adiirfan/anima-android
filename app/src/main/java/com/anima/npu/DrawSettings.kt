package com.anima.npu

import android.content.Context
import java.io.File

/**
 * Each model's usual step count and sampler on this phone, from its installed files and the chip it runs on, and the
 * sampling plan for one job. Shared by the Create page (what the controls show) and the drawer (what is sent).
 */
object DrawSettings {
    data class Usual(val steps: Int, val sampler: String)

    /** The noise levels in a sigmas.txt (steps without the final 0), or null without one. */
    private fun levels(f: File): Int? = f.takeIf { it.isFile }?.readText()?.split(Regex("\\s+"))
        ?.mapNotNull { it.toDoubleOrNull() }?.count { it > 0 && it <= 1 }?.takeIf { it > 0 }

    fun usual(ctx: Context, model: String, qwenDrawing: String = "qwen"): Usual = when (model) {
        "klein" -> Usual(if (GpuEngine.useForKlein(ctx) || Chip.kind == Chip.Kind.ELITE_GEN5) 8 else 4, "euler")
        "krea" -> Usual(8, "euler")
        "qwen" -> Usual(if (GpuEngine.useForQwen(ctx)) 8 else {
            val dir = ModelStore.QWEN.modelDir(ctx)
            val draw = if (qwenDrawing == "noctq") File(dir, NOCTQ_DIR) else dir
            levels(File(draw, "sigmas.txt")) ?: 4
        }, "euler")
        "fibo" -> Usual(levels(File(if (GpuEngine.useForFibo(ctx)) GpuEngine.fiboDir(ctx) else ModelStore.FIBO.modelDir(ctx), "sigmas.txt")) ?: 4, "euler")
        "moss" -> if (GpuEngine.useForMoss(ctx)) Usual(levels(File(GpuEngine.weightsDir(ctx), "sigmas.txt")) ?: 8, "euler") else {
            val dir = ModelStore.MOSS.modelDir(ctx)
            val euler = File(dir, "sampler.txt").takeIf { it.isFile }?.readText()?.trim() == "euler"
            Usual(levels(File(dir, "sigmas.txt")) ?: 8, if (euler) "euler" else "er_sde")
        }
        "moss-base" -> {
            val dir = if (GpuEngine.useForMossBase(ctx)) GpuEngine.mossBaseDir(ctx) else ModelStore.MOSS_BASE.modelDir(ctx)
            val sampler = File(dir, "sampler.txt").takeIf { it.isFile }?.readText()?.trim()?.ifEmpty { null } ?: "er_sde"
            Usual(levels(File(dir, "sigmas.txt")) ?: 30, sampler)
        }
        "ideogram" -> Usual(levels(File(if (GpuEngine.useForIdeogram(ctx)) GpuEngine.ideogramDir(ctx) else ModelStore.IDEOGRAM.modelDir(ctx), "sigmas.txt")) ?: 12, "euler")
        "wan" -> Usual(4, "lcm")
        else -> Usual(8, "euler")   // Anima: the Create page's default; its jobs always carry their own count
    }

    /** True when this model on this phone can only draw its own steps (an older Krea download without its tables). */
    fun fixedSteps(ctx: Context, model: String): Boolean =
        model == "krea" && !GpuEngine.useForKrea(ctx) && !File(ModelStore.KREA.modelDir(ctx), "mods_table.f16").isFile

    /** What [j] draws with: its step count, sampler and noise levels, for a width x height picture. */
    fun plan(ctx: Context, j: Job, width: Int, height: Int): Sampling.Plan {
        val u = usual(ctx, j.model, j.qwenDrawing)
        val usualSteps = if (j.model == "anima") j.steps.coerceAtLeast(1) else u.steps
        val m = Sampling.model(j.model, usualSteps, u.sampler, width, height, j.steps)
        return Sampling.plan(m, j.steps, j.sampler, j.scheduler)
    }
}
