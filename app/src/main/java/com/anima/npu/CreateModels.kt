package com.anima.npu

/** One row of the Create page's model menu: the model's id, Qwen's drawing files ("qwen" or "noctq"), and the name shown. */
data class ModelChoice(val id: String, val drawing: String?, val name: String)

/**
 * Every model the Create page offers, in menu order. A model with nothing for this phone is still listed (as
 * unavailable). Noct Q is Qwen with other drawing files copied over the cable, so it is listed only when present.
 * A downloadable model missing here cannot be used at all: CreateModelsTest checks every one is listed.
 */
fun createChoices(noctq: Boolean): List<ModelChoice> = listOfNotNull(
    ModelChoice("anima", null, "Anima"),
    ModelChoice("klein", null, "FLUX.2 klein"),
    ModelChoice("krea", null, "Krea 2 Turbo"),
    ModelChoice("qwen", "qwen", "Qwen-Image 2.1"),
    ModelChoice("qwen", "noctq", "Noct Q").takeIf { noctq },
    ModelChoice("fibo", null, "Fibo 2.0 (edits)"),
    ModelChoice("moss", null, "MOSS-Image"),
    ModelChoice("moss-base", null, "MOSS Base"),
    ModelChoice("ideogram", null, "Ideogram 4.6"),
    ModelChoice("wan", null, "Wan 2.2 (moving picture)"),
)

/** Models that only change a picture: Draw stays off until one is chosen. */
val NEEDS_PICTURE = setOf("fibo", "wan")

/** Models that draw from words only: no picture-to-edit row. */
val TEXT_ONLY = setOf("anima", "krea", "moss", "moss-base")

/** Whether [model] uses the picture chosen to edit (Anima's guide picture is separate). [qwenEdits]: the installed Qwen
 *  can edit (not the small download, not the graphics-chip version). */
fun takesPicture(model: String, qwenEdits: Boolean) =
    model in NEEDS_PICTURE || model == "klein" || model == "ideogram" || (model == "qwen" && qwenEdits)

/** A guidance slider's range and the model's usual value. */
data class GuidanceSpec(val min: Float, val max: Float, val usual: Float)

/**
 * The guidance slider (and the negative prompt with it) for [model], or null when it has none. Only the MOSS models
 * draw with guidance: every other model is a fast version trained without it, where the setting would do nothing or
 * spoil the picture. [onGpu]: the model draws on the graphics chip, whose engine has no guidance yet.
 */
fun guidanceSpec(model: String, onGpu: Boolean): GuidanceSpec? = if (onGpu) null else when (model) {
    "moss" -> GuidanceSpec(1f, 2f, 1f)        // the 8-step add-on: off (1.0) unless raised a little
    "moss-base" -> GuidanceSpec(1f, 7f, 3f)   // its makers' usual 3
    else -> null
}

/** The guidance [model] draws with: the job's own ([jobValue] > 0), else the model's usual, else 1 (none). */
fun resolvedGuidance(model: String, jobValue: Float): Float =
    if (jobValue > 0f) jobValue else guidanceSpec(model, onGpu = false)?.usual ?: 1f
