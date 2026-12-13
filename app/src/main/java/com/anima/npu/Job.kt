package com.anima.npu

import org.json.JSONArray
import org.json.JSONObject

/** One LoRA of a drawing: a file name in the app's LoRA list (Loras) and its strength (0 to 2). */
data class LoraUse(val name: String, val strength: Float)

fun lorasToJson(l: List<LoraUse>): JSONArray =
    JSONArray().apply { l.forEach { put(JSONObject().put("name", it.name).put("strength", it.strength.toDouble())) } }

/** "loras" as saved since 2026-11-25; earlier the same day one "lora" with "loraStrength"; else none. */
fun lorasFromJson(o: JSONObject): List<LoraUse> {
    o.optJSONArray("loras")?.let { a ->
        return List(a.length()) { i -> a.getJSONObject(i).let { LoraUse(it.getString("name"), it.optDouble("strength", 1.0).toFloat()) } }
    }
    val one = o.optString("lora", "")
    return if (one.isEmpty()) emptyList() else listOf(LoraUse(one, o.optDouble("loraStrength", 1.0).toFloat()))
}

enum class JobState { WAITING, DRAWING, DONE, FAILED, CANCELLED }

/**
 * One picture to draw. [sourceFile]: the guide picture (Anima) or the picture to edit (Klein/Qwen), saved in the
 * queue folder. [origin]: "create" or "chat:<conversation id>". [model]: "anima", "klein", "qwen", "fibo" (edits only) "moss" (no edits) "wan" (a clip from the source picture) or "upscale" (the source picture 4x bigger); [qwenDrawing]: Qwen's drawing files, "qwen" or "noctq".
 */
data class Job(
    val id: String, val created: Long, val model: String, val qwenDrawing: String, val prompt: String,
    val seed: Long, val steps: Int, val tier: Int, val shape: Int, val guideStrength: Float, val guideEnd: Float,
    val sourceFile: String?, val origin: String,
    val state: JobState = JobState.WAITING, val resultUri: String? = null, val error: String? = null,
    val ms: Long = 0, val width: Int = 0, val height: Int = 0,
    val tries: Int = 0,  // times the app was closed while drawing it
    // [steps]: Anima's step count; for the other models 0 = the model's usual count. [sampler] / [scheduler]: a
    // name from Sampling, "" = the model's own.
    val sampler: String = "", val scheduler: String = "",
    // [loras]: Anima's LoRAs, in the order chosen (at most 4)
    val loras: List<LoraUse> = emptyList(),
    // [guidance]: how strongly the picture follows the prompt over the negative prompt (MOSS models only); 0 = the
    // model's usual. [negative]: what to steer away from, used only when guidance is above 1.
    val guidance: Float = 0f, val negative: String = "",
) {
    fun toJson(): JSONObject = JSONObject().put("id", id).put("created", created).put("model", model)
        .put("qwenDrawing", qwenDrawing).put("prompt", prompt).put("seed", seed).put("steps", steps).put("tier", tier)
        .put("shape", shape).put("guideStrength", guideStrength.toDouble()).put("guideEnd", guideEnd.toDouble())
        .put("sourceFile", sourceFile ?: JSONObject.NULL).put("origin", origin).put("state", state.name)
        .put("resultUri", resultUri ?: JSONObject.NULL).put("error", error ?: JSONObject.NULL)
        .put("ms", ms).put("width", width).put("height", height).put("tries", tries)
        .put("drawSteps", steps).put("sampler", sampler).put("scheduler", scheduler)
        .put("loras", lorasToJson(loras))
        .put("guidance", guidance.toDouble()).put("negative", negative)

    companion object {
        private fun JSONObject.str(k: String): String? = if (!has(k) || isNull(k)) null else getString(k)
        fun fromJson(o: JSONObject) = Job(
            o.getString("id"), o.getLong("created"), o.getString("model"), o.optString("qwenDrawing", "qwen"),
            // jobs saved before 2026-11-25 carried a step count only Anima used: the others draw their usual count
            o.getString("prompt"), o.getLong("seed"),
            if (o.has("drawSteps")) o.getInt("drawSteps") else if (o.getString("model") == "anima") o.getInt("steps") else 0,
            o.getInt("tier"), o.getInt("shape"),
            o.getDouble("guideStrength").toFloat(), o.getDouble("guideEnd").toFloat(), o.str("sourceFile"),
            o.getString("origin"), JobState.valueOf(o.getString("state")), o.str("resultUri"), o.str("error"),
            o.optLong("ms"), o.optInt("width"), o.optInt("height"), o.optInt("tries"),
            o.optString("sampler", ""), o.optString("scheduler", ""),
            lorasFromJson(o),
            o.optDouble("guidance", 0.0).toFloat(), o.optString("negative", ""),
        )
    }
}
