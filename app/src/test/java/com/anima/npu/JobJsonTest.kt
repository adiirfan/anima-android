package com.anima.npu

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test

class JobJsonTest {
    private fun job(model: String, steps: Int, sampler: String = "", scheduler: String = "") =
        Job("j", 1, model, "qwen", "p", 1, steps, 0, 0, 1f, 0.5f, null, "create", sampler = sampler, scheduler = scheduler)

    @Test fun samplingSurvivesSaving() {
        val back = Job.fromJson(job("klein", 12, "dpmpp_2m", "karras").toJson())
        assertEquals(12, back.steps); assertEquals("dpmpp_2m", back.sampler); assertEquals("karras", back.scheduler)
    }

    @Test fun lorasSurviveSaving() {
        val set = listOf(LoraUse("a.safetensors", 0.8f), LoraUse("b.safetensors", 0.6f))
        val back = Job.fromJson(JSONObject(job("anima", 8).copy(loras = set).toJson().toString()))
        assertEquals(set, back.loras)
    }

    @Test fun kleinJobKeepsItsLoras() {
        val set = listOf(LoraUse("k1.safetensors", 1f), LoraUse("k2.safetensors", 0.35f))
        val back = Job.fromJson(JSONObject(job("klein", 0).copy(loras = set).toJson().toString()))
        assertEquals("klein", back.model); assertEquals(set, back.loras)
    }

    @Test fun oldSingleLoraReadsAsAListOfOne() {
        val o = job("anima", 8).toJson().apply { remove("loras"); put("lora", "mikko.safetensors"); put("loraStrength", 0.65) }
        assertEquals(listOf(LoraUse("mikko.safetensors", 0.65f)), Job.fromJson(JSONObject(o.toString())).loras)
        val none = job("anima", 8).toJson().apply { remove("loras") }
        assertEquals(emptyList<LoraUse>(), Job.fromJson(JSONObject(none.toString())).loras)
    }

    @Test fun guidanceAndNegativeRoundTrip() {
        val back = Job.fromJson(JSONObject(job("moss", 0).copy(guidance = 1.5f, negative = "blurry, text").toJson().toString()))
        assertEquals(1.5f, back.guidance); assertEquals("blurry, text", back.negative)
    }

    @Test fun oldJobHasUsualGuidance() {
        // jobs queued by the app before guidance existed: the model's usual guidance, no negative prompt
        val old = job("moss", 0).toJson().apply { remove("guidance"); remove("negative") }
        val back = Job.fromJson(JSONObject(old.toString()))
        assertEquals(0f, back.guidance); assertEquals("", back.negative)
    }

    @Test fun oldJobsDrawTheUsualSteps() {
        // before 2026-11-25 every job carried "steps" (8 from chat, the Create page's Anima count otherwise), which
        // only Anima used: the other models must not suddenly draw that many
        val old = job("klein", 8).toJson().apply { remove("drawSteps"); remove("sampler"); remove("scheduler") }
        val k = Job.fromJson(JSONObject(old.toString()))
        assertEquals(0, k.steps); assertEquals("", k.sampler); assertEquals("", k.scheduler)
        val a = Job.fromJson(JSONObject(job("anima", 6).toJson().apply { remove("drawSteps") }.toString()))
        assertEquals(6, a.steps)
    }
}
