package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Each model's own LoRA set on Create, and when a drawing with LoRAs is refused. */
class LoraPerModelTest {
    @Test fun eachModelKeepsItsOwnSet() {
        val s = CreateState()
        s.loras("anima").add(LoraUse("a.safetensors", 1f))
        s.loras("klein").add(LoraUse("k.safetensors", 0.5f))
        assertEquals(listOf("a.safetensors"), s.loras("anima").map { it.name })
        assertEquals(listOf("k.safetensors"), s.loras("klein").map { it.name })
        s.model = "klein"
        assertEquals(listOf("k.safetensors"), s.loras().map { it.name })
        assertTrue(s.loras("wan").isEmpty())
    }

    @Test fun aJobCarriesTheSetOnlyForModelsThatTakeLoras() {
        val s = CreateState()
        s.loras("qwen").add(LoraUse("q.safetensors", 1f))
        assertEquals(1, s.jobLoras("qwen").size)
        s.loras("ling").add(LoraUse("x.safetensors", 1f))
        assertTrue(s.jobLoras("ling").isEmpty())
    }

    @Test fun drawingRefusesWhatItCannotDrawYet() {
        assertNull(Loras.refusal("anima", onGpu = true))
        assertEquals("LoRAs need Anima on the graphics chip: switch it on the models page", Loras.refusal("anima", onGpu = false))
        assertEquals("LoRAs don't work with Toy yet", Loras.refusal(ModelSpec("toy", 128, emptyList(), "Toy"), onGpu = true))
        for (m in listOf("klein", "krea", "qwen", "fibo", "moss", "wan")) assertNull(m, Loras.refusal(m, onGpu = true))
        assertEquals("ling can't use LoRAs", Loras.refusal("ling", onGpu = true))
    }
}
