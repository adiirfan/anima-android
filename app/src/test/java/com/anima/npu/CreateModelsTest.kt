package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.assertFalse
import org.junit.Test

/** Every picture model the app lets people download must be usable on the Create page (Krea was not, 2026-11-24). */
class CreateModelsTest {
    private val menuIds = createChoices(noctq = true).map { it.id }.toSet()
    private val downloadable = (ModelStore.SETUP_PICTURE + ModelStore.PICTURE).map { it.id }.toSet()

    @Test fun everyDownloadableModelIsInTheMenu() =
        assertEquals("downloadable but missing from the Create menu", emptySet<String>(), downloadable - menuIds)

    @Test fun everyMenuModelCanBeDownloaded() =
        assertEquals("in the Create menu but not downloadable", emptySet<String>(), menuIds - downloadable)

    @Test fun menuNamesAreDistinct() {
        val names = createChoices(noctq = true).map { it.name }
        assertEquals(names.size, names.toSet().size)
    }

    @Test fun noctQOnlyWhenPresent() {
        assertTrue(createChoices(noctq = false).none { it.drawing == "noctq" })
        assertTrue(createChoices(noctq = true).any { it.drawing == "noctq" })
    }

    @Test fun pictureGroupsAreMenuModels() {
        assertEquals(emptySet<String>(), (NEEDS_PICTURE + TEXT_ONLY) - menuIds)
        assertEquals(emptySet<String>(), NEEDS_PICTURE intersect TEXT_ONLY)
    }

    /** A model with no prompt slot of its own silently shares (and overwrites) Anima's. */
    @Test fun everyModelKeepsItsOwnPrompt() {
        val s = CreateState()
        for (id in menuIds) { s.model = id; s.prompt = "prompt for $id" }
        for (id in menuIds) { s.model = id; assertEquals("prompt for $id", s.prompt) }
    }

    /** Clearing the active model's prompt leaves the other models' prompts untouched. */
    @Test fun clearingPromptOnlyClearsActiveModel() {
        val s = CreateState()
        for (id in menuIds) { s.model = id; s.prompt = "prompt for $id" }
        s.model = "klein"
        s.prompt = ""
        assertEquals("", s.prompt)
        for (id in menuIds - "klein") { s.model = id; assertEquals("prompt for $id", s.prompt) }
    }

    /** A model with no name of its own shows as "Anima" on the Queue page. */
    @Test fun everyModelHasItsOwnQueueName() {
        for (id in menuIds - "anima") {
            val j = Job("j", 1, id, "qwen", "p", 1, 8, 0, 0, 1f, 0.5f, null, "create")
            assertNotEquals("$id shows as Anima in the queue", "Anima", modelName(j))
        }
    }

    @Test fun mossBaseIsDownloadableAndListed() {
        assertTrue("moss-base" in downloadable)
        assertTrue("moss-base" in menuIds)
    }

    @Test fun mossGuidanceSpecs() {
        assertEquals(GuidanceSpec(1f, 2f, 1f), guidanceSpec("moss", onGpu = false))
        assertEquals(GuidanceSpec(1f, 7f, 3f), guidanceSpec("moss-base", onGpu = false))
    }

    // the fast models: off (1) unless raised, up to 4
    @Test fun fastModelsGetGuidanceOffByDefault() {
        for (m in listOf("anima", "klein", "krea", "qwen", "fibo", "ideogram", "wan")) assertEquals(m, GuidanceSpec(1f, 4f, 1f), guidanceSpec(m, onGpu = false))
    }

    // the upscaler draws nothing from a prompt: no control that does nothing
    @Test fun noGuidanceWhereTheDrawingCannotUseIt() = assertEquals(null, guidanceSpec("upscale", onGpu = false))

    // a Qwen-Image edit's second pass does not fit in a 12 GB phone's memory (the app was killed on the Fold)
    @Test fun noGuidanceForQwenEdits() {
        assertEquals(null, guidanceSpec("qwen", onGpu = false, editing = true))
        assertEquals(GuidanceSpec(1f, 4f, 1f), guidanceSpec("qwen", onGpu = false, editing = false))
        assertEquals(GuidanceSpec(1f, 4f, 1f), guidanceSpec("klein", onGpu = false, editing = true))
    }

    @Test fun kleinGuidanceHiddenOnGpu() = assertEquals(null, guidanceSpec("klein", onGpu = true))

    // the graphics-chip engine has no guidance yet
    @Test fun guidanceHiddenOnGpu() = assertEquals(null, guidanceSpec("moss", onGpu = true))

    @Test fun resolvedGuidanceUsesUsual() {
        assertEquals(3f, resolvedGuidance("moss-base", 0f))
        assertEquals(1f, resolvedGuidance("moss", 0f))
        assertEquals(1.4f, resolvedGuidance("moss", 1.4f))
        assertEquals(1f, resolvedGuidance("anima", 0f))
    }

    // each MOSS model keeps its own guidance and negative prompt, and other models send none
    @Test fun guidanceAndNegativeKeptPerModel() {
        val s = CreateState()
        s.model = "moss"; s.guidances["moss"] = 1.5f; s.negatives["moss"] = "blurry"
        s.model = "moss-base"
        assertEquals(0f, s.jobGuidance()); assertEquals("", s.jobNegative())
        s.model = "moss"
        assertEquals(1.5f, s.jobGuidance()); assertEquals("blurry", s.jobNegative())
        s.model = "upscale"; s.guidances["upscale"] = 4f; s.negatives["upscale"] = "x"
        assertEquals("a model without guidance sends none", 0f, s.jobGuidance()); assertEquals("", s.jobNegative())
    }

    // a Qwen-Image job with a picture to edit must carry no guidance (the second pass does not fit in memory)
    @Test fun qwenEditJobCarriesNoGuidance() {
        val s = CreateState()
        s.model = "qwen"; s.guidances["qwen"] = 2f; s.negatives["qwen"] = "snow"
        assertEquals(0f, s.jobGuidance(editing = true)); assertEquals("", s.jobNegative(editing = true))
        assertEquals(2f, s.jobGuidance(editing = false)); assertEquals("snow", s.jobNegative(editing = false))
        s.model = "klein"; s.guidances["klein"] = 2f
        assertEquals(2f, s.jobGuidance(editing = true))
    }

    // a picture chosen for Klein stayed attached, hidden, after switching to Krea: the job then failed
    @Test fun onlyModelsThatEditGetThePicture() {
        for (m in listOf("klein", "fibo", "wan")) assertTrue(m, takesPicture(m, qwenEdits = false))
        assertTrue(takesPicture("qwen", qwenEdits = true))
        assertFalse(takesPicture("qwen", qwenEdits = false))
        for (m in TEXT_ONLY) assertFalse(m, takesPicture(m, qwenEdits = true))
    }
}
