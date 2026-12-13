package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class MossReaderTest {
    // at guidance 1 there is no second pass: a typed negative prompt must not cost a second reader run
    @Test fun secondPromptRules() {
        assertNull(MossReader.secondPrompt(1f, "text"))
        assertEquals("text", MossReader.secondPrompt(1.5f, "  text "))
        assertEquals("", MossReader.secondPrompt(3f, ""))
    }
}
