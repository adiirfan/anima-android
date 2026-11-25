package com.anima.npu

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.luminance
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ThemeTest {
    @Test fun blackIsPureBlack() = assertEquals(Color(0xFF000000), paperColors(true).background)

    @Test fun lightBackground() = assertEquals(Color(0xFFF4F5F7), paperColors(false).background)

    @Test fun accentSameInBoth() {
        assertEquals(Color(0xFF3B5BDB), paperColors(true).accent)
        assertEquals(Color(0xFF3B5BDB), paperColors(false).accent)
    }

    @Test fun blackCardsHaveBorderNotShadow() {
        val p = paperColors(true)
        assertEquals(Color(0xFF1F2125), p.cardLine)
        assertFalse(p.cardShadow)
        assertTrue(paperColors(false).cardShadow)
    }

    @Test fun readableText() {
        for (black in listOf(true, false)) {
            val p = paperColors(black)
            for ((name, c) in listOf("text" to p.text, "muted" to p.muted, "link" to p.link)) {
                assertTrue("$name on background, black=$black", contrast(c, p.background) >= 4.5)
                assertTrue("$name on card, black=$black", contrast(c, p.card) >= 4.5)
            }
        }
    }

    @Test fun schemeUsesPaperBackground() = assertEquals(Color(0xFF000000), paperScheme(paperColors(true), true).background)

    @Test fun holoDarkPage() = assertEquals(Color(0xFF101010), holoColors(true).background)

    @Test fun holoLightPage() = assertEquals(Color(0xFFF3F3F3), holoColors(false).background)

    @Test fun holoBarIsDarkInBoth() {
        for (dark in listOf(true, false)) {
            assertEquals(Color(0xFF222222), holoColors(dark).bar)
            assertEquals(Color(0xFF33B5E5), holoColors(dark).glow)
            assertTrue(holoColors(dark).holo)
        }
    }

    @Test fun holoReadableText() {
        for (dark in listOf(true, false)) {
            val p = holoColors(dark)
            for ((name, c) in listOf("text" to p.text, "muted" to p.muted, "link" to p.link)) {
                assertTrue("$name on background, dark=$dark", contrast(c, p.background) >= 4.5)
                assertTrue("$name on card, dark=$dark", contrast(c, p.card) >= 4.5)
            }
            assertTrue("button text, dark=$dark", contrast(p.buttonText, p.button) >= 4.5)
            assertTrue("text on button, dark=$dark", contrast(p.text, p.button) >= 4.5)
            assertTrue("bar title, dark=$dark", contrast(p.onBar, p.bar) >= 4.5)
            assertTrue("on accent, dark=$dark", contrast(p.onAccent, p.accent) >= 4.5)
        }
    }

    @Test fun paperIsNotHolo() {
        for (b in listOf(true, false)) {
            assertEquals(paperColors(b), appColors(AppStyle.PAPER, b))
            assertFalse(appColors(AppStyle.PAPER, b).holo)
            assertEquals(holoColors(b), appColors(AppStyle.HOLO, b))
        }
    }

    private fun contrast(a: Color, b: Color): Double {
        val la = a.luminance() + 0.05
        val lb = b.luminance() + 0.05
        return maxOf(la, lb).toDouble() / minOf(la, lb)
    }
}
