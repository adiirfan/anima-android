package com.anima.npu

import android.graphics.Bitmap
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.pinch
import androidx.compose.ui.test.swipe
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/** The frame screen on a real phone: dragging moves the frame, pinching zooms it, Done hands it back, Cancel does not. */
@RunWith(AndroidJUnit4::class)
class CropCheck {
    @get:Rule val rule = createComposeRule()
    private val wide = Bitmap.createBitmap(1000, 500, Bitmap.Config.ARGB_8888)

    @Test fun dragRightMovesTheFrameRight() {
        var got: CropBox? = null
        rule.setContent { CropEditor(wide, 1f, CropBox()) { got = it } }
        rule.onNodeWithTag("crop-area").performTouchInput { swipe(center, center + Offset(width * 0.2f, 0f), 400) }
        rule.onNodeWithTag("crop-done").performClick()
        rule.waitForIdle()
        assertTrue("frame moved right: $got", got!!.cx > 0.6f)
        assertEquals(0.5f, got!!.cy, 0.01f)
    }

    @Test fun pinchOutZoomsIn() {
        var got: CropBox? = null
        rule.setContent { CropEditor(wide, 1f, CropBox()) { got = it } }
        rule.onNodeWithTag("crop-area").performTouchInput {
            pinch(center - Offset(20f, 0f), center - Offset(width * 0.3f, 0f), center + Offset(20f, 0f), center + Offset(width * 0.3f, 0f), 500)
        }
        rule.onNodeWithTag("crop-done").performClick()
        rule.waitForIdle()
        assertTrue("zoomed in: $got", got!!.zoom > 1.5f)
    }

    @Test fun cancelKeepsTheOldFrame() {
        var called = false
        var got: CropBox? = CropBox()
        rule.setContent { CropEditor(wide, 1f, CropBox(cx = 0.2f)) { called = true; got = it } }
        rule.onNodeWithTag("crop-area").performTouchInput { swipe(center, center + Offset(width * 0.2f, 0f), 400) }
        rule.onNodeWithTag("crop-cancel").performClick()
        rule.waitForIdle()
        assertTrue(called); assertNull(got)
    }

    @Test fun centreButtonPutsItBack() {
        var got: CropBox? = null
        rule.setContent { CropEditor(wide, 1f, CropBox(cx = 0.1f, zoom = 3f)) { got = it } }
        rule.onNodeWithTag("crop-centre").performClick()
        rule.onNodeWithTag("crop-done").performClick()
        rule.waitForIdle()
        assertEquals(CropBox(), got)
    }
}
