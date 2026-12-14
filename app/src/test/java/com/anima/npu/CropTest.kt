package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Test

class CropTest {
    // a wide 1000x500 picture, a square result: the centre square, as the app always cut before
    @Test fun defaultIsTheCentre() {
        assertEquals(CropRect(250, 0, 500, 500), cropRect(1000, 500, 1f, CropBox()))
        assertEquals(CropRect(0, 250, 500, 500), cropRect(500, 1000, 1f, CropBox()))
    }

    // moved fully left or right, the frame stops at the picture's edge
    @Test fun frameStaysInsideThePicture() {
        assertEquals(CropRect(0, 0, 500, 500), cropRect(1000, 500, 1f, CropBox(cx = 0f)))
        assertEquals(CropRect(500, 0, 500, 500), cropRect(1000, 500, 1f, CropBox(cx = 1f)))
        assertEquals(CropRect(500, 0, 500, 500), cropRect(1000, 500, 1f, CropBox(cx = 5f, cy = -3f)))
    }

    // zoomed in twice, the frame is half as wide and high, around the chosen point
    @Test fun zoomShrinksTheFrame() {
        assertEquals(CropRect(125, 125, 250, 250), cropRect(1000, 500, 1f, CropBox(cx = 0.25f, cy = 0.5f, zoom = 2f)))
    }

    // never bigger than the picture (zoom below 1) and never smaller than an eighth of it
    @Test fun zoomIsLimited() {
        assertEquals(cropRect(1000, 500, 1f, CropBox()), cropRect(1000, 500, 1f, CropBox(zoom = 0.3f)))
        assertEquals(CropRect(469, 219, 62, 62), cropRect(1000, 500, 1f, CropBox(zoom = 50f)))
    }

    // a tall 9:16 result from a wide picture keeps the result's shape
    @Test fun tallResultFromAWidePicture() {
        val r = cropRect(1600, 900, 576f / 1024f, CropBox())
        assertEquals(900, r.h); assertEquals(506, r.w); assertEquals((1600 - 506) / 2, r.x)
    }

    // the stored point is pulled back inside, so dragging past an edge does not leave a dead zone to drag back through
    @Test fun clampedPullsThePointBackInside() {
        val c = CropBox(cx = -1f, cy = 0.5f).clamped(1000, 500, 1f)
        assertEquals(0.25f, c.cx, 1e-4f)
        assertEquals(CropRect(0, 0, 500, 500), cropRect(1000, 500, 1f, c))
    }
}
