package com.anima.npu

import android.graphics.Bitmap
import kotlin.math.roundToInt

/**
 * Where to cut the result's shape out of a chosen picture (the picture to edit, animate, or Anima's guide): [cx], [cy]
 * the frame's centre as a fraction of the picture's width and height, [zoom] 1 = the biggest frame of that shape that
 * fits, 2 = half as wide and high. The default is the centre, which is what the app always cut before.
 */
data class CropBox(val cx: Float = 0.5f, val cy: Float = 0.5f, val zoom: Float = 1f) {
    /** The same frame with its centre pulled back to where the frame really sits (inside the picture). */
    fun clamped(srcW: Int, srcH: Int, aspect: Float): CropBox {
        val r = cropRect(srcW, srcH, aspect, this)
        return CropBox((r.x + r.w / 2f) / srcW, (r.y + r.h / 2f) / srcH, zoom.coerceIn(1f, MAX_CROP_ZOOM))
    }
}

data class CropRect(val x: Int, val y: Int, val w: Int, val h: Int)

/** How far the frame can zoom in: an eighth of the picture's width or height. */
const val MAX_CROP_ZOOM = 8f

/** The part of a [srcW] x [srcH] picture to keep for a result of shape [aspect] (width / height), in pixels. */
fun cropRect(srcW: Int, srcH: Int, aspect: Float, box: CropBox): CropRect {
    val z = box.zoom.coerceIn(1f, MAX_CROP_ZOOM)
    val (bw0, bh0) = if (srcW.toFloat() / srcH > aspect) srcH * aspect to srcH.toFloat() else srcW.toFloat() to srcW / aspect
    val w = (bw0 / z).toInt().coerceIn(1, srcW)
    val h = (bh0 / z).toInt().coerceIn(1, srcH)
    val x = (box.cx * srcW - w / 2f).roundToInt().coerceIn(0, srcW - w)
    val y = (box.cy * srcH - h / 2f).roundToInt().coerceIn(0, srcH - h)
    return CropRect(x, y, w, h)
}

/** The framed part of [src]; the drawing then only scales it (its own centre cut no longer removes anything). */
fun cropTo(src: Bitmap, aspect: Float, box: CropBox): Bitmap {
    val r = cropRect(src.width, src.height, aspect, box)
    return if (r.x == 0 && r.y == 0 && r.w == src.width && r.h == src.height) src else Bitmap.createBitmap(src, r.x, r.y, r.w, r.h)
}
