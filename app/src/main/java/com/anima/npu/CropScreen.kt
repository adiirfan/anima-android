package com.anima.npu

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties

/**
 * The chosen picture with a frame of the result's shape ([aspect], width / height) on it: drag to move the frame,
 * pinch to make it smaller or bigger. [onDone] gets the new frame; leaving with Back keeps the old one.
 */
@Composable
fun CropDialog(picture: Bitmap, aspect: Float, start: CropBox, onDone: (CropBox?) -> Unit) {
    Dialog(onDismissRequest = { onDone(null) }, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        CropEditor(picture, aspect, start, onDone)
    }
}

/** The editor itself, without the dialog window (the on-phone test drives this). */
@Composable
fun CropEditor(picture: Bitmap, aspect: Float, start: CropBox, onDone: (CropBox?) -> Unit) {
    var box by remember(picture, aspect) { mutableStateOf(start.clamped(picture.width, picture.height, aspect)) }
    Column(Modifier.fillMaxSize().background(Color(0xFF111215)).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Drag the frame to choose the part to use. Pinch to zoom in or out.", color = Color.White,
            style = MaterialTheme.typography.bodyMedium)
        BoxWithConstraints(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
            val density = LocalDensity.current
            // the picture fitted to the space, and how many screen pixels one picture pixel takes
            val fit = minOf(constraints.maxWidth.toFloat() / picture.width, constraints.maxHeight.toFloat() / picture.height)
            val shownW = picture.width * fit
            val shownH = picture.height * fit
            val r = cropRect(picture.width, picture.height, aspect, box)
            Box(Modifier.size(with(density) { shownW.toDp() }, with(density) { shownH.toDp() })
                .testTag("crop-area")
                .semantics { contentDescription = "frame %.3f %.3f %.2f".format(box.cx, box.cy, box.zoom) }
                .pointerInput(picture, aspect, fit) {
                    detectTransformGestures { _, pan, zoom, _ ->
                        val b = box   // the live value: several moves can arrive before the screen redraws
                        box = CropBox(b.cx + pan.x / fit / picture.width, b.cy + pan.y / fit / picture.height, b.zoom * zoom)
                            .clamped(picture.width, picture.height, aspect)
                    }
                }) {
                Image(picture.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
                Canvas(Modifier.fillMaxSize()) {
                    val l = r.x * fit; val t = r.y * fit; val w = r.w * fit; val h = r.h * fit
                    val dim = Color.Black.copy(alpha = 0.55f)
                    drawRect(dim, Offset.Zero, Size(size.width, t))                        // above the frame
                    drawRect(dim, Offset(0f, t + h), Size(size.width, size.height - t - h)) // below
                    drawRect(dim, Offset(0f, t), Size(l, h))                                // left
                    drawRect(dim, Offset(l + w, t), Size(size.width - l - w, h))             // right
                    drawRect(Color.White, Offset(l, t), Size(w, h), style = Stroke(2.dp.toPx()))
                    for (i in 1..2) {   // thirds, to help place a face or a horizon
                        drawLine(Color.White.copy(alpha = 0.4f), Offset(l + w * i / 3, t), Offset(l + w * i / 3, t + h), 1.dp.toPx())
                        drawLine(Color.White.copy(alpha = 0.4f), Offset(l, t + h * i / 3), Offset(l + w, t + h * i / 3), 1.dp.toPx())
                    }
                }
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End)) {
            Pill("Centre", modifier = Modifier.testTag("crop-centre")) { box = CropBox().clamped(picture.width, picture.height, aspect) }
            Pill("Cancel", modifier = Modifier.testTag("crop-cancel")) { onDone(null) }
            Pill("Done", selected = true, modifier = Modifier.testTag("crop-done")) { onDone(box) }
        }
    }
}

/** The small preview of a chosen picture: only the framed part, in the result's shape. Tapping it opens the frame screen. */
@Composable
fun FramedThumb(picture: Bitmap, aspect: Float, box: CropBox, enabled: Boolean, tag: String, onClick: () -> Unit) {
    val part = remember(picture, aspect, box) { cropTo(picture, aspect, box) }
    val w = (64 * aspect.coerceIn(0.5f, 2f)).dp
    Image(part.asImageBitmap(), "Picture: tap to choose the part to use", contentScale = ContentScale.Crop,
        modifier = Modifier.size(w, 64.dp).clip(RoundedCornerShape(10.dp)).testTag(tag).clickable(enabled = enabled, onClick = onClick))
}
