package com.anima.npu

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.draw.drawWithContent
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// The Holo versions of the shared pieces (2026-11-25): flat greys, 2 dp corners, the chosen thing marked by a
// glowing blue bar. Paper.kt hands over to these when the Holo style is on; Paper's own code is untouched.

internal val HoloShape = RoundedCornerShape(2.dp)

/** Corners for a page's own boxes and pictures: [r] under Paper, at most 2 dp under Holo. */
@Composable
fun corners(r: androidx.compose.ui.unit.Dp): androidx.compose.ui.graphics.Shape =
    RoundedCornerShape(if (LocalPaper.current.holo) minOf(r, 2.dp) else r)

/** The same, each corner its own size (chat bubbles). */
@Composable
fun corners(a: androidx.compose.ui.unit.Dp, b: androidx.compose.ui.unit.Dp, c: androidx.compose.ui.unit.Dp,
            d: androidx.compose.ui.unit.Dp): androidx.compose.ui.graphics.Shape =
    if (LocalPaper.current.holo) HoloShape else RoundedCornerShape(a, b, c, d)

/** A round button or badge under Paper; square-ish under Holo, as Android 4 drew them. */
@Composable
fun roundShape(): androidx.compose.ui.graphics.Shape = if (LocalPaper.current.holo) HoloShape else CircleShape

/** Holo's "this one is chosen" mark: a short bar under a button's label, glowing blue when on, grey when off. */
@Composable
private fun ChoiceBar(on: Boolean, p: PaperColors) {
    Box(
        Modifier.fillMaxWidth(0.6f).height(3.dp)
            .drawBehind { if (on) drawRect(p.glow.copy(alpha = 0.35f), Offset(-2.dp.toPx(), -2.dp.toPx()), Size(size.width + 4.dp.toPx(), size.height + 4.dp.toPx())) }
            .clip(RoundedCornerShape(1.dp)).background(if (on) p.glow else p.switchOff),
    )
}

@Composable
internal fun HoloCard(modifier: Modifier, padding: PaddingValues, content: @Composable ColumnScope.() -> Unit) {
    val p = LocalPaper.current
    Column(modifier.clip(HoloShape).background(p.card).border(1.dp, p.cardLine, HoloShape).padding(padding), content = content)
}

/** Android 4's list heading: small blue capitals with a thin blue line under them. */
@Composable
internal fun HoloSectionLabel(text: String, modifier: Modifier, trailing: (@Composable () -> Unit)? = null) {
    val p = LocalPaper.current
    Column(modifier.fillMaxWidth().padding(start = 4.dp, end = 4.dp, top = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(text.uppercase(), Modifier.weight(1f), fontSize = 13.sp, fontWeight = FontWeight.Bold, letterSpacing = 0.5.sp,
                color = p.link, maxLines = 1, overflow = TextOverflow.Ellipsis)
            trailing?.invoke()
        }
        Spacer(Modifier.height(4.dp))
        HorizontalDivider(thickness = 1.dp, color = p.glow.copy(alpha = 0.6f))
    }
}

/** A grey choice button; the chosen one has the glowing bar under its label. Used for Pill and Segmented. */
@Composable
internal fun HoloChoice(text: String, selected: Boolean, enabled: Boolean, modifier: Modifier, tab: Boolean = false,
                        choice: Boolean = true, side: Dp = 12.dp, onClick: () -> Unit) {
    val p = LocalPaper.current
    Surface(
        onClick = onClick, enabled = enabled, shape = HoloShape, color = p.button, contentColor = p.text,
        border = BorderStroke(1.dp, p.buttonEdge),
        modifier = modifier.heightIn(min = 44.dp).semantics { this.selected = selected; if (tab) role = Role.Tab },
    ) {
        Column(
            Modifier.width(IntrinsicSize.Max).padding(horizontal = side, vertical = 6.dp),
            horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center,
        ) {
            Text(text, fontSize = 14.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
                color = if (enabled) p.text else p.muted)
            // a plain action button ("Open", "Retry") has no bar: only one of a set of choices does
            if (choice || selected) { Spacer(Modifier.height(5.dp)); ChoiceBar(selected, p) }
        }
    }
}

@Composable
internal fun HoloSegmented(options: List<String>, selected: Int, modifier: Modifier, onSelect: (Int) -> Unit) {
    Row(modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        options.forEachIndexed { i, label ->
            HoloChoice(label, i == selected, true, Modifier.weight(1f), tab = true, side = 4.dp) { onSelect(i) }
        }
    }
}

/** The page's main action: a grey button with blue words and a blue line along its bottom. */
@Composable
internal fun HoloBigButton(text: String, icon: ImageVector?, enabled: Boolean, busy: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val p = LocalPaper.current
    val ink = if (enabled) p.buttonText else p.muted
    Surface(
        onClick = onClick, enabled = enabled, shape = HoloShape, color = p.button, contentColor = ink,
        border = BorderStroke(1.dp, p.buttonEdge),
        modifier = modifier.height(56.dp).semantics { role = Role.Button }
            // drawn over the button: a line drawn behind it is hidden by the button's own fill
            .drawWithContent { drawContent(); if (enabled) drawRect(p.glow, Offset(0f, size.height - 2.dp.toPx()), Size(size.width, 2.dp.toPx())) },
    ) {
        Row(horizontalArrangement = Arrangement.Center, verticalAlignment = Alignment.CenterVertically) {
            if (busy) { CircularProgressIndicator(Modifier.size(18.dp), color = ink, strokeWidth = 2.dp); Spacer(Modifier.width(8.dp)) }
            else if (icon != null) { Icon(icon, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp)) }
            Text(text, fontSize = 16.sp, fontWeight = FontWeight.Bold, letterSpacing = 0.4.sp)
        }
    }
}

/** The quiet button for an optional extra: under Holo just a plain grey button. */
@Composable
internal fun HoloPlainButton(text: String, icon: ImageVector?, enabled: Boolean, onClick: () -> Unit) {
    val p = LocalPaper.current
    Surface(onClick = onClick, enabled = enabled, shape = HoloShape, color = p.button, border = BorderStroke(1.dp, p.buttonEdge),
        modifier = Modifier.heightIn(min = 44.dp).semantics { role = Role.Button }) {
        Row(Modifier.padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (icon != null) Icon(icon, null, Modifier.size(16.dp), tint = p.muted)
            Text(text, fontSize = 15.sp, color = if (enabled) p.text else p.muted)
        }
    }
}

/** The Queue button in the top bar. It sits on the dark bar in both Holo brightnesses, so its colours are fixed. */
@Composable
internal fun HoloQueueChip(waiting: Int, modifier: Modifier, onClick: () -> Unit) {
    val p = LocalPaper.current
    Surface(onClick = onClick, shape = HoloShape, color = Color(0xFF3A3A3A), contentColor = p.onBar,
        border = BorderStroke(1.dp, Color(0xFF4A4A4A)), modifier = modifier.height(36.dp)) {
        Row(Modifier.padding(horizontal = 10.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Queue", fontSize = 14.sp)
            if (waiting > 0) Box(Modifier.defaultMinSize(minWidth = 18.dp).height(18.dp).clip(HoloShape).background(p.glow)
                .padding(horizontal = 5.dp), contentAlignment = Alignment.Center) {
                Text("$waiting", style = BadgeNumber.copy(fontFamily = null), color = Color(0xFF101010))
            }
        }
    }
}

/** Holo's drop-down: the choice as plain text over a thin line, with a small triangle in the corner. */
@Composable
internal fun HoloSpinner(text: String, enabled: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val p = LocalPaper.current
    val ink = if (enabled) p.text else p.muted
    Box(
        modifier.heightIn(min = 40.dp).defaultMinSize(minWidth = 110.dp)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .drawBehind {
                val w = 1.dp.toPx(); val t = 8.dp.toPx(); val r = size.width - 2.dp.toPx(); val b = size.height - 3.dp.toPx()
                drawRect(p.muted, Offset(0f, size.height - w), Size(size.width, w))
                drawPath(Path().apply { moveTo(r, b - t); lineTo(r, b); lineTo(r - t, b); close() }, ink)
            }
            .padding(start = 8.dp, end = 24.dp),
        contentAlignment = Alignment.CenterStart,
    ) { Text(text, fontSize = 16.sp, color = ink, maxLines = 1, overflow = TextOverflow.Ellipsis) }
}

/** Holo's slider: a thin line, blue up to the knob, and a round blue knob with a faint halo. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun HoloSlider(value: Float, onValueChange: (Float) -> Unit, valueRange: ClosedFloatingPointRange<Float>, steps: Int,
                        enabled: Boolean, modifier: Modifier) {
    val p = LocalPaper.current
    val on = if (enabled) p.glow else p.switchOff
    Slider(
        value, onValueChange, modifier, enabled = enabled, valueRange = valueRange, steps = steps,
        thumb = {
            Box(Modifier.size(28.dp), contentAlignment = Alignment.Center) {
                Box(Modifier.size(28.dp).clip(CircleShape).background(on.copy(alpha = 0.25f)))
                Box(Modifier.size(12.dp).clip(CircleShape).background(on))
            }
        },
        track = { st ->
            val span = st.valueRange.endInclusive - st.valueRange.start
            val f = if (span > 0f) ((st.value - st.valueRange.start) / span).coerceIn(0f, 1f) else 0f
            Canvas(Modifier.fillMaxWidth().height(2.dp)) {
                drawRect(p.switchOff)
                drawRect(on, size = Size(size.width * f, size.height))
            }
        },
    )
}
