package com.anima.npu

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/** Ideogram 4.6 on the graphics chip: its download, where its LoRA layers land, and its latent conversions. */
class GpuIdeogramTest {
    private fun targets(path: String) = LoraModels.IDEOGRAM.layers.first { it.path == path }.targets

    // the engines' tables for Ideogram (tools/pack_ideogram.py): qkv as stored, mlp_in = [w1 8][w3 8] per 16 rows,
    // the time-step layer as b<i>.mod (applied by the engines on the processor)
    @Test fun ideogramLorasHaveAPlaceOnTheGraphicsChip() {
        assertTrue(LoraModels.IDEOGRAM.gpuBuild)
        assertTrue(LoraModels.IDEOGRAM.ready)
        assertEquals("b{i}.qkv", targets("layers.{i}.attention.qkv").single().table)
        assertEquals(listOf(0, 4608, 9216), listOf("q", "k", "v").map { targets("layers.{i}.attention.$it").single().row })
        assertEquals("b{i}.o", targets("layers.{i}.attention.o").single().table)
        val w1 = targets("layers.{i}.feed_forward.w1").single(); val w3 = targets("layers.{i}.feed_forward.w3").single()
        assertEquals("b{i}.mlp_in", w1.table); assertEquals("b{i}.mlp_in", w3.table)
        assertEquals(17, w1.perm.dest(9, 256)); assertEquals(25, w3.perm.dest(9, 256))
        assertEquals("b{i}.down", targets("layers.{i}.feed_forward.w2").single().table)
        assertEquals("b{i}.mod", targets("layers.{i}.adaln_modulation").single().table)
    }

    // diffusers-style files name the output layer to_out (TurboTime) or to_out.0
    @Test fun toOutWithOrWithoutItsIndexIsTheOutputLayer() {
        val o = LoraModels.IDEOGRAM.layers.first { it.path == "layers.{i}.attention.o" }
        assertTrue(o.aliases.containsAll(listOf("layers.{i}.attention.to_out", "layers.{i}.attention.to_out.0")))
    }

    @Test fun ideogramHasAGraphicsChipDownload() {
        assertEquals("ideogram-gpu", ModelStore.IDEOGRAM.gpu?.id)
        assertEquals(true, ModelStore.IDEOGRAM.gpu?.pageUrl?.endsWith("/ideogram-4.6-gpu"))
    }

    // latent.f32: 128 scales then 128 shifts, per channel of a row; Ideogram's latent = Flux.2's * scale + shift
    @Test fun latentsGoBetweenIdeogramsScaleAndFlux2s() {
        val table = FloatArray(256) { if (it < 128) 2f + it else 1f - it }
        val z = FloatArray(2 * 128) { it.toFloat() }
        val flux = GpuEngine.ideogramToFlux2(z, table)
        assertEquals((5f - (1f - 128 - 5)) / (2f + 5), flux[5], 1e-6f)
        assertEquals((133f - (1f - 128 - 5)) / (2f + 5), flux[133], 1e-6f)   // channel 5 of the second row
        assertArrayEquals(z, GpuEngine.flux2ToIdeogram(flux, table), 1e-4f)
    }

    // the small encoder gives (2h, 2w, 32); the engines take rows of 128, channel c * 4 + i * 2 + j
    @Test fun encoderOutputIsPackedTwoByTwoIntoRows() {
        val h = 1; val w = 2
        val e = FloatArray(4 * h * w * 32) { it.toFloat() }
        val r = GpuEngine.packFlux2(e, h, w)
        // row x = 1, channel c = 3 from cell i = 1, j = 0: encoder pixel (1, 2)
        assertEquals(((1 * (2 * w) + 2) * 32 + 3).toFloat(), r[(1 * 32 + 3) * 4 + 2], 0f)
        assertEquals(h * w * 128, r.size)
    }
}
