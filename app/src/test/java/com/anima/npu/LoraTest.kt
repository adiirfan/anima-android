package com.anima.npu

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File

/**
 * Reading a user's LoRA file and turning it into what the engines take. The expected results come from the desktop
 * reference code (tools/lora-check/make_fixture.py), which was checked against the LoRA folded into the full model.
 */
class LoraTest {
    private fun res(name: String) = File(javaClass.classLoader!!.getResource("lora/$name")!!.toURI())
    private fun tmp() = File.createTempFile("lora", ".bin").apply { deleteOnExit() }

    @Test fun kohyaNamesAndMixedNumberTypesAreFound() {
        val f = Lora.scan(res("tiny_kohya.safetensors"))
        assertEquals(4, f.layers.size)
        assertEquals(2, f.skipped)            // the modulation layer and the prompt adapter's layer
        assertEquals(2, f.maxRank)
        val q = f.layers.first { it.block == 0 && it.name == "self_attn_q_proj" }
        assertEquals(1.0, q.alpha, 0.0)       // stored as a 64-bit integer
        val o = f.layers.first { it.block == 1 && it.name == "self_attn_output_proj" }
        assertEquals(3.0, o.alpha, 0.0)       // stored as fp16
        val k = f.layers.first { it.block == 1 && it.name == "cross_attn_k_proj" }
        assertEquals(2.0, k.alpha, 0.0)       // none stored: the rank, so the scale is 1
    }

    @Test fun graphicsChipFileMatchesTheReference() {
        val out = tmp()
        Lora.writeGpu(Lora.scan(res("tiny_kohya.safetensors")), 0.7, out)
        assertArrayEquals(res("tiny_kohya_0.7.ulora").readBytes(), out.readBytes())
    }

    @Test fun aSetOfOneIsTheOldFile() {
        val out = tmp()
        Lora.writeGpu(listOf(Lora.scan(res("tiny_kohya.safetensors")) to 0.7), out)
        assertArrayEquals(res("tiny_kohya_0.7.ulora").readBytes(), out.readBytes())
    }

    /** The same fixed random input for every layer with [k] inputs. */
    private fun probe(k: Int) = java.util.Random(k.toLong()).let { r -> DoubleArray(k) { r.nextGaussian() } }

    /** A ULORA01 file as (table, first row) -> (rank, what its change up . down does to [probe]). */
    private fun changes(f: File): Map<Pair<String, Int>, Pair<Int, DoubleArray>> {
        val b = java.nio.ByteBuffer.wrap(f.readBytes()).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        b.position(8)
        val out = LinkedHashMap<Pair<String, Int>, Pair<Int, DoubleArray>>()
        repeat(b.int) {
            val name = ByteArray(b.int).also { b.get(it) }.toString(Charsets.UTF_8)
            val row = b.int; val r = b.int; val rows = b.int; val k = b.int
            val down = FloatArray(r * k) { b.float }; val up = FloatArray(rows * r) { b.float }
            val x = probe(k)
            val dx = DoubleArray(r) { j -> (0 until k).sumOf { c -> down[j * k + c] * x[c] } }
            out[name to row] = r to DoubleArray(rows) { o -> (0 until r).sumOf { j -> up[o * r + j] * dx[j] } }
        }
        return out
    }

    @Test fun twoLorasAddUp() {
        val a = Lora.scan(res("tiny_kohya.safetensors")); val b = Lora.scan(res("tiny_kohya_b.safetensors"))
        val both = tmp(); val fa = tmp(); val fb = tmp()
        Lora.writeGpu(listOf(a to 0.7, b to 0.5), both)
        Lora.writeGpu(listOf(a to 0.7), fa); Lora.writeGpu(listOf(b to 0.5), fb)
        val got = changes(both); val ca = changes(fa); val cb = changes(fb)
        assertEquals(ca.keys + cb.keys, got.keys)
        assertEquals(5, got["0.sa_qkv" to 0]!!.first)    // rank 2 + rank 3 on the same layer
        assertEquals(3, got["2.l1" to 0]!!.first)        // only the second has it
        assertEquals(2, got["1.ca_kv" to 0]!!.first)     // only the first has it
        for ((key, v) in got) {
            var big = 0.0; var err = 0.0
            for (o in v.second.indices) {
                val want = (ca[key]?.second?.get(o) ?: 0.0) + (cb[key]?.second?.get(o) ?: 0.0)
                big = maxOf(big, Math.abs(want)); err = maxOf(err, Math.abs(want - v.second[o]))
            }
            assertTrue("$key: off by $err of $big", big > 0 && err <= 1e-6 * big)
        }
    }

    @Test fun aZeroStrengthLoraIsLeftOut() {
        val out = tmp()
        Lora.writeGpu(listOf(Lora.scan(res("tiny_kohya.safetensors")) to 0.7, Lora.scan(res("tiny_kohya_b.safetensors")) to 0.0), out)
        assertArrayEquals(res("tiny_kohya_0.7.ulora").readBytes(), out.readBytes())
    }

    @Test fun peftNamesGiveTheSameLayers() {
        val f = Lora.scan(res("tiny_peft.safetensors"))
        assertEquals(4, f.layers.size)
        assertEquals(1, f.skipped)
        val out = tmp()
        Lora.writeGpu(f, 1.0, out)
        assertArrayEquals(res("tiny_peft_1.0.ulora").readBytes(), out.readBytes())
    }

    @Test fun aiChipSlotsMatchTheReference() {
        val want = JSONObject(res("tiny_kohya_slots.json").readText())
        val (la, lb) = Lora.packSlots(Lora.scan(res("tiny_kohya.safetensors")), want.getInt("lo"), want.getInt("hi"),
            want.getInt("rank"), want.getDouble("strength"), want.getDouble("S"))
        for ((name, got) in listOf("la" to la, "lb" to lb)) {
            val w = want.getJSONObject(name)
            val shape = w.getJSONArray("shape")
            assertEquals(name, shape.getInt(0) * shape.getInt(1), got.size)
            var sum = 0.0; var sq = 0.0; val nz = ArrayList<Int>()
            for (i in got.indices) { val v = got[i].toDouble(); sum += v; sq += v * v; if (got[i] != 0f) nz.add(i) }
            assertEquals(name, w.getInt("nnz"), nz.size)
            assertEquals(name, w.getDouble("sum"), sum, 1e-6 * maxOf(1.0, Math.abs(w.getDouble("sum"))))
            assertEquals(name, w.getDouble("sumsq"), sq, 1e-6 * w.getDouble("sumsq"))
            for (key in listOf("first", "last")) {
                val a = w.getJSONArray(key)
                for (j in 0 until a.length()) {
                    val p = a.getJSONArray(j)
                    assertEquals("$name ${p.getInt(0)}", p.getDouble(1).toFloat(), got[p.getInt(0)], 0f)
                }
            }
        }
    }

    @Test fun halfBitsAreExact() {
        val cases = listOf(1f to 0x3C00, -2f to 0xC000, 65504f to 0x7BFF, 0f to 0, 6.1035156e-05f to 0x0400,
            0.33333334f to 0x3555, 5.9604645e-08f to 0x0001, 1e-9f to 0, 1e6f to 0x7C00, Float.POSITIVE_INFINITY to 0x7C00,
            1.0009766f to 0x3C01, 1.0004883f to 0x3C00 /* halfway: to even */, 1.0014648f to 0x3C02 /* halfway: to even */)
        for ((v, h) in cases) assertEquals("$v", h, Lora.half(v).toInt() and 0xffff)
    }

    private fun shorts(b: java.nio.ByteBuffer): ShortArray { val s = b.duplicate().order(b.order()).asShortBuffer(); return ShortArray(s.remaining()).also { s.get(it) } }

    @Test fun aiChipSlotsForOneLoraAreThePackedOnesInFp16() {
        val want = JSONObject(res("tiny_kohya_slots.json").readText())
        val lo = want.getInt("lo"); val hi = want.getInt("hi"); val rank = want.getInt("rank")
        val f = Lora.scan(res("tiny_kohya.safetensors"))
        val (la, lb) = Lora.packSlots(f, lo, hi, rank, 0.7, 256.0)
        val got = Lora.packNpu(listOf(f to 0.7), Lora.NpuSlots(rank, listOf(lo, hi), 256.0))
        assertEquals(2, got.size)
        for ((exp, buf) in listOf(la to got[0], lb to got[1])) {
            val h = shorts(buf)
            assertEquals(exp.size, h.size)
            for (i in exp.indices) assertEquals("at $i", Lora.half(exp[i]), h[i])
        }
    }

    @Test fun twoLorasSitSideBySideInTheRank() {
        val a = Lora.scan(res("tiny_kohya.safetensors")); val b = Lora.scan(res("tiny_kohya_b.safetensors"))
        val ra = a.maxRank; val rb = b.maxRank
        val cuts = listOf(0, 2)
        val got = Lora.packNpu(listOf(a to 1.0, b to 0.5), Lora.NpuSlots(ra + rb, cuts, 256.0))
        val la = shorts(got[0]); val lb = shorts(got[1])
        val (aA, aB) = Lora.packSlots(a, 0, 2, ra, 1.0, 256.0)
        val (bA, bB) = Lora.packSlots(b, 0, 2, rb, 0.5, 256.0)
        val rank = ra + rb; val rows = aA.size / ra; val cols = aB.size / ra
        // where only one LoRA has a layer it takes the first columns; where both do, the first LoRA comes first
        for (row in 0 until rows) for (r in 0 until rank) {
            val g = la[row * rank + r]
            val ea = if (r < ra) aA[row * ra + r] else 0f
            val eb = bA[row * rb + (if (r < ra) r else r - ra).coerceAtMost(rb - 1)]
            assertTrue("A row $row col $r", g == Lora.half(ea) || g == Lora.half(eb) || g.toInt() == 0)
        }
        // every value of both LoRAs' B is somewhere in the combined B (counted after fp16: the tiniest round to 0)
        var nzA = 0; var nzB = 0; var nz = 0
        aB.forEach { if (Lora.half(it).toInt() != 0) nzA++ }; bB.forEach { if (Lora.half(it).toInt() != 0) nzB++ }; lb.forEach { if (it.toInt() != 0) nz++ }
        assertEquals(nzA + nzB, nz)
        assertEquals(rank * cols, lb.size)
    }

    @Test fun aiChipSlotsRefuseMoreRankThanTheyHold() {
        val a = Lora.scan(res("tiny_kohya.safetensors"))
        try {
            Lora.packNpu(listOf(a to 1.0, a to 1.0), Lora.NpuSlots(a.maxRank, listOf(0, 2), 256.0))
            fail("two LoRAs should not fit slots of one LoRA's rank")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("together have rank"))
        }
    }

    @Test fun slotsRefuseALoraTooBigForThem() {
        try {
            Lora.packSlots(Lora.scan(res("tiny_kohya.safetensors")), 0, 2, 1, 1.0, 256.0)
            fail("rank 2 should not fit slots of rank 1")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("rank"))
        }
    }

    @Test fun aFileForAnotherModelIsRefusedPlainly() {
        val f = tmp()
        writeSafetensors(f, mapOf("lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight" to (listOf(2, 320) to FloatArray(640)),
            "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight" to (listOf(320, 2) to FloatArray(640))))
        try { Lora.scan(f); fail("an SD LoRA should be refused") } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("doesn't match any model"))
        }
    }

    @Test fun wrongSizesAreRefusedPlainly() {
        val f = tmp()
        writeSafetensors(f, mapOf("lora_unet_blocks_0_self_attn_q_proj.lora_down.weight" to (listOf(2, 3072) to FloatArray(6144)),
            "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight" to (listOf(2048, 2) to FloatArray(4096))))
        try { Lora.scan(f); fail("3072 inputs should be refused") } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("3072"))
        }
    }

    @Test fun loraTypesThatCannotBeMixedInAreRefused() {
        val f = tmp()
        writeSafetensors(f, mapOf("lora_unet_blocks_0_self_attn_q_proj.lokr_w1" to (listOf(4, 4) to FloatArray(16))))
        try { Lora.scan(f); fail("LoKr should be refused") } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("LoKr"))
        }
    }

    @Test fun aBrokenFileIsRefusedPlainly() {
        val f = tmp().apply { writeBytes(byteArrayOf(1, 2, 3)) }
        try { Lora.scan(f); fail("garbage should be refused") } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("safetensors"))
        }
    }

    /** A float32 .safetensors file with the given tensors (name -> shape, values). */
    private fun writeSafetensors(f: File, t: Map<String, Pair<List<Int>, FloatArray>>) {
        val head = JSONObject(); var off = 0L
        for ((n, v) in t) {
            val end = off + v.second.size * 4L
            head.put(n, JSONObject().put("dtype", "F32").put("shape", org.json.JSONArray(v.first))
                .put("data_offsets", org.json.JSONArray(listOf(off, end))))
            off = end
        }
        val hb = head.toString().toByteArray()
        val bb = java.nio.ByteBuffer.allocate(8 + hb.size + off.toInt()).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        bb.putLong(hb.size.toLong()); bb.put(hb)
        for (v in t.values) for (x in v.second) bb.putFloat(x)
        f.writeBytes(bb.array())
    }

    // ---- lora_slots.json version 2: the other models' AI-chip downloads ----

    private fun layoutDir(json: String) = kotlin.io.path.createTempDirectory("slots").toFile().apply { deleteOnExit(); File(this, "lora_slots.json").writeText(json) }
    private fun animaEntries(lo: Int, hi: Int) = (lo until hi).flatMap { b -> LoraModels.ANIMA.layers.map { "[\"${it.path}\", $b]" } }.joinToString(",")

    @Test fun aLayoutInAnimasOrderGivesAnimasSlotsWithoutItsResidualScale() {
        val f = Lora.scan(res("tiny_kohya.safetensors"))
        val rank = f.maxRank + 2
        val dir = layoutDir("""{"version": 2, "rank": $rank, "prefix": "l", "pieces": {"part0.bin": [${animaEntries(0, 2)}]}}""")
        val lay = Lora.npuLayout(dir) ?: return fail("version 2 not read")
        val (pieces, bufs) = Lora.packNpuLayout(listOf(f to 0.7), lay, LoraModels.ANIMA)
        assertArrayEquals(intArrayOf(0), pieces)
        val (la, lb) = Lora.packSlots(f, 0, 2, rank, 0.7, 1.0)   // S = 1: the piece scales its own layers
        for ((exp, buf) in listOf(la to bufs[0], lb to bufs[1])) {
            val h = shorts(buf)
            assertEquals(exp.size, h.size)
            for (i in exp.indices) assertEquals("at $i", Lora.half(exp[i]), h[i])
        }
    }

    @Test fun slotsPackedThroughAScratchFileMatchAndLeaveNoFile() {
        // Ideogram's rank-128 slots are ~1.1 GB: more than the app's Java memory (direct buffers come from it on
        // Android), so the phone packs them into a mapped scratch file instead
        val f = Lora.scan(res("tiny_kohya.safetensors"))
        val rank = f.maxRank + 2
        val dir = layoutDir("""{"version": 2, "rank": $rank, "pieces": {"b0.bin": [${animaEntries(0, 1)}], "b1.bin": [${animaEntries(1, 2)}]}}""")
        val lay = Lora.npuLayout(dir)!!
        val (_, inMemory) = Lora.packNpuLayout(listOf(f to 0.7), lay, LoraModels.ANIMA)
        val scratch = File(dir, "slots.bin")
        val (pieces, mapped) = Lora.packNpuLayout(listOf(f to 0.7), lay, LoraModels.ANIMA, scratch)
        assertArrayEquals(intArrayOf(0, 1), pieces)
        assertEquals(inMemory.size, mapped.size)
        for (i in mapped.indices) {
            assert(mapped[i] is java.nio.MappedByteBuffer) { "buffer $i is not mapped from the file" }
            assertArrayEquals("buffer $i", shorts(inMemory[i]), shorts(mapped[i]))
        }
        assert(!scratch.exists()) { "the scratch file is left on disk" }
    }

    @Test fun piecesAreNumberedByTheirFileNames() {
        val f = Lora.scan(res("tiny_kohya.safetensors"))
        val q = LoraModels.ANIMA.layers[0].path
        val dir = layoutDir("""{"version": 2, "rank": 8, "pieces": {"b12.bin": [["$q", 1]], "b3.bin": [["$q", 0]]}}""")
        val (pieces, bufs) = Lora.packNpuLayout(listOf(f to 1.0), Lora.npuLayout(dir)!!, LoraModels.ANIMA)
        assertArrayEquals(intArrayOf(3, 12), pieces)
        assertEquals(4, bufs.size)
        // one region each: the q layer's inputs x rank, rank x its outputs
        val sp = LoraModels.ANIMA.layers[0]
        assertEquals(sp.inputs * 8, shorts(bufs[0]).size)
        assertEquals(8 * sp.outputs, shorts(bufs[1]).size)
    }

    @Test fun animasOwnSlotsFileIsNotAVersion2Layout() {
        assertEquals(null, Lora.npuLayout(layoutDir("""{"rank": 32, "cuts": [0, 7, 14, 21, 28], "s": 256}""")))
        assertEquals(null, Lora.npuLayout(kotlin.io.path.createTempDirectory("none").toFile().apply { deleteOnExit() }))
    }

    @Test fun aLayoutRefusesMoreRankThanItHolds() {
        val a = Lora.scan(res("tiny_kohya.safetensors"))
        val dir = layoutDir("""{"version": 2, "rank": ${a.maxRank}, "pieces": {"part0.bin": [${animaEntries(0, 2)}]}}""")
        try {
            Lora.packNpuLayout(listOf(a to 1.0, a to 1.0), Lora.npuLayout(dir)!!, LoraModels.ANIMA)
            fail("two LoRAs should not fit slots of one LoRA's rank")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("together have rank") && e.message!!.contains("Anima"))
        }
    }

    @Test fun tooMuchRankOnAModelWithoutAGraphicsChipBuildDoesNotSuggestOne() {
        val a = Lora.scan(res("tiny_kohya.safetensors"))
        val dir = layoutDir("""{"version": 2, "rank": ${a.maxRank}, "pieces": {"part0.bin": [${animaEntries(0, 2)}]}}""")
        val aiOnly = ModelSpec("anima", LoraModels.ANIMA.headDim, LoraModels.ANIMA.layers, "Anima", checked = true, gpuBuild = false)
        try {
            Lora.packNpuLayout(listOf(a to 1.0, a to 1.0), Lora.npuLayout(dir)!!, aiOnly)
            fail("two LoRAs should not fit slots of one LoRA's rank")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.endsWith("Use fewer LoRAs, or ones of lower rank.") && !e.message!!.contains("graphics chip"))
        }
    }

    @Test fun aFileWithoutANumberTakesItsNumberFromTheIds() {
        val f = Lora.scan(res("tiny_kohya.safetensors"))
        val q = LoraModels.ANIMA.layers[0].path
        val dir = layoutDir("""{"version": 2, "rank": 8, "ids": {"fprep.bin": 1000}, "pieces": {"fprep.bin": [["$q", 0]], "fd2.bin": [["$q", 1]]}}""")
        val (pieces, _) = Lora.packNpuLayout(listOf(f to 1.0), Lora.npuLayout(dir)!!, LoraModels.ANIMA)
        assertArrayEquals(intArrayOf(2, 1000), pieces)
    }
}
