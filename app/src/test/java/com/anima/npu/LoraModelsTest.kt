package com.anima.npu

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Which model a LoRA is for, and where its rows land in the engines' tables (LoraModels, Lora.writeGpu). */
class LoraModelsTest {
    private fun res(name: String) = File(javaClass.classLoader!!.getResource("lora/$name")!!.toURI())
    private fun tmp() = File.createTempFile("lora", ".bin").apply { deleteOnExit() }

    /** A float32 .safetensors file with the given tensors (name -> shape, values). */
    private fun safetensors(t: Map<String, Pair<List<Int>, FloatArray>>): File {
        val f = tmp()
        val head = JSONObject(); var off = 0L
        for ((n, v) in t) {
            val end = off + v.second.size * 4L
            head.put(n, JSONObject().put("dtype", "F32").put("shape", JSONArray(v.first)).put("data_offsets", JSONArray(listOf(off, end))))
            off = end
        }
        val hb = head.toString().toByteArray()
        val bb = ByteBuffer.allocate(8 + hb.size + off.toInt()).order(ByteOrder.LITTLE_ENDIAN)
        bb.putLong(hb.size.toLong()); bb.put(hb)
        for (v in t.values) for (x in v.second) bb.putFloat(x)
        f.writeBytes(bb.array())
        return f
    }
    private fun rnd(n: Int, seed: Int) = java.util.Random(seed.toLong()).let { r -> FloatArray(n) { r.nextGaussian().toFloat() } }

    /** The entries of a ULORA01 file: name, first row, rank, rows, inputs, down, up. */
    private class Entry(val name: String, val row: Int, val r: Int, val rows: Int, val k: Int, val down: FloatArray, val up: FloatArray)
    private fun entries(f: File): List<Entry> {
        val b = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        b.position(8)
        return List(b.int) {
            val name = ByteArray(b.int).also { b.get(it) }.toString(Charsets.UTF_8)
            val row = b.int; val r = b.int; val rows = b.int; val k = b.int
            Entry(name, row, r, rows, k, FloatArray(r * k) { b.float }, FloatArray(rows * r) { b.float })
        }
    }

    @Test fun detectFindsAnimaForTheOldFixtures() {
        assertEquals("anima", Lora.detect(res("tiny_kohya.safetensors")).first.id)
        assertEquals("anima", Lora.detect(res("tiny_peft.safetensors")).first.id)
    }

    @Test fun detectFindsTheOtherModelsByTheirLayers() {
        val cases = mapOf(
            "klein" to ("lora_unet_double_blocks_0_img_attn_proj" to (3072 to 3072)),
            "wan" to ("diffusion_model.blocks.3.self_attn.q" to (3072 to 3072)),
            "qwen" to ("transformer.transformer_blocks.1.attn.to_q" to (4096 to 4096)),
            "krea" to ("transformer_blocks.2.attn.to_k" to (6144 to 1536)),
            "fibo" to ("layers.5.attention.qkv" to (3584 to 10752)),
            "moss" to ("lora_unet_layers_7_proj_o" to (3072 to 3072)),
            "ideogram" to ("diffusion_model.layers.3.attention.qkv" to (4608 to 13824)),
        )
        for ((model, c) in cases) {
            val (name, io) = c
            val kohya = name.startsWith("lora_unet_")
            val f = safetensors(mapOf(
                (if (kohya) "$name.lora_down.weight" else "$name.lora_A.weight") to (listOf(2, io.first) to FloatArray(2 * io.first)),
                (if (kohya) "$name.lora_up.weight" else "$name.lora_B.weight") to (listOf(io.second, 2) to FloatArray(2 * io.second))))
            assertEquals(name, model, Lora.detect(f).first.id)
        }
    }

    @Test fun detectFindsIdeogramInBothNamings() {
        // ComfyUI / ai-toolkit names, and diffusers names (q / k / v and to_out.0 apart), and the time-step layer
        for ((name, io) in listOf("diffusion_model.layers.0.attention.o" to (4608 to 4608),
                "diffusion_model.layers.33.feed_forward.w2" to (12288 to 4608),
                "diffusion_model.layers.5.adaln_modulation" to (512 to 18432),
                "transformer.layers.2.attention.to_q" to (4608 to 4608),
                "transformer.layers.2.attention.to_out.0" to (4608 to 4608))) {
            val f = safetensors(mapOf("$name.lora_A.weight" to (listOf(2, io.first) to FloatArray(2 * io.first)),
                "$name.lora_B.weight" to (listOf(io.second, 2) to FloatArray(2 * io.second))))
            assertEquals(name, "ideogram", Lora.detect(f).first.id)
        }
    }

    @Test fun ideogramToQLandsInTheQSlot() {
        val dir = java.nio.file.Files.createTempDirectory("ideo").toFile().apply { deleteOnExit() }
        File(dir, "lora_slots.json").writeText("""{"version":2,"rank":4,"prefix":"l","lora_only":true,"pieces":
            {"b3.bin":[["layers.{i}.attention.qkv",3],["layers.{i}.attention.q",3]]}}""")
        val down = rnd(2 * 4608, 1); val up = rnd(4608 * 2, 2)
        val f = safetensors(mapOf("transformer.layers.3.attention.to_q.lora_A.weight" to (listOf(2, 4608) to down),
            "transformer.layers.3.attention.to_q.lora_B.weight" to (listOf(4608, 2) to up)))
        val (pieces, bufs) = Lora.packNpuLayout(listOf(Lora.scan(f) to 1.0), Lora.npuLayout(dir)!!, LoraModels.IDEOGRAM)
        assertEquals(listOf(3), pieces.toList())
        val a = bufs[0].asShortBuffer(); val b = bufs[1].asShortBuffer()
        // la: qkv's 4608 rows empty, then q's rows hold down^T; lb: qkv's 13824 columns empty, then q's hold up^T
        assertEquals(0, a.get(0 * 4 + 0).toInt())
        assertEquals(Lora.half(down[0]), a.get(4608 * 4 + 0))
        assertEquals(0, b.get(5).toInt())
        assertEquals(Lora.half(up[0] * 1f), b.get(13824))
    }

    @Test fun detectRefusesAnSdLora() {
        val f = safetensors(mapOf("lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight" to (listOf(2, 320) to FloatArray(640)),
            "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight" to (listOf(320, 2) to FloatArray(640))))
        try { Lora.detect(f); fail("an SD LoRA should be refused") } catch (e: IllegalArgumentException) {
            assertTrue(e.message, e.message!!.contains("doesn't match any model"))
        }
    }

    @Test fun permHeadsMatchesThePackScripts() {
        // pack scripts: engine row h*HD + j <- original row h*HD + HPERM[j], HPERM = evens then odds
        val hd = 4
        val dest = IntArray(8) { Perm.Heads.dest(it, hd) }
        // original rows 0..7 land at: head 0: 0->0, 1->2, 2->1, 3->3; head 1 the same plus 4
        assertEquals(listOf(0, 2, 1, 3, 4, 6, 5, 7), dest.toList())
        assertEquals(4, Perm.Heads.dest(1, 8))
        assertEquals(12, Perm.Heads.dest(9, 8))
    }

    @Test fun permSwiGluMatchesThePackScripts() {
        // swiglu_rows: [gate F; up F] -> [gate 8][up 8] per 16 rows
        assertEquals(0, Perm.SwiGluGate.dest(0, 0)); assertEquals(17, Perm.SwiGluGate.dest(9, 0))
        assertEquals(8, Perm.SwiGluUp.dest(0, 0)); assertEquals(25, Perm.SwiGluUp.dest(9, 0))
        assertEquals(32, Perm.SwiGluGate.span(16)); assertEquals(32, Perm.SwiGluUp.span(16))
    }

    @Test fun permQkvHeadsReordersQAndKOnly() {
        // a fused [q; k; v] of 3 x 8 rows, head dim 4: q and k per head evens then odds, v as it is
        val d = IntArray(24) { Perm.QkvHeads.dest(it, 4, 24) }
        assertEquals(listOf(0, 2, 1, 3, 4, 6, 5, 7), d.take(8))
        assertEquals(listOf(8, 10, 9, 11, 12, 14, 13, 15), d.slice(8 until 16))
        assertEquals((16 until 24).toList(), d.slice(16 until 24))
        assertEquals(24, Perm.QkvHeads.span(24))
    }

    @Test fun permSwiGluInterleavesItsTwoHalves() {
        // [gate 16; up 16] -> [gate 8][up 8] per 16 rows
        assertEquals(17, Perm.SwiGlu.dest(9, 0, 32))
        assertEquals(8, Perm.SwiGlu.dest(16, 0, 32))
        assertEquals(25, Perm.SwiGlu.dest(16 + 9, 0, 32))
        assertEquals(32, Perm.SwiGlu.span(32))
        assertEquals((0 until 32).toSet(), (0 until 32).map { Perm.SwiGlu.dest(it, 0, 32) }.toSet())
    }

    @Test fun permUpGateInterleavesItsTwoHalvesUpFirst() {
        // [up 16; gate 16] (MOSS's ffn_up_gate) -> [gate 8][up 8] per 16 rows
        assertEquals(8 + 1, Perm.UpGate.dest(1, 0, 32))
        assertEquals(16 + 8 + 1, Perm.UpGate.dest(9, 0, 32))
        assertEquals(1, Perm.UpGate.dest(16 + 1, 0, 32))
        assertEquals(17, Perm.UpGate.dest(16 + 9, 0, 32))
        assertEquals((0 until 32).toSet(), (0 until 32).map { Perm.UpGate.dest(it, 0, 32) }.toSet())
    }

    @Test fun mossMapCoversItsPackScript() {
        val m = LoraModels.MOSS
        assertEquals(setOf("b{i}.qkv", "b{i}.o", "b{i}.mlp_in", "b{i}.down"), m.layers.flatMap { l -> l.targets.map { it.table } }.toSet())
        fun t(p: String) = m.layers.first { it.path == "layers.{i}.proj.$p" }.targets.single()
        assertEquals(listOf(0, 0, 3072, 6144), listOf("qkv", "q", "k", "v").map { t(it).row })
        assertEquals(setOf(Perm.None), listOf("qkv", "q", "k", "v", "o", "ffn_down").map { t(it).perm }.toSet())
        assertEquals(Perm.UpGate, t("ffn_up_gate").perm)
    }

    /** Klein's tables per block as tools/pack_klein.py writes them (q8 only; norms and the like take no LoRA). */
    @Test fun kleinMapCoversItsPackScript() {
        val tables = LoraModels.KLEIN.layers.flatMap { l -> l.targets.map { it.table } }.toSet()
        val want = (listOf("img", "txt").flatMap { s -> listOf("_qkv", "_proj", "_mlp_in", "_mlp_out").map { "d{i}.$s$it" } } +
            listOf("qkv", "mlp_in", "out_a", "out_m").map { "s{i}.$it" }).toSet()
        assertEquals(want, tables)
        assertTrue(LoraModels.KLEIN.ready)
    }

    /** Wan's tables per block as tools/pack_wan.py writes them (q8). */
    @Test fun wanMapCoversItsPackScript() {
        val w = LoraModels.WAN
        assertEquals(setOf("b{i}.qkv", "b{i}.o", "b{i}.cq", "b{i}.ckv", "b{i}.co", "b{i}.ff1", "b{i}.ff2"),
            w.layers.flatMap { l -> l.targets.map { it.table } }.toSet())
        fun t(p: String) = w.layers.first { it.path == "blocks.{i}.$p" }.targets.single()
        assertEquals(Triple("b{i}.qkv", 0, Perm.Heads), t("self_attn.q").let { Triple(it.table, it.row, it.perm) })
        assertEquals(Triple("b{i}.qkv", 3072, Perm.Heads), t("self_attn.k").let { Triple(it.table, it.row, it.perm) })
        assertEquals(Triple("b{i}.qkv", 6144, Perm.None), t("self_attn.v").let { Triple(it.table, it.row, it.perm) })
        assertEquals("b{i}.ckv" to 3072, t("cross_attn.v").let { it.table to it.row })
    }

    /** Qwen-Image 2.1's tables per block as tools/pack_qwen.py writes them (q4 or q8). */
    @Test fun qwenMapCoversItsPackScript() {
        val q = LoraModels.QWEN
        assertEquals(setOf("b{i}.qkv", "b{i}.o", "b{i}.mlp_in", "b{i}.down"), q.layers.flatMap { l -> l.targets.map { it.table } }.toSet())
        fun t(p: String) = q.layers.first { it.path == "transformer_blocks.{i}.$p" }.targets.single()
        assertEquals(Triple("b{i}.qkv", 4096, Perm.Heads), t("attn.to_k").let { Triple(it.table, it.row, it.perm) })
        assertEquals(Triple("b{i}.qkv", 8192, Perm.None), t("attn.to_v").let { Triple(it.table, it.row, it.perm) })
        assertEquals(Perm.SwiGlu, t("img_mlp.gate_up").perm)
        // LoRAs made on the unfused layout: gate_layer is the gate, proj the up half
        assertEquals(Perm.SwiGluGate, t("img_mlp.gate_layer").perm)
        assertEquals(Perm.SwiGluUp, t("img_mlp.proj").perm)
    }

    /** Krea 2's tables per block as tools/pack_krea.py writes them (q4 / q8); ComfyUI's own names reach them too. */
    @Test fun kreaMapCoversItsPackScript() {
        val k = LoraModels.KREA
        assertEquals(setOf("b{i}.qkvg", "b{i}.wo", "b{i}.mlp_in", "b{i}.down"), k.layers.flatMap { l -> l.targets.map { it.table } }.toSet())
        fun t(p: String) = k.layers.first { it.path == "transformer_blocks.{i}.$p" }
        assertEquals(listOf(0, 6144, 7680, 9216), listOf("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_gate").map { t(it).targets.single().row })
        assertEquals(listOf(Perm.Heads, Perm.Heads, Perm.None, Perm.None), listOf("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_gate").map { t(it).targets.single().perm })
        assertEquals(Perm.SwiGluGate, t("ff.gate").targets.single().perm)
        assertEquals(Perm.SwiGluUp, t("ff.up").targets.single().perm)
        assertEquals(listOf("blocks.{i}.attn.wq"), t("attn.to_q").aliases)
        assertEquals(listOf("blocks.{i}.mlp.down"), t("ff.down").aliases)
    }

    @Test fun everyModelIsCheckedAndReady() {
        assertEquals(emptyList<String>(), LoraModels.ALL.filter { !it.ready }.map { it.id })
    }

    @Test fun fiboMapCoversItsPackScript() {
        val f = LoraModels.FIBO
        assertEquals(setOf("b{i}.qkv", "b{i}.o", "b{i}.mlp_in", "b{i}.down", "b{i}.cq", "b{i}.ckv", "b{i}.co"),
            f.layers.flatMap { l -> l.targets.map { it.table } }.toSet())
        fun t(p: String) = f.layers.first { it.path == p }.targets
        // the noise refiner runs first (b0, b1), the main layers after it (b2 ...)
        assertEquals(0, t("noise_refiner.{i}.attention.qkv").single().block)
        assertEquals(2, t("layers.{i}.attention.qkv").single().block)
        assertEquals(2, t("layers.{i}.cross_attention.to_kv").first().block)
        assertEquals(Perm.QkvHeads, t("layers.{i}.attention.qkv").single().perm)
        assertEquals(Perm.SwiGlu, t("layers.{i}.feed_forward.w13").single().perm)
        assertEquals(Perm.Heads, t("layers.{i}.cross_attention.to_q").single().perm)
        val kv = t("layers.{i}.cross_attention.to_kv")
        assertEquals(listOf(0 to Perm.Heads, 3584 to Perm.None), kv.map { it.row to it.perm })
        assertEquals(listOf(0 to 3584, 3584 to 7168), kv.map { it.srcFrom to it.srcTo })
    }

    @Test fun blockOffsetNamesTheEngineTable() {
        val m = ModelSpec("toy2", 4, listOf(LayerSpec("layers.{i}.lin", 1, 4, 4, listOf(Target("b{i}.a", 0, block = 2)))))
        val f = safetensors(mapOf("layers.0.lin.lora_A.weight" to (listOf(1, 4) to rnd(4, 1)), "layers.0.lin.lora_B.weight" to (listOf(4, 1) to rnd(4, 2))))
        val out = tmp()
        Lora.writeGpu(m, listOf(Lora.scan(f, m) to 1.0), out)
        assertEquals(listOf("b2.a"), entries(out).map { it.name })
    }

    @Test fun kleinSingleBlockLandsInItsFourTables() {
        val k = LoraModels.KLEIN
        val l1 = k.layers.first { it.path == "single_blocks.{i}.linear1" }
        assertEquals(listOf("s{i}.qkv" to 0, "s{i}.mlp_in" to 0), l1.targets.map { it.table to it.row })
        assertEquals(listOf(Perm.QkvHeads, Perm.SwiGlu), l1.targets.map { it.perm })
        assertEquals(listOf(0 to 9216, 9216 to 27648), l1.targets.map { it.srcFrom to it.srcTo })
        val l2 = k.layers.first { it.path == "single_blocks.{i}.linear2" }
        assertEquals(listOf(0 to 3072, 3072 to 12288), l2.targets.map { it.colFrom to (if (it.colTo < 0) 12288 else it.colTo) })
    }

    private val toy = ModelSpec("toy", 4, listOf(
        LayerSpec("blocks.{i}.lin", 1, 8, 4, listOf(Target("{i}.a", 0, colTo = 4), Target("{i}.b", 0, colFrom = 4))),
        LayerSpec("blocks.{i}.to_q", 1, 4, 4, listOf(Target("{i}.qkv", 0))),
        LayerSpec("blocks.{i}.to_k", 1, 4, 4, listOf(Target("{i}.qkv", 4))),
        LayerSpec("blocks.{i}.to_v", 1, 4, 4, listOf(Target("{i}.qkv", 8))),
        LayerSpec("blocks.{i}.fused", 1, 4, 12, listOf(Target("{i}.f", 0, Perm.Heads, 0, 4), Target("{i}.f", 4, Perm.Heads, 4, 8),
            Target("{i}.f", 8, Perm.None, 8, 12))),
    ))

    @Test fun chipBytesCountEachTableOnce() {
        // rank 2 on to_q and to_k: one table "0.qkv", rows 0-7 used, rank 4 padded to 16, 4 inputs
        val f = safetensors(mapOf(
            "blocks.0.to_q.lora_A.weight" to (listOf(2, 4) to rnd(8, 1)), "blocks.0.to_q.lora_B.weight" to (listOf(4, 2) to rnd(8, 2)),
            "blocks.0.to_k.lora_A.weight" to (listOf(2, 4) to rnd(8, 3)), "blocks.0.to_k.lora_B.weight" to (listOf(4, 2) to rnd(8, 4))))
        val found = Lora.scan(f, toy)
        assertEquals(2L * (8 * 16 + 16 * 4), Lora.gpuBytes(toy, listOf(found to 1.0)))
        assertEquals(0L, Lora.gpuBytes(toy, listOf(found to 0.0)))
    }

    @Test fun splitByInputAddsUp() {
        val down = rnd(2 * 8, 1); val up = rnd(4 * 2, 2)
        val f = safetensors(mapOf("blocks.0.lin.lora_A.weight" to (listOf(2, 8) to down), "blocks.0.lin.lora_B.weight" to (listOf(4, 2) to up)))
        val out = tmp()
        Lora.writeGpu(toy, listOf(Lora.scan(f, toy) to 1.0), out)
        val e = entries(out)
        assertEquals(listOf("0.a", "0.b"), e.map { it.name })
        assertEquals(listOf(4, 4), e.map { it.k })
        val x = rnd(8, 3)
        for (o in 0 until 4) {
            val want = (0 until 2).sumOf { j -> up[o * 2 + j].toDouble() * (0 until 8).sumOf { c -> down[j * 8 + c].toDouble() * x[c] } }
            val got = e.sumOf { en -> val c0 = if (en.name == "0.a") 0 else 4
                (0 until 2).sumOf { j -> en.up[o * 2 + j].toDouble() * (0 until 4).sumOf { c -> en.down[j * 4 + c].toDouble() * x[c0 + c] } } }
            assertEquals(want, got, 1e-5)
        }
    }

    @Test fun fusedRowsGetTheirOwnRange() {
        val t = HashMap<String, Pair<List<Int>, FloatArray>>()
        for ((n, s) in listOf("to_q" to 1, "to_k" to 2, "to_v" to 3)) {
            t["transformer.blocks.0.$n.lora_down.weight"] = listOf(2, 4) to rnd(8, s)
            t["transformer.blocks.0.$n.lora_up.weight"] = listOf(4, 2) to rnd(8, s + 10)
        }
        val out = tmp()
        Lora.writeGpu(toy, listOf(Lora.scan(safetensors(t), toy) to 1.0), out)
        assertEquals(listOf("0.qkv" to 0, "0.qkv" to 4, "0.qkv" to 8), entries(out).map { it.name to it.row })
    }

    @Test fun reorderedRowsFollowTheEngine() {
        val up = rnd(12 * 2, 5)
        val f = safetensors(mapOf("lora_unet_blocks_0_fused.lora_down.weight" to (listOf(2, 4) to rnd(8, 4)),
            "lora_unet_blocks_0_fused.lora_up.weight" to (listOf(12, 2) to up)))
        val out = tmp()
        Lora.writeGpu(toy, listOf(Lora.scan(f, toy) to 1.0), out)
        val e = entries(out)
        assertEquals(listOf(0, 4, 8), e.map { it.row })
        // head dim 4 here (the toy's): original row 1 of the q part lands on engine row 2
        assertEquals(up[1 * 2], e[0].up[2 * 2], 0f)
        assertEquals(up[(4 + 2) * 2 + 1], e[1].up[1 * 2 + 1], 0f)   // k part: original row 2 -> engine row 1
        assertEquals(up[(8 + 3) * 2], e[2].up[3 * 2], 0f)           // v part: not reordered
    }
}
