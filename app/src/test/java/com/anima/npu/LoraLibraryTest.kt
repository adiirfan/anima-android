package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.file.Files

/** The LoRA library folder, its index, and the file the graphics engines read. */
class LoraLibraryTest {
    private fun dir() = Files.createTempDirectory("loras").toFile().apply { deleteOnExit() }
    private fun res(name: String) = File(javaClass.classLoader!!.getResource("lora/$name")!!.toURI())
    private fun put(d: File, fixture: String, name: String = fixture) = res(fixture).copyTo(File(d, name))

    @Test fun oldFilesAreFiledOnFirstLook() {
        val d = dir()
        put(d, "tiny_kohya.safetensors")
        assertFalse(File(d, "index.json").exists())
        val all = Loras.infos(d)
        assertEquals(1, all.size)
        val i = all[0]
        assertEquals("tiny_kohya.safetensors", i.file)
        assertEquals("anima", i.model)
        assertEquals("tiny_kohya", i.title)
        assertEquals(2, i.rank)
        assertEquals(File(d, i.file).length(), i.bytes)
        assertTrue(i.used > 0)
        assertTrue(File(d, "index.json").isFile)
    }

    @Test fun renameKeepsTheFileName() {
        val d = dir()
        put(d, "tiny_kohya.safetensors")
        Loras.infos(d)
        Loras.rename(d, "tiny_kohya.safetensors", "  My look  ")
        val i = Loras.infos(d).single()
        assertEquals("tiny_kohya.safetensors", i.file)
        assertEquals("My look", i.title)
        assertEquals("My look", Loras.title(d, "tiny_kohya.safetensors"))
        assertTrue(File(d, "tiny_kohya.safetensors").isFile)
        // an empty name puts back the file's own
        Loras.rename(d, "tiny_kohya.safetensors", " ")
        assertEquals("tiny_kohya", Loras.infos(d).single().title)
    }

    @Test fun aChangedFileIsScannedAgain() {
        val d = dir()
        val f = put(d, "tiny_kohya.safetensors", "x.safetensors")
        val before = Loras.infos(d).single()
        Loras.rename(d, "x.safetensors", "Kept name")
        res("tiny_kohya_b.safetensors").copyTo(f, overwrite = true)
        f.setLastModified(f.lastModified() + 5000)
        val after = Loras.infos(d).single()
        assertEquals(3, after.rank)
        assertNotEquals(before.rank, after.rank)
        assertEquals("Kept name", after.title)
    }

    @Test fun aBrokenFileInTheFolderIsLeftOutNotFatal() {
        val d = dir()
        put(d, "tiny_kohya.safetensors")
        File(d, "junk.safetensors").writeText("not a lora")
        assertEquals(listOf("tiny_kohya.safetensors"), Loras.infos(d).map { it.file })
    }

    @Test fun forModelFilters() {
        val d = dir()
        put(d, "tiny_kohya.safetensors")
        put(d, "tiny_peft.safetensors")
        assertEquals(listOf("tiny_kohya.safetensors", "tiny_peft.safetensors"), Loras.forModel(d, "anima").map { it.file })
        assertTrue(Loras.forModel(d, "klein").isEmpty())
    }

    /** A tiny made-up LoRA for [spec]: its first two layers, rank 2, kohya names. */
    private fun tiny(f: File, spec: ModelSpec) {
        val head = org.json.JSONObject(); val data = java.io.ByteArrayOutputStream(); var off = 0L
        fun put(name: String, rows: Int, cols: Int) {
            data.write(ByteArray(rows * cols * 4))
            head.put(name, org.json.JSONObject().put("dtype", "F32").put("shape", org.json.JSONArray(listOf(rows, cols)))
                .put("data_offsets", org.json.JSONArray(listOf(off, off + rows * cols * 4L))))
            off += rows * cols * 4L
        }
        for (l in spec.layers.take(2)) {
            val p = "lora_unet_" + l.path.replace("{i}", "0").replace('.', '_')
            put("$p.lora_down.weight", 2, l.inputs); put("$p.lora_up.weight", l.outputs, 2)
        }
        val hb = head.toString().toByteArray()
        f.outputStream().use { o ->
            o.write(java.nio.ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN).putLong(hb.size.toLong()).array())
            o.write(hb); data.writeTo(o)
        }
    }

    @Test fun mossBaseListsTheLorasMadeForMoss() {
        // MOSS Base has MOSS-Image's layers, so its LoRAs are filed under MOSS; its menu must still offer them
        val d = dir()
        tiny(File(d, "moss_look.safetensors"), LoraModels.MOSS)
        assertEquals(listOf("moss_look.safetensors"), Loras.forModel(d, "moss").map { it.file })
        assertEquals(listOf("moss_look.safetensors"), Loras.forModel(d, "moss-base").map { it.file })
    }

    @Test fun removeDropsTheIndexEntry() {
        val d = dir()
        put(d, "tiny_kohya.safetensors")
        Loras.infos(d)
        Loras.remove(d, "tiny_kohya.safetensors")
        assertTrue(Loras.infos(d).isEmpty())
        assertFalse(File(d, "index.json").readText().contains("tiny_kohya"))
    }

    @Test fun namesAreCleanedAndNeverOverwrite() {
        val d = dir()
        assertEquals("My_Style_v2.safetensors", Loras.freeName(d, "My Style v2.safetensors"))
        assertEquals("look.safetensors", Loras.freeName(d, "look"))
        File(d, "look.safetensors").writeText("x")
        assertEquals("look-2.safetensors", Loras.freeName(d, "look.safetensors"))
        assertEquals("a_b.safetensors", Loras.freeName(d, "a/b.safetensors"))
    }

    @Test fun resolveNamesAMissingLora() {
        val d = dir()
        File(d, "here.safetensors").writeText("x")
        assertEquals(listOf(File(d, "here.safetensors") to 0.8f), Loras.resolve(d, listOf(LoraUse("here.safetensors", 0.8f))))
        try {
            Loras.resolve(d, listOf(LoraUse("here.safetensors", 0.8f), LoraUse("gone.safetensors", 1f)))
            fail("a missing LoRA should stop the drawing")
        } catch (e: IllegalStateException) { assertTrue(e.message, e.message!!.contains("\"gone\"")) }
    }

    @Test fun noLoraMeansNoEngineSetting() {
        val work = dir()
        assertTrue(Loras.engineEnv("anima", emptyList(), work).isEmpty())
        assertTrue(Loras.engineEnv("anima", listOf(res("tiny_kohya.safetensors") to 0f), work).isEmpty())
        assertFalse(File(work, "lora.ulora").exists())
    }

    @Test fun aLoraSetBecomesTheEngineFile() {
        val work = dir()
        val env = Loras.engineEnv("anima", listOf(res("tiny_kohya.safetensors") to 0.8f, res("tiny_kohya_b.safetensors") to 0f), work)
        val f = File(work, "lora.ulora")
        assertEquals(mapOf("LORA" to f.absolutePath), env)
        assertEquals("ULORA01\n", String(f.readBytes().copyOf(8)))
        // the same as writing the one LoRA that has a strength
        val want = File(dir(), "want.ulora")
        Lora.writeGpu(LoraModels.ANIMA, listOf(Lora.scan(res("tiny_kohya.safetensors"), LoraModels.ANIMA) to 0.8), want)
        assertTrue(want.readBytes().contentEquals(f.readBytes()))
    }

    @Test fun aSetTooBigForTheChipIsRefusedPlainly() {
        val work = dir()
        try { Loras.engineEnv("anima", listOf(res("tiny_kohya.safetensors") to 1f), work, limit = 1000L); fail("over the limit") }
        catch (e: IllegalStateException) { assertTrue(e.message, e.message!!.contains("fewer LoRAs")) }
        assertFalse(File(work, "lora.ulora").exists())
    }

    @Test fun aLoraForAnotherModelIsRefused() {
        try { Loras.engineEnv("klein", listOf(res("tiny_kohya.safetensors") to 1f), dir()); fail("an Anima LoRA on Klein") }
        catch (e: IllegalStateException) { assertTrue(e.message, e.message!!.contains("tiny_kohya")) }
    }
}

/** The row text on the LoRAs page. */
class LoraRowTextTest {
    @Test fun sizesReadPlainly() {
        assertEquals("92 MB", loraSize(92_300_000L))
        assertEquals("1.4 GB", loraSize(1_400_000_000L))
        assertEquals("640 KB", loraSize(640_000L))
        assertEquals("1 KB", loraSize(10L))
    }

    @Test fun theDetailLineSaysWhatIsLeftOutAndWhatIsNotReady() {
        assertEquals("rank 16 · 92 MB", loraDetail(Loras.LoraInfo("a", "anima", "a", 16, 92_000_000L, 280, 0)))
        assertEquals("rank 16 · 92 MB · 1 layer left out", loraDetail(Loras.LoraInfo("a", "anima", "a", 16, 92_000_000L, 280, 1)))
        assertEquals("rank 8 · 40 MB · 12 layers left out · Not usable yet",
            loraDetail(Loras.LoraInfo("a", "toy", "a", 8, 40_000_000L, 100, 12)))
    }
}
