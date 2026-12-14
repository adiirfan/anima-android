package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

/** MOSS Base uses MOSS-Image's 4.8 GB prompt reader instead of downloading a second copy (SharedFiles). */
class SharedFilesTest {
    @get:Rule val tmp = TemporaryFolder()

    private fun dir(name: String) = tmp.newFolder(name)
    private fun File.with(name: String, text: String = "reader") = apply { File(this, name).writeText(text) }

    @Test fun borrowsIdenticalFile() {
        val moss = dir("moss").with("reader")
        val others = mapOf("moss" to (moss to mapOf("reader" to "abc")))
        assertEquals("moss", SharedFiles.lender("reader", "abc", others))
        assertNull("another checksum is another file", SharedFiles.lender("reader", "def", others))
        File(moss, "reader").delete()
        assertNull("a file on record but gone cannot be lent", SharedFiles.lender("reader", "abc", others))
    }

    @Test fun onlyTheReaderIsBorrowedAtDownload() {
        // fdec.bin (Fibo's decoder too) and lora_slots.json match byte for byte, but the engines read them from the
        // model's own folder: borrowing them left MOSS-Image unable to draw ("MOSS file missing: fdec.bin")
        val fibo = dir("fibo").with("fdec.bin")
        val moss = dir("moss").with(MossReader.FILE).with("lora_slots.json")
        val others = mapOf("fibo" to (fibo to mapOf("fdec.bin" to "d")),
            "moss" to (moss to mapOf(MossReader.FILE to "r", "lora_slots.json" to "s")))
        assertNull(SharedFiles.borrowable("fdec.bin", "d", others))
        assertNull(SharedFiles.borrowable("lora_slots.json", "s", others))
        assertEquals("moss", SharedFiles.borrowable(MossReader.FILE, "r", others))
    }

    // Ideogram's two downloads (AI chip, graphics chip) list the same 4.5 GB reader; it is always found through
    // ModelStore.file (IdeogramReader.read), so the second download borrows it
    @Test fun ideogramsReaderIsBorrowedToo() {
        val ideo = dir("ideogram").with(IdeogramReader.FILE).with("latent.f32")
        val others = mapOf("ideogram" to (ideo to mapOf(IdeogramReader.FILE to "r", "latent.f32" to "l")))
        assertEquals("ideogram", SharedFiles.borrowable(IdeogramReader.FILE, "r", others))
        // the AI-chip engine reads latent.f32 from its own folder: never borrowed
        assertNull(SharedFiles.borrowable("latent.f32", "l", others))
    }

    @Test fun borrowedRecordsAreNotLentOnward() {
        // a model that itself borrows the reader does not hold it: only the real holder lends
        val base = dir("base")
        assertNull(SharedFiles.lender("reader", "abc", mapOf("moss-base" to (base to mapOf("reader" to "borrow:moss")))))
    }

    @Test fun resolvesBorrowedToLender() {
        val moss = dir("moss").with("reader")
        val base = dir("base").with("mtxt.bin", "x")
        val others = mapOf("moss" to (moss to mapOf("reader" to "abc")))
        val own = mapOf("reader" to "borrow:moss", "mtxt.bin" to "111")
        assertEquals(File(moss, "reader"), SharedFiles.resolve("reader", base, own, others))
        assertEquals(File(base, "mtxt.bin"), SharedFiles.resolve("mtxt.bin", base, own, others))
        assertNull(SharedFiles.resolve("reader", base, own, emptyMap()))
    }

    @Test fun handOverMovesFileToBorrower() {
        val moss = dir("moss").with("reader", "the reader")
        val base = dir("base")
        val holder = mapOf("reader" to "abc", "md0.bin" to "222")
        val others = mapOf("moss-base" to (base to mapOf("reader" to "borrow:moss", "md0.bin" to "333")))
        val updated = SharedFiles.handOver("moss", moss, holder, others)
        assertEquals("the reader", File(base, "reader").readText())
        assertFalse(File(moss, "reader").exists())
        assertEquals(mapOf("reader" to "abc", "md0.bin" to "333"), updated["moss-base"])
    }

    @Test fun handOverWithNoBorrowerMovesNothing() {
        val moss = dir("moss").with("reader")
        val base = dir("base")
        val others = mapOf("moss-base" to (base to mapOf("md0.bin" to "333")))
        assertEquals(emptyMap<String, Map<String, String>>(), SharedFiles.handOver("moss", moss, mapOf("reader" to "abc"), others))
        assertTrue(File(moss, "reader").exists())
    }

    @Test fun borrowedShaChangedIsAnUpdate() {
        // MOSS-Image got a new reader on Hugging Face; MOSS Base's list still names the old one
        val moss = dir("moss").with("reader")
        val others = mapOf("moss" to (moss to mapOf("reader" to "def")))
        // ModelStore.outdated compares the borrowed entry's effective checksum with the list's
        assertTrue(SharedFiles.effectiveSha("borrow:moss", "reader", others) != "abc")
        assertEquals("def", SharedFiles.effectiveSha("borrow:moss", "reader", others))
    }

    @Test fun effectiveShaOfBorrowedIsTheLenders() {
        val moss = dir("moss").with("reader")
        val others = mapOf("moss" to (moss to mapOf("reader" to "abc")))
        assertEquals("abc", SharedFiles.effectiveSha("borrow:moss", "reader", others))
        assertEquals("111", SharedFiles.effectiveSha("111", "md0.bin", others))
        assertNull(SharedFiles.effectiveSha("borrow:gone", "reader", others))
    }
}
