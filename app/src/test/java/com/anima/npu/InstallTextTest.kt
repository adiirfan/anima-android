package com.anima.npu

import org.junit.Assert.assertEquals
import org.junit.Test

class InstallTextTest {
    @Test fun oneModelShowsItsNameAndStatus() {
        assertEquals("Downloading MOSS Base" to "Downloading… 1.2 GB of 4.3 GB",
            installText(listOf("MOSS Base" to "Downloading… 1.2 GB of 4.3 GB")))
    }

    @Test fun severalModelsAreCountedAndListed() {
        assertEquals("Downloading 2 models" to "MOSS Base: Checking 3 of 49… · Krea 2: Starting…",
            installText(listOf("MOSS Base" to "Checking 3 of 49…", "Krea 2" to "Starting…")))
    }

    @Test fun nothingRunningGivesAQuietLine() {
        assertEquals("Finishing downloads" to "", installText(emptyList()))
    }
}
