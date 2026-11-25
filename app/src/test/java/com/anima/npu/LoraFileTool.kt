package com.anima.npu

import org.junit.Test
import java.io.File

/**
 * Not a check: turns a LoRA file into the graphics engines' file with the app's own code, for the desktop engine
 * checks. Does nothing unless LORA_IN is set:
 *   LORA_IN=<lora.safetensors> LORA_OUT=<file.ulora> [LORA_STRENGTH=1] ./gradlew testDebugUnitTest --tests '*LoraFileTool*' --rerun
 */
class LoraFileTool {
    @Test fun write() {
        val inp = System.getenv("LORA_IN") ?: return
        val out = File(System.getenv("LORA_OUT") ?: error("LORA_OUT not set"))
        val (m, found) = Lora.detect(File(inp))
        Lora.writeGpu(m, listOf(found to (System.getenv("LORA_STRENGTH") ?: "1").toDouble()), out)
        println("LoraFileTool: ${m.title}, ${found.layers.size} layers (${found.skipped} left out) -> $out")
    }
}
