package com.anima.npu

/**
 * How a LoRA layer's output rows land in the engine's table: in order (None), each head's channels as evens then
 * odds (Heads: the pack scripts' HPERM for q and k, which the engines' rotary maths needs), the gate / up half of
 * a SwiGLU layer, which the engines keep as 8 gate rows then 8 up rows (the pack scripts' swiglu_rows), or a fused
 * layer's own rows: [q; k; v] with q and k per head (QkvHeads: qk_perm), [gate; up] interleaved (SwiGlu), or the
 * same with the up half first (UpGate: MOSS's ffn_up_gate).
 */
enum class Perm {
    None, Heads, SwiGluGate, SwiGluUp, QkvHeads, SwiGlu, UpGate;

    /**
     * The engine row (from the target's first row) of the layer's row [k] (from the target's first source row); [n]:
     * how many source rows the target takes (QkvHeads and SwiGlu split them in thirds / halves).
     */
    fun dest(k: Int, headDim: Int, n: Int = 0): Int = when (this) {
        None -> k
        Heads -> heads(k, headDim)
        SwiGluGate -> 16 * (k / 8) + k % 8
        SwiGluUp -> 16 * (k / 8) + 8 + k % 8
        QkvHeads -> if (k < 2 * (n / 3)) heads(k, headDim) else k
        SwiGlu -> if (k < n / 2) 16 * (k / 8) + k % 8 else (k - n / 2).let { 16 * (it / 8) + 8 + it % 8 }
        UpGate -> if (k < n / 2) 16 * (k / 8) + 8 + k % 8 else (k - n / 2).let { 16 * (it / 8) + it % 8 }
    }

    private fun heads(k: Int, headDim: Int): Int { val j = k % headDim; return k - j + if (j % 2 == 0) j / 2 else headDim / 2 + j / 2 }

    /** How many engine rows [n] source rows spread over. */
    fun span(n: Int): Int = if (this == SwiGluGate || this == SwiGluUp) 2 * n else n
}

/**
 * Where (part of) a LoRA layer goes: the engine [table] ("{i}" = the block), its first [row] there, how the rows are
 * ordered, which of the layer's output rows [srcFrom, srcTo) and input columns [colFrom, colTo) (-1 = to the end).
 * [block]: added to the block number in the table name (when the engine numbers blocks across two of the model's lists).
 */
class Target(val table: String, val row: Int, val perm: Perm = Perm.None, val srcFrom: Int = 0, val srcTo: Int = -1,
             val colFrom: Int = 0, val colTo: Int = -1, val block: Int = 0)

/**
 * A layer a LoRA can change: its module [path] in the original model ("{i}" = the block, from 0 to [count] - 1),
 * inputs, outputs, and where it goes in the graphics engines' tables (empty: the engines cannot take it yet).
 * [aliases]: other module paths LoRA files use for the same layer (diffusers names).
 */
class LayerSpec(val path: String, val count: Int, val inputs: Int, val outputs: Int, val targets: List<Target>,
                val aliases: List<String> = emptyList())

/**
 * One drawing model's LoRA layers. [id]: the app's model id; [headDim]: for Perm.Heads; [title]: as the app names it;
 * [checked]: its engines' LoRA results were checked against the reference (the desktop check of the plan).
 * [gpuBuild]: the model has a graphics-chip build to switch to (every model in the app has one now).
 */
class ModelSpec(val id: String, val headDim: Int, val layers: List<LayerSpec>, val title: String = id, val checked: Boolean = false,
                val gpuBuild: Boolean = true) {
    /** LoRAs can be drawn with: checked, and on a model with a graphics-chip build every layer has its place in the
     *  graphics engines (an AI-chip-only model maps its layers in its download's lora_slots.json instead). */
    val ready get() = checked && layers.isNotEmpty() && (!gpuBuild || layers.all { it.targets.isNotEmpty() })
}

/**
 * The models' LoRA layers: the linear layers of their transformer blocks, read from the original weights and the
 * engine pack scripts (~/ugpu/tools/pack_*.py). A model whose layers have no targets yet is recognised (its LoRAs
 * are filed under it) but not drawn with.
 */
object LoraModels {
    private fun l(path: String, count: Int, inputs: Int, outputs: Int, vararg t: Target) = LayerSpec(path, count, inputs, outputs, t.toList())

    val ANIMA = ModelSpec("anima", 128, listOf(
        l("blocks.{i}.self_attn.q_proj", 28, 2048, 2048, Target("{i}.sa_qkv", 0)),
        l("blocks.{i}.self_attn.k_proj", 28, 2048, 2048, Target("{i}.sa_qkv", 2048)),
        l("blocks.{i}.self_attn.v_proj", 28, 2048, 2048, Target("{i}.sa_qkv", 4096)),
        l("blocks.{i}.self_attn.output_proj", 28, 2048, 2048, Target("{i}.sa_o", 0)),
        l("blocks.{i}.cross_attn.q_proj", 28, 2048, 2048, Target("{i}.ca_q", 0)),
        l("blocks.{i}.cross_attn.k_proj", 28, 1024, 2048, Target("{i}.ca_kv", 0)),
        l("blocks.{i}.cross_attn.v_proj", 28, 1024, 2048, Target("{i}.ca_kv", 2048)),
        l("blocks.{i}.cross_attn.output_proj", 28, 2048, 2048, Target("{i}.ca_o", 0)),
        l("blocks.{i}.mlp.layer1", 28, 2048, 8192, Target("{i}.l1", 0)),
        l("blocks.{i}.mlp.layer2", 28, 8192, 2048, Target("{i}.l2", 0)),
    ), "Anima", checked = true)

    // Klein (tools/pack_klein.py): BFL names; double blocks d<i>, single blocks s<j> (linear1 -> qkv + mlp_in,
    // linear2 split by input into out_a and out_m)
    val KLEIN = ModelSpec("klein", 128, listOf("img", "txt").flatMap { s ->
        listOf(
            l("double_blocks.{i}.${s}_attn.qkv", 5, 3072, 9216, Target("d{i}.${s}_qkv", 0, Perm.QkvHeads)),
            l("double_blocks.{i}.${s}_attn.proj", 5, 3072, 3072, Target("d{i}.${s}_proj", 0)),
            l("double_blocks.{i}.${s}_mlp.0", 5, 3072, 18432, Target("d{i}.${s}_mlp_in", 0, Perm.SwiGlu)),
            l("double_blocks.{i}.${s}_mlp.2", 5, 9216, 3072, Target("d{i}.${s}_mlp_out", 0)),
        )
    } + listOf(
        l("single_blocks.{i}.linear1", 20, 3072, 27648,
            Target("s{i}.qkv", 0, Perm.QkvHeads, 0, 9216), Target("s{i}.mlp_in", 0, Perm.SwiGlu, 9216, 27648)),
        l("single_blocks.{i}.linear2", 20, 12288, 3072, Target("s{i}.out_a", 0, colTo = 3072), Target("s{i}.out_m", 0, colFrom = 3072)),
    ), "FLUX.2 klein 4B", checked = true)

    // the rest: recognised by their layers; their places in the engines come with each model's LoRA support
    // Wan 2.2 TI2V 5B (tools/pack_wan.py): blocks b<i>, self-attention q / k / v fused into qkv (q and k per head),
    // cross-attention k / v into ckv
    val WAN = ModelSpec("wan", 128, listOf(
        l("blocks.{i}.self_attn.q", 30, 3072, 3072, Target("b{i}.qkv", 0, Perm.Heads)),
        l("blocks.{i}.self_attn.k", 30, 3072, 3072, Target("b{i}.qkv", 3072, Perm.Heads)),
        l("blocks.{i}.self_attn.v", 30, 3072, 3072, Target("b{i}.qkv", 6144)),
        l("blocks.{i}.self_attn.o", 30, 3072, 3072, Target("b{i}.o", 0)),
        l("blocks.{i}.cross_attn.q", 30, 3072, 3072, Target("b{i}.cq", 0)),
        l("blocks.{i}.cross_attn.k", 30, 3072, 3072, Target("b{i}.ckv", 0)),
        l("blocks.{i}.cross_attn.v", 30, 3072, 3072, Target("b{i}.ckv", 3072)),
        l("blocks.{i}.cross_attn.o", 30, 3072, 3072, Target("b{i}.co", 0)),
        l("blocks.{i}.ffn.0", 30, 3072, 14336, Target("b{i}.ff1", 0)),
        l("blocks.{i}.ffn.2", 30, 14336, 3072, Target("b{i}.ff2", 0)),
    ), "Wan 2.2", checked = true)
    // Qwen-Image 2.1 (tools/pack_qwen.py): blocks b<i>, to_q / to_k / to_v fused into qkv (q and k per head), the
    // MLP's [gate; up] as mlp_in; also the unfused MLP's gate_layer / proj (gate / up) for LoRAs made on that layout
    val QWEN = ModelSpec("qwen", 128, listOf(
        l("transformer_blocks.{i}.attn.to_q", 32, 4096, 4096, Target("b{i}.qkv", 0, Perm.Heads)),
        l("transformer_blocks.{i}.attn.to_k", 32, 4096, 4096, Target("b{i}.qkv", 4096, Perm.Heads)),
        l("transformer_blocks.{i}.attn.to_v", 32, 4096, 4096, Target("b{i}.qkv", 8192)),
        l("transformer_blocks.{i}.attn.to_out.0", 32, 4096, 4096, Target("b{i}.o", 0)),
        l("transformer_blocks.{i}.img_mlp.gate_up", 32, 4096, 24576, Target("b{i}.mlp_in", 0, Perm.SwiGlu)),
        l("transformer_blocks.{i}.img_mlp.gate_layer", 32, 4096, 12288, Target("b{i}.mlp_in", 0, Perm.SwiGluGate)),
        l("transformer_blocks.{i}.img_mlp.proj", 32, 4096, 12288, Target("b{i}.mlp_in", 0, Perm.SwiGluUp)),
        l("transformer_blocks.{i}.img_mlp.out", 32, 12288, 4096, Target("b{i}.down", 0)),
    ), "Qwen-Image 2.1", checked = true)
    // Krea 2 Turbo (tools/pack_krea.py): blocks b<i>, [q; k; v; gate] as qkvg (q and k per head), ff.gate / ff.up
    // interleaved as mlp_in. Diffusers names, and ComfyUI's own (blocks.N.attn.wq ...) as aliases.
    private fun kr(path: String, comfy: String, inputs: Int, outputs: Int, t: Target) =
        LayerSpec("transformer_blocks.{i}.$path", 28, inputs, outputs, listOf(t), listOf("blocks.{i}.$comfy"))
    val KREA = ModelSpec("krea", 128, listOf(
        kr("attn.to_q", "attn.wq", 6144, 6144, Target("b{i}.qkvg", 0, Perm.Heads)),
        kr("attn.to_k", "attn.wk", 6144, 1536, Target("b{i}.qkvg", 6144, Perm.Heads)),
        kr("attn.to_v", "attn.wv", 6144, 1536, Target("b{i}.qkvg", 7680)),
        kr("attn.to_gate", "attn.gate", 6144, 6144, Target("b{i}.qkvg", 9216)),
        kr("attn.to_out.0", "attn.wo", 6144, 6144, Target("b{i}.wo", 0)),
        kr("ff.gate", "mlp.gate", 6144, 16384, Target("b{i}.mlp_in", 0, Perm.SwiGluGate)),
        kr("ff.up", "mlp.up", 6144, 16384, Target("b{i}.mlp_in", 0, Perm.SwiGluUp)),
        kr("ff.down", "mlp.down", 16384, 6144, Target("b{i}.down", 0)),
    ), "Krea 2 Turbo", checked = true)
    // Fibo 2.0 (tools/pack_fibo.py): blocks b<k> in running order, the noise refiner's two first (b0, b1), then the
    // 44 main layers (b2 ...); qkv with q and k per head, w13 = [gate; up] interleaved; the injection layers' cross
    // attention as cq (per head), ckv (k per head, then v) and co. The perceiver takes no LoRA.
    val FIBO = ModelSpec("fibo", 128, listOf(Triple("layers", 44, 2), Triple("noise_refiner", 2, 0)).flatMap { (b, n, o) ->
        listOf(l("$b.{i}.attention.qkv", n, 3584, 10752, Target("b{i}.qkv", 0, Perm.QkvHeads, block = o)),
            l("$b.{i}.attention.out", n, 3584, 3584, Target("b{i}.o", 0, block = o)),
            l("$b.{i}.feed_forward.w13", n, 3584, 19456, Target("b{i}.mlp_in", 0, Perm.SwiGlu, block = o)),
            l("$b.{i}.feed_forward.w2", n, 9728, 3584, Target("b{i}.down", 0, block = o)))
    } + listOf(l("layers.{i}.cross_attention.to_q", 44, 3584, 3584, Target("b{i}.cq", 0, Perm.Heads, block = 2)),
        l("layers.{i}.cross_attention.to_kv", 44, 7680, 7168, Target("b{i}.ckv", 0, Perm.Heads, 0, 3584, block = 2),
            Target("b{i}.ckv", 3584, Perm.None, 3584, 7168, block = 2)),
        l("layers.{i}.cross_attention.to_out", 44, 3584, 3584, Target("b{i}.co", 0, block = 2))), "Fibo 2.0", checked = true)
    // MOSS-Image (tools/pack_moss.py): blocks b<i>, qkv as is (heads already in the engine's order), ffn_up_gate
    // = [up; gate] interleaved as mlp_in. Its own LoRAs (the 8-step add-on, already in the engine file) name q / k / v
    // apart. The two prompt blocks take no LoRA.
    val MOSS = ModelSpec("moss", 128, listOf(
        l("layers.{i}.proj.qkv", 42, 3072, 9216, Target("b{i}.qkv", 0)),
        l("layers.{i}.proj.q", 42, 3072, 3072, Target("b{i}.qkv", 0)),
        l("layers.{i}.proj.k", 42, 3072, 3072, Target("b{i}.qkv", 3072)),
        l("layers.{i}.proj.v", 42, 3072, 3072, Target("b{i}.qkv", 6144)),
        l("layers.{i}.proj.o", 42, 3072, 3072, Target("b{i}.o", 0)),
        l("layers.{i}.proj.ffn_up_gate", 42, 3072, 16384, Target("b{i}.mlp_in", 0, Perm.UpGate)),
        l("layers.{i}.proj.ffn_down", 42, 8192, 3072, Target("b{i}.down", 0)),
    ), "MOSS-Image", checked = true)
    // MOSS Base: the same model shape as MOSS-Image (its LoRAs fit both)
    val MOSS_BASE = ModelSpec("moss-base", MOSS.headDim, MOSS.layers, "MOSS Base", checked = true)

    // Ideogram 4.6 dev (tools/pack_ideogram.py): blocks b<i>, qkv as stored (its rotation already works on halves),
    // mlp_in = [w1 8][w3 8] per 16 rows, the time-step layer as b<i>.mod (the engines apply that one on the processor).
    // On the AI chip the download's lora_slots.json maps these paths onto its blocks (ideogram_slots.py). ComfyUI /
    // ai-toolkit LoRAs name the fused qkv and o; diffusers LoRAs name q / k / v and to_out (.0) apart.
    val IDEOGRAM = ModelSpec("ideogram", 256, listOf(
        l("layers.{i}.attention.qkv", 34, 4608, 13824, Target("b{i}.qkv", 0)),
        LayerSpec("layers.{i}.attention.q", 34, 4608, 4608, listOf(Target("b{i}.qkv", 0)), listOf("layers.{i}.attention.to_q")),
        LayerSpec("layers.{i}.attention.k", 34, 4608, 4608, listOf(Target("b{i}.qkv", 4608)), listOf("layers.{i}.attention.to_k")),
        LayerSpec("layers.{i}.attention.v", 34, 4608, 4608, listOf(Target("b{i}.qkv", 9216)), listOf("layers.{i}.attention.to_v")),
        LayerSpec("layers.{i}.attention.o", 34, 4608, 4608, listOf(Target("b{i}.o", 0)),
            listOf("layers.{i}.attention.to_out.0", "layers.{i}.attention.to_out")),
        l("layers.{i}.feed_forward.w1", 34, 4608, 12288, Target("b{i}.mlp_in", 0, Perm.SwiGluGate)),
        l("layers.{i}.feed_forward.w3", 34, 4608, 12288, Target("b{i}.mlp_in", 0, Perm.SwiGluUp)),
        l("layers.{i}.feed_forward.w2", 34, 12288, 4608, Target("b{i}.down", 0)),
        l("layers.{i}.adaln_modulation", 34, 512, 18432, Target("b{i}.mod", 0)),
    ), "Ideogram 4.6", checked = true)

    /** In the app's model order (createChoices). Noct Q is Qwen with other drawing files: it shares Qwen's LoRAs. */
    val ALL = listOf(ANIMA, KLEIN, KREA, QWEN, FIBO, MOSS, MOSS_BASE, WAN, IDEOGRAM)

    /** The model a LoRA for [id] is filed under: MOSS Base's LoRAs are MOSS-Image's (same layers, found as MOSS). */
    fun filedUnder(id: String) = if (id == MOSS_BASE.id) MOSS.id else id

    fun byId(id: String): ModelSpec? = ALL.firstOrNull { it.id == id }
}
