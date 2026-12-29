import Foundation
import AnimaMetalC
import AnimaReadersC

public struct AnimaMetalDeviceInfo: Sendable {
    public let name: String
    public let recommendedWorkingSetBytes: UInt64
    public let supportsNeuralAccelerators: Bool

    public init(name: String, recommendedWorkingSetBytes: UInt64, supportsNeuralAccelerators: Bool = false) {
        self.name = name
        self.recommendedWorkingSetBytes = recommendedWorkingSetBytes
        self.supportsNeuralAccelerators = supportsNeuralAccelerators
    }
}

public struct AnimaMetalQuickBench: Sendable {
    public let q8Tflops: Double
    public let q4Tflops: Double
    public let hcTflops: Double
    public let usedMetal4: Bool
}

public struct AnimaMetalError: Error, LocalizedError, CustomStringConvertible, Sendable {
    public let status: Int32
    public let message: String
    public var description: String { "AnimaMetalError(\(status)): \(message)" }
    public var errorDescription: String? { description }

    public init(status: Int32, message: String) {
        self.status = status
        self.message = message
    }

    public var isCancelled: Bool { status == Int32(ANIMA_MTL_ERR_CANCELLED.rawValue) }
    public var isBackgroundDenied: Bool { status == Int32(ANIMA_MTL_ERR_BG_DENIED.rawValue) }
}

public struct AnimaLoraInfo: Sendable {
    public let model: String
    public let rank: Int
    public let usedLayers: Int
    public let skippedLayers: Int
    public let gpuBytes: UInt64
}

public struct AnimaRunConfig: Sendable {
    public var loops: Int32 = 0
    public var width: Int32 = 512
    public var height: Int32 = 512
    public var drawSteps: Int32 = 0
    public var cenPath: String?
    public var loraPath: String?
    public var sampler: String?
    public var erFirst: Float = 0
    public var seed: Int32 = 42
    public var guidance: Float = 1.0
    public var slgBlock: Int32 = -1
    public var slgEnd: Float = 0
    /// -1 auto, 0 force resident, 1 force 2-slot streaming from storage
    public var streamMode: Int32 = -1
    public var chunkSize: Int32 = 0

    public init() {}
}

public struct AnimaStepProgress: Sendable {
    public let stepIndex: Int32
    public let totalSteps: Int32
    public let sigmaFrom: Float
    public let sigmaTo: Float
    public let stepMs: Double
}

public enum AnimaChatEvent: Sendable {
    case thinking(String)
    case text(String)
    case toolCall(name: String, argumentsJSON: String)
    case done
}

private func cStringFrom(_ buf: [CChar]) -> String {
    buf.withUnsafeBufferPointer { ptr in
        guard let base = ptr.baseAddress else { return "" }
        return String(cString: base)
    }
}

private final class CallbackBox: @unchecked Sendable {
    let onProgress: ((AnimaStepProgress) -> Void)?
    let shouldCancel: (() -> Bool)?
    init(onProgress: ((AnimaStepProgress) -> Void)?, shouldCancel: (() -> Bool)?) {
        self.onProgress = onProgress
        self.shouldCancel = shouldCancel
    }
}

private func progressTrampoline(
    stepIdx: Int32, totalSteps: Int32, sigmaFrom: Float, sigmaTo: Float, stepMs: Double,
    userData: UnsafeMutableRawPointer?
) {
    guard let userData else { return }
    let box = Unmanaged<CallbackBox>.fromOpaque(userData).takeUnretainedValue()
    box.onProgress?(AnimaStepProgress(stepIndex: stepIdx, totalSteps: totalSteps,
                                      sigmaFrom: sigmaFrom, sigmaTo: sigmaTo, stepMs: stepMs))
}

private func cancelTrampoline(userData: UnsafeMutableRawPointer?) -> Int32 {
    guard let userData else { return 0 }
    let box = Unmanaged<CallbackBox>.fromOpaque(userData).takeUnretainedValue()
    return (box.shouldCancel?() == true) ? 1 : 0
}

private final class ChatCallbackBox: @unchecked Sendable {
    let onEvent: (AnimaChatEvent) -> Void
    let shouldStop: () -> Bool
    init(onEvent: @escaping (AnimaChatEvent) -> Void, shouldStop: @escaping () -> Bool) {
        self.onEvent = onEvent
        self.shouldStop = shouldStop
    }
}

private func chatEventTrampoline(
    kind: Int32, text: UnsafePointer<CChar>?, aux: UnsafePointer<CChar>?, userData: UnsafeMutableRawPointer?
) {
    guard let userData else { return }
    let box = Unmanaged<ChatCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    let t = text.map { String(cString: $0) } ?? ""
    let a = aux.map { String(cString: $0) } ?? ""
    switch AnimaChatEventKind(rawValue: UInt32(kind)) {
    case ANIMA_CHAT_EVENT_THINKING:
        box.onEvent(.thinking(t))
    case ANIMA_CHAT_EVENT_TEXT:
        box.onEvent(.text(t))
    case ANIMA_CHAT_EVENT_TOOL_CALL:
        box.onEvent(.toolCall(name: t, argumentsJSON: a))
    case ANIMA_CHAT_EVENT_DONE:
        box.onEvent(.done)
    default:
        break
    }
}

private func chatStopTrampoline(userData: UnsafeMutableRawPointer?) -> Int32 {
    guard let userData else { return 0 }
    let box = Unmanaged<ChatCallbackBox>.fromOpaque(userData).takeUnretainedValue()
    return box.shouldStop() ? 1 : 0
}

public enum AnimaEngine {
    public static func probe() throws -> AnimaMetalDeviceInfo {
        var nameBuf = [CChar](repeating: 0, count: 256)
        var workingSet: UInt64 = 0
        let rc = anima_mtl_probe(&nameBuf, nameBuf.count, &workingSet)
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: "Metal GPU unavailable")
        }
        return AnimaMetalDeviceInfo(
            name: cStringFrom(nameBuf),
            recommendedWorkingSetBytes: workingSet,
            supportsNeuralAccelerators: anima_mtl_has_neural_accel() != 0
        )
    }

    public static func quickBench() throws -> AnimaMetalQuickBench {
        var q8 = 0.0, q4 = 0.0, hc = 0.0
        var usedM4: Int32 = 0
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc = anima_mtl_quick_bench(&q8, &q4, &hc, &usedM4, &errBuf, errBuf.count)
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: cStringFrom(errBuf))
        }
        return AnimaMetalQuickBench(q8Tflops: q8, q4Tflops: q4, hcTflops: hc, usedMetal4: usedM4 != 0)
    }

    public static func lastFillSeconds() -> Double {
        anima_mtl_last_fill_sec()
    }

    public static func lastStalls() -> Int {
        Int(anima_mtl_last_stalls())
    }

    public static func reset() {
        anima_mtl_reset()
    }

    public static func lastChipBytes() -> UInt64 {
        anima_mtl_last_chip_bytes()
    }

    public static func inspectLoRA(safetensorsPath: String) throws -> AnimaLoraInfo {
        var info = AnimaMtlLoraInfo()
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc = safetensorsPath.withCString { p in
            anima_mtl_inspect_lora(p, &info, &errBuf, errBuf.count)
        }
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: cStringFrom(errBuf))
        }
        let model = withUnsafeBytes(of: info.model) { raw -> String in
            let ptr = raw.bindMemory(to: CChar.self).baseAddress!
            return String(cString: ptr)
        }
        return AnimaLoraInfo(
            model: model,
            rank: Int(info.rank),
            usedLayers: Int(info.used_layers),
            skippedLayers: Int(info.skipped_layers),
            gpuBytes: info.gpu_bytes
        )
    }

    public static func packLoRAs(
        items: [(path: String, strength: Float)],
        outputULoraPath: String,
        modelHint: String? = nil,
        gpuLimitBytes: UInt64 = 1_500_000_000
    ) throws -> String {
        guard !items.isEmpty else {
            throw AnimaMetalError(status: Int32(ANIMA_MTL_ERR_INVALID.rawValue), message: "No LoRAs provided")
        }
        var detected = [CChar](repeating: 0, count: 64)
        var errBuf = [CChar](repeating: 0, count: 512)
        let cPaths = items.map { strdup($0.path) }
        defer { cPaths.forEach { if let p = $0 { free(p) } } }
        let strengths = items.map(\.strength)
        let rc: Int32 = cPaths.withUnsafeBufferPointer { pp in
            let constPtr = UnsafePointer<UnsafePointer<CChar>?>(OpaquePointer(pp.baseAddress))
            return strengths.withUnsafeBufferPointer { sp in
                outputULoraPath.withCString { outP in
                    let call: (UnsafePointer<CChar>?) -> Int32 = { hintP in
                        anima_mtl_pack_loras(
                            constPtr, sp.baseAddress, Int32(items.count),
                            outP, hintP, gpuLimitBytes,
                            &detected, detected.count, &errBuf, errBuf.count
                        )
                    }
                    if let modelHint, !modelHint.isEmpty {
                        return modelHint.withCString { call($0) }
                    }
                    return call(nil)
                }
            }
        }
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: cStringFrom(errBuf))
        }
        return cStringFrom(detected)
    }

    public static func packLoRA(
        safetensorsPath: String,
        outputULoraPath: String,
        modelHint: String? = nil,
        strength: Float = 1.0
    ) throws -> String {
        try packLoRAs(
            items: [(safetensorsPath, strength)],
            outputULoraPath: outputULoraPath,
            modelHint: modelHint,
            gpuLimitBytes: 0
        )
    }

    public static func run(
        ggufPath: String,
        workDir: String,
        config: AnimaRunConfig = AnimaRunConfig(),
        onProgress: ((AnimaStepProgress) -> Void)? = nil,
        shouldCancel: (() -> Bool)? = nil
    ) throws {
        var opts = AnimaMtlOptions()
        anima_mtl_options_init(&opts)
        opts.loops = config.loops
        opts.width = config.width
        opts.height = config.height
        opts.draw_steps = config.drawSteps
        opts.er_first = config.erFirst
        opts.seed = config.seed
        opts.guidance = config.guidance
        opts.slg_block = config.slgBlock
        opts.slg_end = config.slgEnd
        opts.stream = config.streamMode
        opts.chunk_size = config.chunkSize

        let box = CallbackBox(onProgress: onProgress, shouldCancel: shouldCancel)
        let boxPtr = Unmanaged.passUnretained(box).toOpaque()
        opts.user_data = boxPtr
        if onProgress != nil { opts.on_progress = progressTrampoline }
        if shouldCancel != nil { opts.should_cancel = cancelTrampoline }

        var errBuf = [CChar](repeating: 0, count: 512)
        let rc: Int32 = withOptionalCStrings(config.cenPath, config.loraPath, config.sampler) { cenP, loraP, sampP in
            opts.cen_path = cenP
            opts.lora_path = loraP
            opts.sampler = sampP
            return ggufPath.withCString { gP in
                workDir.withCString { wP in
                    anima_mtl_run_ex(gP, wP, &opts, &errBuf, errBuf.count)
                }
            }
        }
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: cStringFrom(errBuf))
        }
    }

    public static func runTextTaps(
        readerGGUF: String,
        idsOrTextPath: String,
        outDir: String,
        threads: Int32 = 4,
        mode: String,
        dropRows: Int32 = 0,
        adapterGGUF: String? = nil,
        t5IdsPath: String? = nil,
        t5WeightsPath: String? = nil,
        useGPU: Bool = false
    ) throws {
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc: Int32 = withOptionalCStrings(adapterGGUF, t5IdsPath, t5WeightsPath) { adP, idP, wP in
            readerGGUF.withCString { rP in
                idsOrTextPath.withCString { iP in
                    outDir.withCString { oP in
                        mode.withCString { mP in
                            anima_mtl_texttaps(rP, iP, oP, threads, mP, dropRows, adP, idP, wP, useGPU ? 1 : 0, &errBuf, errBuf.count)
                        }
                    }
                }
            }
        }
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: cStringFrom(errBuf))
        }
    }

    public static func runFiboTaps(
        readerGGUF: String,
        mmprojGGUF: String,
        pictureRGBPath: String,
        width: Int32,
        height: Int32,
        instructionPath: String,
        outDir: String,
        threads: Int32 = 4,
        useGPU: Bool = true
    ) throws {
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc: Int32 = readerGGUF.withCString { rP in
            mmprojGGUF.withCString { mmP in
                pictureRGBPath.withCString { pP in
                    instructionPath.withCString { insP in
                        outDir.withCString { oP in
                            anima_mtl_fibotaps(rP, mmP, pP, width, height, insP, oP, threads, useGPU ? 1 : 0, &errBuf, errBuf.count)
                        }
                    }
                }
            }
        }
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: cStringFrom(errBuf))
        }
    }
}

public enum AnimaChat {
    public static func load(
        ggufPath: String,
        contextSize: Int32 = 8192,
        threads: Int32 = 4,
        useGPU: Bool = true
    ) throws {
        var errBuf = [CChar](repeating: 0, count: 512)
        let rc = ggufPath.withCString { p in
            anima_mtl_chat_load(p, contextSize, threads, useGPU ? 1 : 0, &errBuf, errBuf.count)
        }
        guard rc == 0 else {
            throw AnimaMetalError(status: rc, message: cStringFrom(errBuf))
        }
    }

    public static func unload() {
        anima_mtl_chat_unload()
    }

    public static func loadedPath() -> String? {
        var pathBuf = [CChar](repeating: 0, count: 1024)
        guard anima_mtl_chat_is_loaded(&pathBuf, pathBuf.count) != 0 else { return nil }
        return cStringFrom(pathBuf)
    }

    public static func complete(
        messagesJSON: String,
        toolsJSON: String? = nil,
        enableThinking: Bool = false,
        temperature: Float = 0.7,
        topP: Float = 0.8,
        topK: Int32 = 20,
        maxTokens: Int32 = 1024,
        shouldStop: @escaping @Sendable () -> Bool = { false }
    ) -> AsyncThrowingStream<AnimaChatEvent, Error> {
        AsyncThrowingStream { continuation in
            let worker = Task.detached(priority: .userInitiated) {
                let box = ChatCallbackBox(
                    onEvent: { ev in continuation.yield(ev) },
                    shouldStop: { shouldStop() || Task.isCancelled }
                )
                let boxPtr = Unmanaged.passUnretained(box).toOpaque()
                var errBuf = [CChar](repeating: 0, count: 512)
                let rc: Int32 = messagesJSON.withCString { mP in
                    let runCall: (UnsafePointer<CChar>?) -> Int32 = { tP in
                        anima_mtl_chat_complete(
                            mP, tP, enableThinking ? 1 : 0,
                            temperature, topP, topK, maxTokens,
                            chatEventTrampoline, chatStopTrampoline, boxPtr,
                            &errBuf, errBuf.count
                        )
                    }
                    if let toolsJSON {
                        return toolsJSON.withCString { runCall($0) }
                    }
                    return runCall(nil)
                }
                if rc == 0 {
                    continuation.finish()
                } else {
                    continuation.finish(throwing: AnimaMetalError(status: rc, message: cStringFrom(errBuf)))
                }
            }
            continuation.onTermination = { _ in worker.cancel() }
        }
    }
}

private func withOptionalCStrings<R>(
    _ a: String?, _ b: String?, _ c: String?,
    _ body: (UnsafePointer<CChar>?, UnsafePointer<CChar>?, UnsafePointer<CChar>?) -> R
) -> R {
    func withOpt(_ s: String?, _ fn: (UnsafePointer<CChar>?) -> R) -> R {
        if let s { return s.withCString(fn) }
        return fn(nil)
    }
    return withOpt(a) { pa in
        withOpt(b) { pb in
            withOpt(c) { pc in
                body(pa, pb, pc)
            }
        }
    }
}
