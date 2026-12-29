import CoreML
import Foundation

/// Runs Anima DiT inference on the Apple Neural Engine via Core ML multi-function `.mlmodelc` bundles
/// (`anima_ane_<variant>_p0.mlmodelc` and `anima_ane_<variant>_p1.mlmodelc`).
///
/// Layout contract matches `ios/tools/anima_ane/export_anima_ane.py` and `vk_anima.h`:
/// - All tensors are 4D channels-first `[1, C, 1, S]` in `Float16`.
/// - Function name is `"s\(hp * wp)"` (`s1024`, `s1008`, `s2304`).
/// - Reads `patches.f32`, `ctx.f32`, and `sigmas.f32` from `workDir`; writes `draw.f32` to `workDir`.
public enum AnimaANEDrawer {
    public static let supportedTokenCounts: Set<Int> = [1024, 1008, 2304]
    public static let defaultVariantOrder: [String] = ["w8"]

    private static let modelDim = 2048
    private static let headDim = 128
    private static let ctxDim = 1024
    private static let ctxSlots = 256
    private static let patchChannels = 68
    private static let latentChannels = 64

    public static func modelFiles(variant: String) -> [String] {
        ["anima_ane_\(variant)_p0.mlmodelc", "anima_ane_\(variant)_p1.mlmodelc"]
    }

    /// Returns the resolved variant (`"w8"` or `"w4"`) if both chunk bundles exist under `dir`,
    /// or `nil` otherwise. Honors an explicit `variant` argument or the `ANIMA_ANE_VARIANT`
    /// environment override (`"w8"` / `"w4"`), preferring `"w8"` by default.
    public static func hasModels(in dir: URL, variant: String? = nil) -> String? {
        let envVariant = ProcessInfo.processInfo.environment["ANIMA_ANE_VARIANT"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let candidates: [String]
        if let v = variant, !v.isEmpty {
            candidates = [v.lowercased()]
        } else if let e = envVariant, !e.isEmpty {
            candidates = [e]
        } else {
            candidates = defaultVariantOrder
        }
        let fm = FileManager.default
        for v in candidates {
            let files = modelFiles(variant: v)
            let ok = files.allSatisfy { name in
                var isDir: ObjCBool = false
                let path = dir.appendingPathComponent(name).path
                return fm.fileExists(atPath: path, isDirectory: &isDir) && isDir.boolValue
            }
            if ok { return v }
        }
        return nil
    }

    /// Runs full Anima DiT denoising on ANE and writes `draw.f32` into `workDir`.
    /// Returns `false` (without error) if the requested resolution, variant, or sampler is not
    /// supported so the caller can fall back to the Metal GPU path.
    /// Throws if `shouldCancel` triggers or if Core ML / file I/O fails.
    public static func draw(
        modelDir: URL,
        workDir: URL,
        width: Int,
        height: Int,
        sampler: String? = nil,
        sigmas: [Float]? = nil,
        seed: Int64 = 42,
        variant: String? = nil,
        onProgress: (@Sendable (Int, Int, String) -> Void)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> Bool {
        _ = seed  // reserved for stochastic samplers (currently handled by GPU fallback)
        guard width > 0, height > 0, width % 16 == 0, height % 16 == 0 else { return false }
        let hp = height / 16
        let wp = width / 16
        let seqLen = hp * wp
        guard supportedTokenCounts.contains(seqLen) else { return false }
        if seqLen == 2304 && ProcessInfo.processInfo.environment["ANIMA_ANE_ALLOW_768"] != "1" {
            return false
        }

        let resolvedSampler = (sampler?.isEmpty == false ? sampler! : "euler").lowercased()
        guard resolvedSampler == "euler" || resolvedSampler == "heun" || resolvedSampler == "dpmpp_2m" else {
            return false
        }

        guard let chosenVariant = hasModels(in: modelDir, variant: variant) else {
            return false
        }

        if shouldCancel?() == true { throw cancelError() }

        let patchesURL = workDir.appendingPathComponent("patches.f32")
        let ctxURL = workDir.appendingPathComponent("ctx.f32")
        var patches = try readF32(patchesURL)
        let ctxData = try readF32(ctxURL)
        guard patches.count == seqLen * patchChannels else {
            throw aneError(1, "patches.f32 has \(patches.count) floats, expected \(seqLen * patchChannels)")
        }
        guard ctxData.count == ctxSlots * ctxDim else {
            throw aneError(2, "ctx.f32 has \(ctxData.count) floats, expected \(ctxSlots * ctxDim)")
        }

        var schedule: [Float]
        if let provided = sigmas, !provided.isEmpty {
            schedule = provided
        } else {
            let sigURL = workDir.appendingPathComponent("sigmas.f32")
            if FileManager.default.fileExists(atPath: sigURL.path) {
                schedule = try readF32(sigURL)
            } else {
                return false
            }
        }
        if schedule.last != 0.0 {
            schedule.append(0.0)
        }
        let steps = schedule.count - 1
        guard steps >= 1 else { return false }

        let fnName = "s\(seqLen)"
        let files = modelFiles(variant: chosenVariant)
        let p0URL = modelDir.appendingPathComponent(files[0])
        let p1URL = modelDir.appendingPathComponent(files[1])

        // Keep starting noise scaled to sigmas[0], preserving constant patch channels 64..<68.
        var x = [Float](repeating: 0, count: seqLen * latentChannels)
        let sigma0 = schedule[0]
        for n in 0..<seqLen {
            let pBase = n * patchChannels
            let xBase = n * latentChannels
            for c in 0..<latentChannels {
                x[xBase + c] = patches[pBase + c] * sigma0
            }
        }

        let completed: Bool = try autoreleasepool {
            if shouldCancel?() == true { throw cancelError() }

            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            cfg.functionName = fnName

            let p0 = try MLModel(contentsOf: p0URL, configuration: cfg)
            if shouldCancel?() == true { throw cancelError() }
            let p1 = try MLModel(contentsOf: p1URL, configuration: cfg)

            // Pre-allocate reusable FP16 4D [1, C, 1, S] buffers.
            let xBuf = try makeFP16Array([1, patchChannels, 1, seqLen])
            let embBuf = try makeFP16Array([1, modelDim, 1, 1])
            let ctxBuf = try makeFP16Array([1, ctxDim, 1, ctxSlots])
            let pBuf = try makeFP16Array([1, headDim, 1, seqLen])
            let qBuf = try makeFP16Array([1, headDim, 1, seqLen])

            fillPatches(into: xBuf, from: patches, seqLen: seqLen)
            fillCtx(into: ctxBuf, from: ctxData)
            fillRopeTables(hp: hp, wp: wp, pBuf: pBuf, qBuf: qBuf)

            var v = [Float](repeating: 0, count: seqLen * latentChannels)
            var v2 = [Float]()
            var x2 = [Float]()
            var d = [Float]()
            var oldD = [Float]()

            func evalStep(at state: [Float], sigma: Float, into outV: inout [Float]) throws {
                if shouldCancel?() == true { throw cancelError() }
                try autoreleasepool {
                    updateLatentChannels(into: xBuf, from: state, seqLen: seqLen)
                    fillSinusoid(into: embBuf, sigma: sigma)

                    let p0In = try MLDictionaryFeatureProvider(dictionary: [
                        "x": MLFeatureValue(multiArray: xBuf),
                        "emb": MLFeatureValue(multiArray: embBuf),
                        "ctx": MLFeatureValue(multiArray: ctxBuf),
                        "P": MLFeatureValue(multiArray: pBuf),
                        "Q": MLFeatureValue(multiArray: qBuf),
                    ])
                    let p0Out = try p0.prediction(from: p0In)
                    if shouldCancel?() == true { throw cancelError() }

                    guard let xMid = p0Out.featureValue(for: "x_out")?.multiArrayValue,
                          let embMid = p0Out.featureValue(for: "emb_out")?.multiArrayValue,
                          let loraMid = p0Out.featureValue(for: "lora_out")?.multiArrayValue else {
                        throw aneError(3, "p0 missing expected outputs (x_out, emb_out, lora_out)")
                    }

                    let p1In = try MLDictionaryFeatureProvider(dictionary: [
                        "x": MLFeatureValue(multiArray: xMid),
                        "emb": MLFeatureValue(multiArray: embMid),
                        "lora": MLFeatureValue(multiArray: loraMid),
                        "ctx": MLFeatureValue(multiArray: ctxBuf),
                        "P": MLFeatureValue(multiArray: pBuf),
                        "Q": MLFeatureValue(multiArray: qBuf),
                    ])
                    let p1Out = try p1.prediction(from: p1In)
                    guard let yArr = p1Out.featureValue(for: "out")?.multiArrayValue else {
                        throw aneError(4, "p1 missing expected output (out)")
                    }
                    unpackOutput(from: yArr, into: &outV, seqLen: seqLen)
                }
            }

            let count = seqLen * latentChannels
            for i in 0..<steps {
                let s = schedule[i]
                let sn = schedule[i + 1]
                try evalStep(at: x, sigma: s, into: &v)

                switch resolvedSampler {
                case "euler":
                    let dt = sn - s
                    for k in 0..<count { x[k] += dt * v[k] }

                case "heun":
                    let dt = sn - s
                    if sn == 0 {
                        for k in 0..<count { x[k] += dt * v[k] }
                    } else {
                        if x2.count != count { x2 = [Float](repeating: 0, count: count) }
                        if v2.count != count { v2 = [Float](repeating: 0, count: count) }
                        for k in 0..<count { x2[k] = x[k] + dt * v[k] }
                        try evalStep(at: x2, sigma: sn, into: &v2)
                        let halfDt = dt * 0.5
                        for k in 0..<count { x[k] += halfDt * (v[k] + v2[k]) }
                    }

                case "dpmpp_2m":
                    if d.count != count { d = [Float](repeating: 0, count: count) }
                    for k in 0..<count { d[k] = x[k] - s * v[k] }
                    if sn == 0 {
                        x = d
                    } else {
                        let t = -log(Double(s))
                        let tn = -log(Double(sn))
                        let hh = tn - t
                        let a = Float(Double(sn) / Double(s))
                        let b = Float(-expm1(-hh))
                        if i == 0 {
                            for k in 0..<count { x[k] = a * x[k] + b * d[k] }
                        } else {
                            let prevS = Double(schedule[i - 1])
                            let r = (t - (-log(prevS))) / hh
                            let c1 = Float(1.0 + 1.0 / (2.0 * r))
                            let c2 = Float(1.0 / (2.0 * r))
                            for k in 0..<count { x[k] = a * x[k] + b * (c1 * d[k] - c2 * oldD[k]) }
                        }
                        oldD = d
                    }

                default:
                    return false
                }

                onProgress?(i + 1, steps, "step \(i + 1) of \(steps) (ANE \(chosenVariant))")
            }
            return true
        }

        guard completed else { return false }

        for n in 0..<seqLen {
            let pBase = n * patchChannels
            let xBase = n * latentChannels
            for c in 0..<latentChannels {
                patches[pBase + c] = x[xBase + c]
            }
        }
        try writeF32(workDir.appendingPathComponent("draw.f32"), patches)
        return true
    }

    // MARK: - Tensor packing / unpacking

    private static func makeFP16Array(_ shape: [Int]) throws -> MLMultiArray {
        try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
    }

    /// Writes `patches` `[L, 68]` into FP16 `[1, 68, 1, L]`.
    private static func fillPatches(into arr: MLMultiArray, from patches: [Float], seqLen: Int) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for n in 0..<seqLen {
            let row = n * patchChannels
            let colOff = n * sS
            for c in 0..<patchChannels {
                ptr[c * sC + colOff] = Float16(patches[row + c])
            }
        }
    }

    /// Updates only channels `0..<64` of FP16 `[1, 68, 1, L]`, leaving position channels `64..<68` untouched.
    private static func updateLatentChannels(into arr: MLMultiArray, from x: [Float], seqLen: Int) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for n in 0..<seqLen {
            let row = n * latentChannels
            let colOff = n * sS
            for c in 0..<latentChannels {
                ptr[c * sC + colOff] = Float16(x[row + c])
            }
        }
    }

    /// Writes `ctx` `[256, 1024]` into FP16 `[1, 1024, 1, 256]`.
    private static func fillCtx(into arr: MLMultiArray, from ctx: [Float]) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for r in 0..<ctxSlots {
            let row = r * ctxDim
            let colOff = r * sS
            for c in 0..<ctxDim {
                ptr[c * sC + colOff] = Float16(ctx[row + c])
            }
        }
    }

    /// Exact match to `vk_anima.h:ropeTables(hp, wp)`, packed directly into FP16 `[1, 128, 1, hp*wp]`.
    private static func fillRopeTables(hp: Int, wp: Int, pBuf: MLMultiArray, qBuf: MLMultiArray) {
        let dh = headDim / 6 * 2
        let dt = headDim - 2 * dh
        let th = 10000.0 * pow(4.0, Double(dh) / Double(dh - 2))
        let seqLen = hp * wp
        let pSC = pBuf.strides[1].intValue
        let pSS = pBuf.strides[3].intValue
        let qSC = qBuf.strides[1].intValue
        let qSS = qBuf.strides[3].intValue
        let pPtr = pBuf.dataPointer.assumingMemoryBound(to: Float16.self)
        let qPtr = qBuf.dataPointer.assumingMemoryBound(to: Float16.self)

        // Initialize P = 1, Q = 0.
        for c in 0..<headDim {
            let pOff = c * pSC
            let qOff = c * qSC
            for n in 0..<seqLen {
                pPtr[pOff + n * pSS] = 1
                qPtr[qOff + n * qSS] = 0
            }
        }

        let halfDh = dh / 2
        var freqs = [Double](repeating: 0, count: halfDh)
        for i in 0..<halfDh {
            freqs[i] = 1.0 / pow(th, Double(2 * i) / Double(dh))
        }

        for y in 0..<hp {
            for x in 0..<wp {
                let n = y * wp + x
                let pN = n * pSS
                let qN = n * qSS
                for i in 0..<halfDh {
                    let f = freqs[i]
                    let ky = dt / 2 + i
                    let kx = dt / 2 + halfDh + i
                    let ay = Double(y) * f
                    let ax = Double(x) * f
                    let cy = Float16(Float(cos(ay)))
                    let sy = Float16(Float(sin(ay)))
                    let cx = Float16(Float(cos(ax)))
                    let sx = Float16(Float(sin(ax)))
                    pPtr[ky * pSC + pN] = cy
                    pPtr[(64 + ky) * pSC + pN] = cy
                    qPtr[ky * qSC + qN] = -sy
                    qPtr[(64 + ky) * qSC + qN] = sy
                    pPtr[kx * pSC + pN] = cx
                    pPtr[(64 + kx) * pSC + pN] = cx
                    qPtr[kx * qSC + qN] = -sx
                    qPtr[(64 + kx) * qSC + qN] = sx
                }
            }
        }
    }

    /// Exact match to `vk_anima.h` / `anima_qnn.py` timestep sinusoid into FP16 `[1, 2048, 1, 1]`.
    private static func fillSinusoid(into arr: MLMultiArray, sigma: Float) {
        let half = modelDim / 2
        let invHalf = -logf(10000.0) / Float(half)
        let sC = arr.strides[1].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for k in 0..<half {
            let a = sigma * expf(invHalf * Float(k))
            ptr[k * sC] = Float16(cosf(a))
            ptr[(half + k) * sC] = Float16(sinf(a))
        }
    }

    /// Unpacks `out [1, 64, 1, L]` into `v [L, 64]` using `vk_anima.h:236`:
    /// `v[n * 64 + Cc * 4 + pp] = y[n * 64 + pp * 16 + Cc]`.
    private static func unpackOutput(from arr: MLMultiArray, into v: inout [Float], seqLen: Int) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let isFP16 = arr.dataType == .float16
        if isFP16 {
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
            for n in 0..<seqLen {
                let vBase = n * latentChannels
                let colOff = n * sS
                for cc in 0..<16 {
                    let dst = vBase + cc * 4
                    for pp in 0..<4 {
                        v[dst + pp] = Float(ptr[(pp * 16 + cc) * sC + colOff])
                    }
                }
            }
        } else {
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
            for n in 0..<seqLen {
                let vBase = n * latentChannels
                let colOff = n * sS
                for cc in 0..<16 {
                    let dst = vBase + cc * 4
                    for pp in 0..<4 {
                        v[dst + pp] = ptr[(pp * 16 + cc) * sC + colOff]
                    }
                }
            }
        }
    }

    // MARK: - File I/O & Errors

    private static func readF32(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count % MemoryLayout<Float>.size == 0 else {
            throw aneError(5, "File size not aligned to float32: \(url.lastPathComponent)")
        }
        let count = data.count / MemoryLayout<Float>.size
        var out = [Float](repeating: 0, count: count)
        _ = out.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst, count: count * MemoryLayout<Float>.size)
        }
        return out
    }

    private static func writeF32(_ url: URL, _ values: [Float]) throws {
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: url, options: .atomic)
    }

    private static func aneError(_ code: Int, _ message: String) -> NSError {
        NSError(domain: "AnimaANEDrawer", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }

    private static func cancelError() -> NSError {
        NSError(domain: "AnimaMetal", code: 6, userInfo: [NSLocalizedDescriptionKey: "cancelled"])
    }
}
