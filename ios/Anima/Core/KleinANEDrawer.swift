import CoreML
import Foundation

/// Runs FLUX.2 Klein 4B DiT inference on the Apple Neural Engine via Core ML bundles:
/// - `klein_ane_w8_prep.mlmodelc` (single-function, `.cpuOnly` via Accelerate/BNNS, unloaded before ANE chunks load)
/// - `klein_ane_w8_p0.mlmodelc` .. `klein_ane_w8_p3.mlmodelc` (multi-function `"t2i"` / `"edit"`, `.cpuAndNeuralEngine`)
///
/// Layout contract matches `ios/tools/klein_ane/export_klein_ane.py` and `vk_klein.h`:
/// - All tensors are 4D channels-first `[1, C, 1, S]` in `Float16`.
/// - Caller pre-divides `ctx` by `SD = 32.0`; Conv2d weights stay unscaled.
/// - Reads `noise.f32`, optional `ref.f32`, `ctx.f32`, `rope_P.f32`, `rope_Q.f32`, `sigmas.f32`;
///   writes `draw.f32` (`2304 * 128` floats) into `workDir`.
public enum KleinANEDrawer {
    public static let prepFile = "klein_ane_w8_prep.mlmodelc"
    public static let aneFiles: [String] = [
        "klein_ane_w8_p0.mlmodelc",
        "klein_ane_w8_p1.mlmodelc",
        "klein_ane_w8_p2.mlmodelc",
        "klein_ane_w8_p3.mlmodelc",
    ]
    public static let modelFiles: [String] = [prepFile] + aneFiles

    private static let outNI = 2304
    private static let ltMax = 128
    private static let imgChannels = 128
    private static let ctxDim = 7680
    private static let headDim = 128
    private static let tembDim = 256
    private static let sdScale: Float = 32.0

    private struct StepMods {
        let mia: MLMultiArray
        let mim: MLMultiArray
        let mta: MLMultiArray
        let mtm: MLMultiArray
        let ms: MLMultiArray
        let mf: MLMultiArray
    }

    public static func hasModels(in dir: URL) -> Bool {
        let fm = FileManager.default
        return modelFiles.allSatisfy { name in
            var isDir: ObjCBool = false
            let path = dir.appendingPathComponent(name).path
            return fm.fileExists(atPath: path, isDirectory: &isDir) && isDir.boolValue
        }
    }

    /// Runs full Klein 4B denoising on ANE and writes `draw.f32` into `workDir`.
    /// Returns `false` (without error) when ineligible so the caller falls back to Metal 4 GPU.
    public static func draw(
        modelDir: URL,
        workDir: URL,
        width: Int,
        height: Int,
        lt: Int,
        isEdit: Bool,
        sampler: String? = nil,
        sigmas: [Float]? = nil,
        seed: Int64 = 42,
        onProgress: (@Sendable (Int, Int, String) -> Void)? = nil,
        shouldCancel: (@Sendable () -> Bool)? = nil
    ) throws -> Bool {
        _ = seed
        guard width > 0, height > 0, width % 16 == 0, height % 16 == 0 else { return false }
        let li = (width / 16) * (height / 16)
        guard li == outNI else { return false }
        if isEdit && ProcessInfo.processInfo.environment["KLEIN_ANE_ALLOW_EDIT"] != "1" {
            return false
        }
        guard lt >= 1 && lt <= ltMax else { return false }
        if ProcessInfo.processInfo.environment["KLEIN_FORCE_GPU"] == "1" { return false }
        guard hasModels(in: modelDir) else { return false }

        let forceMem = ProcessInfo.processInfo.environment["KLEIN_ANE_FORCE_MEM"] == "1"
        guard forceMem || MetalDrawer.availableMemoryBytes() >= 4_600_000_000 else { return false }

        let resolvedSampler = (sampler?.isEmpty == false ? sampler! : "euler").lowercased()
        guard resolvedSampler == "euler" || resolvedSampler == "heun" || resolvedSampler == "dpmpp_2m" else {
            return false
        }

        if shouldCancel?() == true { throw cancelError() }

        let noise = try readF32(workDir.appendingPathComponent("noise.f32"))
        guard noise.count == outNI * imgChannels else {
            throw aneError(1, "noise.f32 has \(noise.count) floats, expected \(outNI * imgChannels)")
        }
        var refData = [Float]()
        if isEdit {
            refData = try readF32(workDir.appendingPathComponent("ref.f32"))
            guard refData.count == outNI * imgChannels else {
                throw aneError(2, "ref.f32 has \(refData.count) floats, expected \(outNI * imgChannels)")
            }
        }
        let ctxData = try readF32(workDir.appendingPathComponent("ctx.f32"))
        guard ctxData.count >= lt * ctxDim else {
            throw aneError(3, "ctx.f32 has \(ctxData.count) floats, expected >= \(lt * ctxDim)")
        }
        let ropeP = try readF32(workDir.appendingPathComponent("rope_P.f32"))
        let ropeQ = try readF32(workDir.appendingPathComponent("rope_Q.f32"))
        let ni = isEdit ? (outNI * 2) : outNI
        let nt = ni + ltMax
        let validRows = ni + lt
        guard ropeP.count >= validRows * headDim, ropeQ.count >= validRows * headDim else {
            throw aneError(4, "rope tables too short for validRows=\(validRows)")
        }

        var schedule: [Float]
        if let provided = sigmas, !provided.isEmpty {
            schedule = provided
        } else {
            let sigURL = workDir.appendingPathComponent("sigmas.f32")
            guard FileManager.default.fileExists(atPath: sigURL.path) else { return false }
            schedule = try readF32(sigURL)
        }
        if schedule.last != 0.0 {
            schedule.append(0.0)
        }
        let steps = schedule.count - 1
        guard steps >= 1 else { return false }

        // Phase 1: Run `prep` on .cpuOnly (Accelerate/BNNS, avoiding MPSGraph JIT compile and ANE S=1 bugs),
        // then exit autoreleasepool so prep (~185 MB) is fully released BEFORE loading p0..p3.
        let tPrep0 = DispatchTime.now().uptimeNanoseconds
        let (txt0, modsBySigma): (MLMultiArray, [Float: StepMods]) = try autoreleasepool {
            if shouldCancel?() == true { throw cancelError() }
            let pcfg = MLModelConfiguration()
            pcfg.computeUnits = .cpuOnly
            let prep = try MLModel(contentsOf: modelDir.appendingPathComponent(prepFile), configuration: pcfg)

            let ctxBuf = try makeFP16Array([1, ctxDim, 1, ltMax])
            let tembBuf = try makeFP16Array([1, tembDim, 1, 1])
            fillCtxScaled(into: ctxBuf, from: ctxData, validLt: lt)

            var txtOutCaptured: MLMultiArray?
            var table: [Float: StepMods] = [:]
            table.reserveCapacity(steps)
            for i in 0..<steps {
                let s = schedule[i]
                if table[s] != nil { continue }
                if shouldCancel?() == true { throw cancelError() }
                fillSinusoid(into: tembBuf, sigma: s)
                let po = try prep.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                    "ctx": MLFeatureValue(multiArray: ctxBuf),
                    "temb": MLFeatureValue(multiArray: tembBuf),
                ]))
                guard let txtArr = po.featureValue(for: "txt_out")?.multiArrayValue,
                      let mia = po.featureValue(for: "mia")?.multiArrayValue,
                      let mim = po.featureValue(for: "mim")?.multiArrayValue,
                      let mta = po.featureValue(for: "mta")?.multiArrayValue,
                      let mtm = po.featureValue(for: "mtm")?.multiArrayValue,
                      let ms = po.featureValue(for: "ms")?.multiArrayValue,
                      let mf = po.featureValue(for: "mf")?.multiArrayValue else {
                    throw aneError(5, "klein prep missing expected outputs")
                }
                if txtOutCaptured == nil {
                    txtOutCaptured = try cloneFP16(txtArr)
                }
                table[s] = StepMods(
                    mia: try cloneFP16(mia),
                    mim: try cloneFP16(mim),
                    mta: try cloneFP16(mta),
                    mtm: try cloneFP16(mtm),
                    ms: try cloneFP16(ms),
                    mf: try cloneFP16(mf)
                )
            }
            guard let txtFinal = txtOutCaptured else {
                throw aneError(6, "klein prep produced no txt_out")
            }
            return (txtFinal, table)
        }
        let prepMs = Double(DispatchTime.now().uptimeNanoseconds - tPrep0) / 1e6
        print(String(format: "[KLEIN_ANE] prep=%.1f ms (%d sigmas)", prepMs, modsBySigma.count))

        // Phase 2: Load slim p0..p3 on .cpuAndNeuralEngine and denoise.
        let fnName = isEdit ? "edit" : "t2i"
        var x = noise
        let sigma0 = schedule[0]
        if sigma0 != 1.0 {
            for k in 0..<x.count { x[k] *= sigma0 }
        }

        let completed: Bool = try autoreleasepool {
            if shouldCancel?() == true { throw cancelError() }
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndNeuralEngine
            cfg.functionName = fnName

            let tLoad0 = DispatchTime.now().uptimeNanoseconds
            var models: [MLModel] = []
            models.reserveCapacity(aneFiles.count)
            for name in aneFiles {
                if shouldCancel?() == true { throw cancelError() }
                let url = modelDir.appendingPathComponent(name)
                models.append(try MLModel(contentsOf: url, configuration: cfg))
            }
            let p0 = models[0], p1 = models[1], p2 = models[2], p3 = models[3]
            let loadMs = Double(DispatchTime.now().uptimeNanoseconds - tLoad0) / 1e6
            print(String(format: "[KLEIN_ANE] load fn=%@ %.1f ms", fnName, loadMs))

            let imgBuf = try makeFP16Array([1, imgChannels, 1, ni])
            let pBuf = try makeFP16Array([1, headDim, 1, nt])
            let qBuf = try makeFP16Array([1, headDim, 1, nt])
            let kbBuf = try makeFP16Array([1, 1, nt, 1])

            if isEdit {
                fillCols(into: imgBuf, from: refData, cols: outNI, colOffset: outNI, channels: imgChannels, scale: 1.0)
            }
            fillRope(into: pBuf, from: ropeP, validRows: validRows, totalRows: nt, padVal: 1.0)
            fillRope(into: qBuf, from: ropeQ, validRows: validRows, totalRows: nt, padVal: 0.0)
            fillKeyBias(into: kbBuf, validRows: validRows, totalRows: nt)

            var v = [Float](repeating: 0, count: outNI * imgChannels)
            var v2 = [Float]()
            var x2 = [Float]()
            var d = [Float]()
            var oldD = [Float]()

            func evalStep(at state: [Float], sigma: Float, into outV: inout [Float]) throws {
                if shouldCancel?() == true { throw cancelError() }
                guard let mods = modsBySigma[sigma] else {
                    throw aneError(7, "missing precomputed mods for sigma=\(sigma)")
                }
                try autoreleasepool {
                    fillCols(into: imgBuf, from: state, cols: outNI, colOffset: 0, channels: imgChannels, scale: 1.0)

                    let p0Out = try p0.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                        "img": MLFeatureValue(multiArray: imgBuf),
                        "txt": MLFeatureValue(multiArray: txt0),
                        "mia": MLFeatureValue(multiArray: mods.mia),
                        "mim": MLFeatureValue(multiArray: mods.mim),
                        "mta": MLFeatureValue(multiArray: mods.mta),
                        "mtm": MLFeatureValue(multiArray: mods.mtm),
                        "P": MLFeatureValue(multiArray: pBuf),
                        "Q": MLFeatureValue(multiArray: qBuf),
                        "kb": MLFeatureValue(multiArray: kbBuf),
                    ]))
                    if shouldCancel?() == true { throw cancelError() }
                    guard let imgMid = p0Out.featureValue(for: "img_out")?.multiArrayValue,
                          let txtMid = p0Out.featureValue(for: "txt_out")?.multiArrayValue else {
                        throw aneError(8, "klein p0 missing expected outputs")
                    }

                    let p1Out = try p1.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                        "img": MLFeatureValue(multiArray: imgMid),
                        "txt": MLFeatureValue(multiArray: txtMid),
                        "mia": MLFeatureValue(multiArray: mods.mia),
                        "mim": MLFeatureValue(multiArray: mods.mim),
                        "mta": MLFeatureValue(multiArray: mods.mta),
                        "mtm": MLFeatureValue(multiArray: mods.mtm),
                        "ms": MLFeatureValue(multiArray: mods.ms),
                        "P": MLFeatureValue(multiArray: pBuf),
                        "Q": MLFeatureValue(multiArray: qBuf),
                        "kb": MLFeatureValue(multiArray: kbBuf),
                    ]))
                    if shouldCancel?() == true { throw cancelError() }
                    guard let x1 = p1Out.featureValue(for: "x_out")?.multiArrayValue else {
                        throw aneError(9, "klein p1 missing x_out")
                    }

                    let p2Out = try p2.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                        "x": MLFeatureValue(multiArray: x1),
                        "ms": MLFeatureValue(multiArray: mods.ms),
                        "P": MLFeatureValue(multiArray: pBuf),
                        "Q": MLFeatureValue(multiArray: qBuf),
                        "kb": MLFeatureValue(multiArray: kbBuf),
                    ]))
                    if shouldCancel?() == true { throw cancelError() }
                    guard let x2Mid = p2Out.featureValue(for: "x_out")?.multiArrayValue else {
                        throw aneError(10, "klein p2 missing x_out")
                    }

                    let p3Out = try p3.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                        "x": MLFeatureValue(multiArray: x2Mid),
                        "ms": MLFeatureValue(multiArray: mods.ms),
                        "mf": MLFeatureValue(multiArray: mods.mf),
                        "P": MLFeatureValue(multiArray: pBuf),
                        "Q": MLFeatureValue(multiArray: qBuf),
                        "kb": MLFeatureValue(multiArray: kbBuf),
                    ]))
                    guard let outArr = p3Out.featureValue(for: "out")?.multiArrayValue else {
                        throw aneError(11, "klein p3 missing out")
                    }
                    unpackOutput(from: outArr, into: &outV, cols: outNI, channels: imgChannels)
                }
            }

            let count = outNI * imgChannels
            for i in 0..<steps {
                let ts0 = DispatchTime.now().uptimeNanoseconds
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

                let stepMs = Double(DispatchTime.now().uptimeNanoseconds - ts0) / 1e6
                print(String(format: "[KLEIN_ANE] step %d/%d %.1f ms", i + 1, steps, stepMs))
                onProgress?(i + 1, steps, "step \(i + 1) of \(steps) (ANE w8)")
            }
            return true
        }

        guard completed else { return false }
        try writeF32(workDir.appendingPathComponent("draw.f32"), x)
        return true
    }

    // MARK: - Tensor packing / unpacking

    private static func makeFP16Array(_ shape: [Int]) throws -> MLMultiArray {
        try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
    }

    private static func cloneFP16(_ src: MLMultiArray) throws -> MLMultiArray {
        let dst = try MLMultiArray(shape: src.shape, dataType: .float16)
        let sS = src.strides, dS = dst.strides
        let C = src.shape[1].intValue, S = src.shape[3].intValue
        let dp = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        if src.dataType == .float16 {
            let sp = src.dataPointer.assumingMemoryBound(to: Float16.self)
            for c in 0..<C {
                let sOff = c * sS[1].intValue
                let dOff = c * dS[1].intValue
                for s in 0..<S {
                    dp[dOff + s * dS[3].intValue] = sp[sOff + s * sS[3].intValue]
                }
            }
        } else {
            let sp = src.dataPointer.assumingMemoryBound(to: Float.self)
            for c in 0..<C {
                let sOff = c * sS[1].intValue
                let dOff = c * dS[1].intValue
                for s in 0..<S {
                    dp[dOff + s * dS[3].intValue] = Float16(sp[sOff + s * sS[3].intValue])
                }
            }
        }
        return dst
    }

    private static func fillCols(
        into arr: MLMultiArray,
        from src: [Float],
        cols: Int,
        colOffset: Int,
        channels: Int,
        scale: Float
    ) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for n in 0..<cols {
            let row = n * channels
            let colOff = (colOffset + n) * sS
            for c in 0..<channels {
                ptr[c * sC + colOff] = Float16(src[row + c] * scale)
            }
        }
    }

    /// Writes `ctx` `[lt, 7680]` divided by `SD=32.0` into FP16 `[1, 7680, 1, 128]`, zeroing padding columns.
    private static func fillCtxScaled(into arr: MLMultiArray, from ctx: [Float], validLt: Int) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let invSD: Float = 1.0 / sdScale
        for r in 0..<validLt {
            let row = r * ctxDim
            let colOff = r * sS
            for c in 0..<ctxDim {
                ptr[c * sC + colOff] = Float16(ctx[row + c] * invSD)
            }
        }
        for r in validLt..<ltMax {
            let colOff = r * sS
            for c in 0..<ctxDim {
                ptr[c * sC + colOff] = 0
            }
        }
    }

    private static func fillRope(into arr: MLMultiArray, from src: [Float], validRows: Int, totalRows: Int, padVal: Float16) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for r in 0..<validRows {
            let row = r * headDim
            let colOff = r * sS
            for c in 0..<headDim {
                ptr[c * sC + colOff] = Float16(src[row + c])
            }
        }
        for r in validRows..<totalRows {
            let colOff = r * sS
            for c in 0..<headDim {
                ptr[c * sC + colOff] = padVal
            }
        }
    }

    private static func fillKeyBias(into arr: MLMultiArray, validRows: Int, totalRows: Int) {
        let sR = arr.strides[2].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for r in 0..<validRows {
            ptr[r * sR] = 0
        }
        let neg: Float16 = -10000.0
        for r in validRows..<totalRows {
            ptr[r * sR] = neg
        }
    }

    /// Exact match to `vk_klein.h`: `cos/sin(1000 * sigma * exp(-log(10000) * i / 128))`.
    private static func fillSinusoid(into arr: MLMultiArray, sigma: Float) {
        let half = tembDim / 2
        let invHalf = -logf(10000.0) / Float(half)
        let sC = arr.strides[1].intValue
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let t = 1000.0 * sigma
        for k in 0..<half {
            let a = t * expf(invHalf * Float(k))
            ptr[k * sC] = Float16(cosf(a))
            ptr[(half + k) * sC] = Float16(sinf(a))
        }
    }

    private static func unpackOutput(from arr: MLMultiArray, into dst: inout [Float], cols: Int, channels: Int) {
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        if arr.dataType == .float16 {
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
            for n in 0..<cols {
                let row = n * channels
                let colOff = n * sS
                for c in 0..<channels {
                    dst[row + c] = Float(ptr[c * sC + colOff])
                }
            }
        } else {
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
            for n in 0..<cols {
                let row = n * channels
                let colOff = n * sS
                for c in 0..<channels {
                    dst[row + c] = ptr[c * sC + colOff]
                }
            }
        }
    }

    // MARK: - File I/O & Errors

    private static func readF32(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count % MemoryLayout<Float>.size == 0 else {
            throw aneError(12, "File size not aligned to float32: \(url.lastPathComponent)")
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
        NSError(domain: "KleinANEDrawer", code: code, userInfo: [NSLocalizedDescriptionKey: message])
    }

    private static func cancelError() -> NSError {
        NSError(domain: "AnimaMetal", code: 6, userInfo: [NSLocalizedDescriptionKey: "cancelled"])
    }
}
