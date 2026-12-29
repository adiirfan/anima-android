import CoreML
import Foundation

/// Runs end-to-end p0 -> p1 parity check on ANE against PyTorch FP32 reference vectors.
/// Usage: parity_check <compiled_dir> <vectors_dir>
@main struct ParityCheck {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else {
            print("Usage: parity_check <compiled_dir> <vectors_dir>")
            exit(2)
        }
        let cDir = URL(fileURLWithPath: args[1])
        let vDir = URL(fileURLWithPath: args[2])

        for variant in ["w8", "w4"] {
            for seq in [1024, 2304] {
                let fn = "s\(seq)"
                let p0URL = cDir.appendingPathComponent("anima_ane_\(variant)_p0.mlmodelc")
                let p1URL = cDir.appendingPathComponent("anima_ane_\(variant)_p1.mlmodelc")
                let fm = FileManager.default
                guard fm.fileExists(atPath: p0URL.path), fm.fileExists(atPath: p1URL.path) else {
                    print("SKIP \(variant) \(fn) (missing bundle)")
                    continue
                }

                let cfg = MLModelConfiguration()
                cfg.computeUnits = .cpuAndNeuralEngine
                cfg.functionName = fn
                let p0 = try MLModel(contentsOf: p0URL, configuration: cfg)
                let p1 = try MLModel(contentsOf: p1URL, configuration: cfg)

                let x = try loadFP16(vDir.appendingPathComponent("\(fn)_x.f32"), [1, 68, 1, seq])
                let emb = try loadFP16(vDir.appendingPathComponent("\(fn)_emb.f32"), [1, 2048, 1, 1])
                let ctx = try loadFP16(vDir.appendingPathComponent("\(fn)_ctx.f32"), [1, 1024, 1, 256])
                let P = try loadFP16(vDir.appendingPathComponent("\(fn)_P.f32"), [1, 128, 1, seq])
                let Q = try loadFP16(vDir.appendingPathComponent("\(fn)_Q.f32"), [1, 128, 1, seq])
                let refMid = try loadF32(vDir.appendingPathComponent("\(fn)_x_mid.f32"))
                let refOut = try loadF32(vDir.appendingPathComponent("\(fn)_ref_out.f32"))

                let p0In = try MLDictionaryFeatureProvider(dictionary: [
                    "x": MLFeatureValue(multiArray: x),
                    "emb": MLFeatureValue(multiArray: emb),
                    "ctx": MLFeatureValue(multiArray: ctx),
                    "P": MLFeatureValue(multiArray: P),
                    "Q": MLFeatureValue(multiArray: Q),
                ])
                // Warmup once
                let opts = MLPredictionOptions()
                let _ = try await p0.prediction(from: p0In, options: opts)
                let t0 = DispatchTime.now().uptimeNanoseconds
                let p0Out = try await p0.prediction(from: p0In, options: opts)
                let t1 = DispatchTime.now().uptimeNanoseconds

                let xMid = p0Out.featureValue(for: "x_out")!.multiArrayValue!
                let embMid = p0Out.featureValue(for: "emb_out")!.multiArrayValue!
                let loraMid = p0Out.featureValue(for: "lora_out")!.multiArrayValue!
                let midMetrics = compare(arr: xMid, ref: refMid)

                let p1In = try MLDictionaryFeatureProvider(dictionary: [
                    "x": MLFeatureValue(multiArray: xMid),
                    "emb": MLFeatureValue(multiArray: embMid),
                    "lora": MLFeatureValue(multiArray: loraMid),
                    "ctx": MLFeatureValue(multiArray: ctx),
                    "P": MLFeatureValue(multiArray: P),
                    "Q": MLFeatureValue(multiArray: Q),
                ])
                let _ = try await p1.prediction(from: p1In, options: opts)
                let t2 = DispatchTime.now().uptimeNanoseconds
                let p1Out = try await p1.prediction(from: p1In, options: opts)
                let t3 = DispatchTime.now().uptimeNanoseconds

                let yOut = p1Out.featureValue(for: "out")!.multiArrayValue!
                let outMetrics = compare(arr: yOut, ref: refOut)
                let ms0 = Double(t1 - t0) / 1e6
                let ms1 = Double(t3 - t2) / 1e6
                print(String(format: "%@ %@ | p0=%.1fms p1=%.1fms total=%.1fms | x_mid corr=%.6f rel=%.5f max=%.4f | out corr=%.6f rel=%.5f max=%.4f finite=%@",
                             variant, fn, ms0, ms1, ms0 + ms1,
                             midMetrics.corr, midMetrics.rel, midMetrics.maxDiff,
                             outMetrics.corr, outMetrics.rel, outMetrics.maxDiff,
                             "\(outMetrics.finite)"))
            }
        }
    }

    static func loadF32(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        let n = data.count / 4
        var out = [Float](repeating: 0, count: n)
        _ = out.withUnsafeMutableBytes { data.copyBytes(to: $0, count: n * 4) }
        return out
    }

    static func loadFP16(_ url: URL, _ shape: [Int]) throws -> MLMultiArray {
        let f = try loadF32(url)
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        precondition(f.count == arr.count, "size mismatch \(f.count) != \(arr.count) for \(url.lastPathComponent)")
        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        for i in 0..<f.count { ptr[i] = Float16(f[i]) }
        return arr
    }

    static func compare(arr: MLMultiArray, ref: [Float]) -> (corr: Double, rel: Double, maxDiff: Double, finite: Bool) {
        let C = arr.shape[1].intValue
        let S = arr.shape[3].intValue
        precondition(C * S == ref.count, "shape mismatch \(arr.shape) vs \(ref.count)")
        let sC = arr.strides[1].intValue
        let sS = arr.strides[3].intValue
        let n = ref.count
        var sA = 0.0, sB = 0.0
        var finite = true
        let isFP16 = arr.dataType == .float16
        let p16 = arr.dataPointer.assumingMemoryBound(to: Float16.self)
        let p32 = arr.dataPointer.assumingMemoryBound(to: Float.self)
        @inline(__always) func val(_ c: Int, _ s: Int) -> Double {
            let idx = c * sC + s * sS
            return Double(isFP16 ? Float(p16[idx]) : p32[idx])
        }

        outer: for c in 0..<C {
            for s in 0..<S {
                let a = val(c, s)
                if !a.isFinite { finite = false; break outer }
                sA += a; sB += Double(ref[c * S + s])
            }
        }
        if !finite { return (0, 0, 0, false) }
        let mA = sA / Double(n), mB = sB / Double(n)
        var cov = 0.0, vA = 0.0, vB = 0.0, d2 = 0.0, r2 = 0.0, maxD = 0.0
        for c in 0..<C {
            for s in 0..<S {
                let a = val(c, s), b = Double(ref[c * S + s])
                let da = a - mA, db = b - mB
                cov += da * db; vA += da * da; vB += db * db
                let d = a - b
                d2 += d * d; r2 += b * b
                if abs(d) > maxD { maxD = abs(d) }
            }
        }
        let cr = cov / max(sqrt(vA * vB), 1e-12)
        let rel = sqrt(d2 / max(r2, 1e-12))
        return (cr, rel, maxD, true)
    }
}
