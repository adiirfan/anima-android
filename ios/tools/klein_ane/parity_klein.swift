import CoreML
import Foundation

/// Runs end-to-end Klein ANE prep (.cpuAndGPU) -> p0 -> p1 -> p2 -> p3 (.cpuAndNeuralEngine)
/// parity check against PyTorch FP32 reference vectors.
/// Usage: parity_klein <compiled_dir> <vectors_dir>
@main struct ParityKlein {
    static func main() async throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else {
            print("Usage: parity_klein <compiled_dir> <vectors_dir>")
            exit(2)
        }
        let cDir = URL(fileURLWithPath: args[1])
        let vDir = URL(fileURLWithPath: args[2])

        let img = try loadFP16(vDir.appendingPathComponent("img.f32"), [1, 128, 1, 2304])
        let ctx = try loadFP16(vDir.appendingPathComponent("ctx.f32"), [1, 7680, 1, 128])
        let temb = try loadFP16(vDir.appendingPathComponent("temb.f32"), [1, 256, 1, 1])
        let P = try loadFP16(vDir.appendingPathComponent("P.f32"), [1, 128, 1, 2432])
        let Q = try loadFP16(vDir.appendingPathComponent("Q.f32"), [1, 128, 1, 2432])
        let kb = try loadFP16(vDir.appendingPathComponent("kb.f32"), [1, 1, 2432, 1])
        let refOut = try loadF32(vDir.appendingPathComponent("ref_out.f32"))

        // Run prep on cpuAndGPU first, then release it
        let tp0 = DispatchTime.now().uptimeNanoseconds
        let (txt0, mia, mim, mta, mtm, ms, mf): (MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray, MLMultiArray) = try {
            let pcfg = MLModelConfiguration()
            pcfg.computeUnits = .cpuAndGPU
            let prep = try MLModel(contentsOf: cDir.appendingPathComponent("klein_ane_w8_prep.mlmodelc"), configuration: pcfg)
            let po = try prep.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "ctx": MLFeatureValue(multiArray: ctx),
                "temb": MLFeatureValue(multiArray: temb),
            ]))
            return (
                try cloneFP16(po.featureValue(for: "txt_out")!.multiArrayValue!),
                try cloneFP16(po.featureValue(for: "mia")!.multiArrayValue!),
                try cloneFP16(po.featureValue(for: "mim")!.multiArrayValue!),
                try cloneFP16(po.featureValue(for: "mta")!.multiArrayValue!),
                try cloneFP16(po.featureValue(for: "mtm")!.multiArrayValue!),
                try cloneFP16(po.featureValue(for: "ms")!.multiArrayValue!),
                try cloneFP16(po.featureValue(for: "mf")!.multiArrayValue!)
            )
        }()
        let prepMs = Double(DispatchTime.now().uptimeNanoseconds - tp0) / 1e6

        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        cfg.functionName = "t2i"
        let p0 = try MLModel(contentsOf: cDir.appendingPathComponent("klein_ane_w8_p0.mlmodelc"), configuration: cfg)
        let p1 = try MLModel(contentsOf: cDir.appendingPathComponent("klein_ane_w8_p1.mlmodelc"), configuration: cfg)
        let p2 = try MLModel(contentsOf: cDir.appendingPathComponent("klein_ane_w8_p2.mlmodelc"), configuration: cfg)
        let p3 = try MLModel(contentsOf: cDir.appendingPathComponent("klein_ane_w8_p3.mlmodelc"), configuration: cfg)

        func runOnce() async throws -> (MLMultiArray, [Double]) {
            let t0 = DispatchTime.now().uptimeNanoseconds
            let o0 = try await p0.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "img": MLFeatureValue(multiArray: img),
                "txt": MLFeatureValue(multiArray: txt0),
                "mia": MLFeatureValue(multiArray: mia),
                "mim": MLFeatureValue(multiArray: mim),
                "mta": MLFeatureValue(multiArray: mta),
                "mtm": MLFeatureValue(multiArray: mtm),
                "P": MLFeatureValue(multiArray: P),
                "Q": MLFeatureValue(multiArray: Q),
                "kb": MLFeatureValue(multiArray: kb),
            ]))
            let t1 = DispatchTime.now().uptimeNanoseconds
            let imgM = o0.featureValue(for: "img_out")!.multiArrayValue!
            let txtM = o0.featureValue(for: "txt_out")!.multiArrayValue!

            let o1 = try await p1.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "img": MLFeatureValue(multiArray: imgM),
                "txt": MLFeatureValue(multiArray: txtM),
                "mia": MLFeatureValue(multiArray: mia),
                "mim": MLFeatureValue(multiArray: mim),
                "mta": MLFeatureValue(multiArray: mta),
                "mtm": MLFeatureValue(multiArray: mtm),
                "ms": MLFeatureValue(multiArray: ms),
                "P": MLFeatureValue(multiArray: P),
                "Q": MLFeatureValue(multiArray: Q),
                "kb": MLFeatureValue(multiArray: kb),
            ]))
            let t2 = DispatchTime.now().uptimeNanoseconds
            let x1 = o1.featureValue(for: "x_out")!.multiArrayValue!

            let o2 = try await p2.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "x": MLFeatureValue(multiArray: x1),
                "ms": MLFeatureValue(multiArray: ms),
                "P": MLFeatureValue(multiArray: P),
                "Q": MLFeatureValue(multiArray: Q),
                "kb": MLFeatureValue(multiArray: kb),
            ]))
            let t3 = DispatchTime.now().uptimeNanoseconds
            let x2 = o2.featureValue(for: "x_out")!.multiArrayValue!

            let o3 = try await p3.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "x": MLFeatureValue(multiArray: x2),
                "ms": MLFeatureValue(multiArray: ms),
                "mf": MLFeatureValue(multiArray: mf),
                "P": MLFeatureValue(multiArray: P),
                "Q": MLFeatureValue(multiArray: Q),
                "kb": MLFeatureValue(multiArray: kb),
            ]))
            let t4 = DispatchTime.now().uptimeNanoseconds
            return (o3.featureValue(for: "out")!.multiArrayValue!, [
                Double(t1 - t0) / 1e6,
                Double(t2 - t1) / 1e6,
                Double(t3 - t2) / 1e6,
                Double(t4 - t3) / 1e6,
            ])
        }

        _ = try await runOnce()  // warmup
        let (outArr, msArr) = try await runOnce()
        let C = outArr.shape[1].intValue
        let S = outArr.shape[3].intValue
        precondition(C * S == refOut.count, "shape mismatch \(outArr.shape) vs \(refOut.count)")
        let sC = outArr.strides[1].intValue
        let sS = outArr.strides[3].intValue
        let isFP16 = outArr.dataType == .float16
        let p16 = outArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let p32 = outArr.dataPointer.assumingMemoryBound(to: Float.self)

        var finite = true
        var dot = 0.0, nA = 0.0, nB = 0.0, diffSq = 0.0, maxDiff = 0.0
        for c in 0..<C {
            for s in 0..<S {
                let idx = c * sC + s * sS
                let a = Double(isFP16 ? Float(p16[idx]) : p32[idx])
                let b = Double(refOut[c * S + s])
                if !a.isFinite { finite = false }
                dot += a * b
                nA += a * a
                nB += b * b
                let d = a - b
                diffSq += d * d
                if abs(d) > maxDiff { maxDiff = abs(d) }
            }
        }
        let corr = (nA > 0 && nB > 0) ? dot / (sqrt(nA) * sqrt(nB)) : 0.0
        let rel = (nB > 0) ? sqrt(diffSq) / sqrt(nB) : 0.0
        print(String(format: "klein w8 t2i | prep=%.1fms (w/load) | p0=%.1fms p1=%.1fms p2=%.1fms p3=%.1fms ane_total=%.1fms | corr=%.6f rel_l2=%.5f max=%.4f finite=%@",
                     prepMs, msArr[0], msArr[1], msArr[2], msArr[3], msArr.reduce(0, +), corr, rel, maxDiff, "\(finite)"))
        exit((finite && corr > 0.990) ? 0 : 1)
    }

    static func cloneFP16(_ src: MLMultiArray) throws -> MLMultiArray {
        let dst = try MLMultiArray(shape: src.shape, dataType: .float16)
        let s0 = src.strides, d0 = dst.strides
        let C = src.shape[1].intValue, S = src.shape[3].intValue
        let sp = src.dataPointer.assumingMemoryBound(to: Float16.self)
        let dp = dst.dataPointer.assumingMemoryBound(to: Float16.self)
        for c in 0..<C {
            for s in 0..<S {
                dp[c * d0[1].intValue + s * d0[3].intValue] = sp[c * s0[1].intValue + s * s0[3].intValue]
            }
        }
        return dst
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
}
