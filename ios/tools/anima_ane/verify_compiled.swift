import CoreML
import Foundation

/// Quick macOS verification harness for compiled Anima ANE multi-function `.mlmodelc` bundles.
/// Usage: verify_compiled <compiled_dir> [--run-s1024]
@main struct VerifyCompiled {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            print("Usage: verify_compiled <compiled_dir> [--run-s1024]")
            exit(2)
        }
        let dir = URL(fileURLWithPath: args[1])
        let runS1024 = args.contains("--run-s1024")
        let bundles = [
            "anima_ane_w8_p0.mlmodelc",
            "anima_ane_w8_p1.mlmodelc",
            "anima_ane_w4_p0.mlmodelc",
            "anima_ane_w4_p1.mlmodelc",
        ]
        let functions = ["s1024", "s1008", "s2304"]
        let fm = FileManager.default
        var failures = 0

        for bundle in bundles {
            let url = dir.appendingPathComponent(bundle)
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
                print("SKIP \(bundle) (not found)")
                continue
            }
            print("=== \(bundle) ===")
            for fnName in functions {
                autoreleasepool {
                    do {
                        let cfg = MLModelConfiguration()
                        cfg.computeUnits = .cpuAndNeuralEngine
                        cfg.functionName = fnName
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        let model = try MLModel(contentsOf: url, configuration: cfg)
                        let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                        let ins = model.modelDescription.inputDescriptionsByName.keys.sorted().joined(separator: ",")
                        let outs = model.modelDescription.outputDescriptionsByName.keys.sorted().joined(separator: ",")
                        print(String(format: "  [%@] LOAD OK (%.1f ms) in=[%@] out=[%@]", fnName, ms, ins, outs))
                    } catch {
                        print("  [\(fnName)] LOAD FAIL: \(error)")
                        failures += 1
                    }
                }
            }

            // Audit MLComputePlan on s1024 (and s2304 for p0)
            do {
                let cfg = MLModelConfiguration()
                cfg.computeUnits = .cpuAndNeuralEngine
                cfg.functionName = "s1024"
                let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
                if case let .program(prog) = plan.modelStructure, let fn = prog.functions["s1024"] {
                    var ane = 0, gpu = 0, cpu = 0, nilDev = 0
                    var cpuOps: [String: Int] = [:]
                    var gpuOps: [String: Int] = [:]
                    for op in fn.block.operations {
                        guard let dev = plan.deviceUsage(for: op)?.preferred else {
                            nilDev += 1
                            continue
                        }
                        switch dev {
                        case .neuralEngine: ane += 1
                        case .gpu: gpu += 1; gpuOps[op.operatorName, default: 0] += 1
                        case .cpu: cpu += 1; cpuOps[op.operatorName, default: 0] += 1
                        @unknown default: nilDev += 1
                        }
                    }
                    print("  [s1024] ComputePlan: ANE=\(ane) GPU=\(gpu) CPU=\(cpu) const/meta=\(nilDev)")
                    if !cpuOps.isEmpty { print("    CPU ops: \(cpuOps)") }
                    if !gpuOps.isEmpty { print("    GPU ops: \(gpuOps)") }
                }
            } catch {
                print("  [s1024] ComputePlan FAIL: \(error)")
            }

            if runS1024 {
                do {
                    let cfg = MLModelConfiguration()
                    cfg.computeUnits = .cpuAndNeuralEngine
                    cfg.functionName = "s1024"
                    let model = try MLModel(contentsOf: url, configuration: cfg)
                    let isP0 = bundle.contains("_p0.")
                    var dict: [String: MLFeatureValue] = [
                        "emb": MLFeatureValue(multiArray: try zeroFP16([1, 2048, 1, 1])),
                        "ctx": MLFeatureValue(multiArray: try zeroFP16([1, 1024, 1, 256])),
                        "P": MLFeatureValue(multiArray: try zeroFP16([1, 128, 1, 1024])),
                        "Q": MLFeatureValue(multiArray: try zeroFP16([1, 128, 1, 1024])),
                    ]
                    if isP0 {
                        dict["x"] = MLFeatureValue(multiArray: try zeroFP16([1, 68, 1, 1024]))
                    } else {
                        dict["x"] = MLFeatureValue(multiArray: try zeroFP16([1, 2048, 1, 1024]))
                        dict["lora"] = MLFeatureValue(multiArray: try zeroFP16([1, 6144, 1, 1]))
                    }
                    let input = try MLDictionaryFeatureProvider(dictionary: dict)
                    let opts = MLPredictionOptions()
                    // Warmup + 1 timed prediction
                    _ = try await model.prediction(from: input, options: opts)
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    let out = try await model.prediction(from: input, options: opts)
                    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                    let outKey = isP0 ? "x_out" : "out"
                    if let arr = out.featureValue(for: outKey)?.multiArrayValue {
                        let ptr = arr.dataPointer.assumingMemoryBound(to: Float16.self)
                        var finite = true
                        var maxAbs: Float = 0
                        for i in 0..<arr.count {
                            let v = Float(ptr[i])
                            if !v.isFinite { finite = false; break }
                            let a = abs(v)
                            if a > maxAbs { maxAbs = a }
                        }
                        print(String(format: "  [s1024] PREDICT OK (%.1f ms on M2) %@ shape=%@ finite=%@ maxAbs=%.4f",
                                     ms, outKey, "\(arr.shape)", "\(finite)", maxAbs))
                    }
                } catch {
                    print("  [s1024] PREDICT FAIL: \(error)")
                    failures += 1
                }
            }
        }
        if failures > 0 { exit(1) }
    }

    static func zeroFP16(_ shape: [Int]) throws -> MLMultiArray {
        let a = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        memset(a.dataPointer, 0, a.count * MemoryLayout<Float16>.stride)
        return a
    }
}
