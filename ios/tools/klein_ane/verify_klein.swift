import CoreML
import Foundation

/// macOS verification harness for compiled Klein ANE bundles.
/// - Checks `klein_ane_w8_prep.mlmodelc` loads with `.cpuAndGPU` (`functionName = nil`).
/// - Audits `MLComputePlan` for ALL 4 ANE chunks (`p0..p3`) across BOTH `t2i` and `edit`.
/// Usage: verify_klein <compiled_dir>
@main struct VerifyKlein {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count >= 2 else {
            print("Usage: verify_klein <compiled_dir>")
            exit(2)
        }
        let dir = URL(fileURLWithPath: args[1])
        let fm = FileManager.default
        var totalNonANE = 0
        var failures = 0

        // Check single-function prep bundle on cpuAndGPU
        let prepURL = dir.appendingPathComponent("klein_ane_w8_prep.mlmodelc")
        print("=== klein_ane_w8_prep.mlmodelc ===")
        do {
            let cfg = MLModelConfiguration()
            cfg.computeUnits = .cpuAndGPU
            let t0 = DispatchTime.now().uptimeNanoseconds
            let m = try MLModel(contentsOf: prepURL, configuration: cfg)
            let loadMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
            let ins = m.modelDescription.inputDescriptionsByName.keys.sorted().joined(separator: ",")
            let outs = m.modelDescription.outputDescriptionsByName.keys.sorted().joined(separator: ",")
            print(String(format: "  [main/cpuAndGPU] LOAD OK (%.1f ms) in=[%@] out=[%@]", loadMs, ins, outs))
        } catch {
            print("  [main/cpuAndGPU] FAIL: \(error)")
            failures += 1
        }

        let bundles = [
            "klein_ane_w8_p0.mlmodelc",
            "klein_ane_w8_p1.mlmodelc",
            "klein_ane_w8_p2.mlmodelc",
            "klein_ane_w8_p3.mlmodelc",
        ]
        let functions = ["t2i", "edit"]

        for bundle in bundles {
            let url = dir.appendingPathComponent(bundle)
            var isDir: ObjCBool = false
            guard fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue else {
                print("MISSING \(bundle)")
                failures += 1
                continue
            }
            print("=== \(bundle) ===")
            for fnName in functions {
                do {
                    let cfg = MLModelConfiguration()
                    cfg.computeUnits = .cpuAndNeuralEngine
                    cfg.functionName = fnName
                    let t0 = DispatchTime.now().uptimeNanoseconds
                    let model = try MLModel(contentsOf: url, configuration: cfg)
                    let loadMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                    let ins = model.modelDescription.inputDescriptionsByName.keys.sorted().joined(separator: ",")
                    let outs = model.modelDescription.outputDescriptionsByName.keys.sorted().joined(separator: ",")
                    print(String(format: "  [%@] LOAD OK (%.1f ms) in=[%@] out=[%@]", fnName, loadMs, ins, outs))

                    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
                    if case let .program(prog) = plan.modelStructure, let fn = prog.functions[fnName] {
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
                        print("  [\(fnName)] ComputePlan: ANE=\(ane) GPU=\(gpu) CPU=\(cpu) const/meta=\(nilDev)")
                        if !cpuOps.isEmpty { print("    CPU ops: \(cpuOps)") }
                        if !gpuOps.isEmpty { print("    GPU ops: \(gpuOps)") }
                        totalNonANE += cpu + gpu
                    } else {
                        print("  [\(fnName)] ComputePlan: could not inspect MIL program")
                        failures += 1
                    }
                } catch {
                    print("  [\(fnName)] FAIL: \(error)")
                    failures += 1
                }
            }
        }
        print("=== SUMMARY: failures=\(failures) nonANE=\(totalNonANE) ===")
        exit((failures == 0 && totalNonANE == 0) ? 0 : 1)
    }
}
