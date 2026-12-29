import AnimaMetal
import CoreGraphics
import Foundation
import os
import UIKit

/// Swift equivalent of `GpuEngine.kt` + `Drawer.kt`, running all 7 GPU drawing models in-process via Metal.
public enum MetalDrawer {
    public enum StreamPreference: Int, Sendable {
        case auto = 0
        case alwaysStream = 1
        case forceResident = 2
    }

    public struct DrawResult: Sendable {
        public let image: CGImage?
        public let videoURL: URL?
        public let width: Int
        public let height: Int
        public let isVideo: Bool
        public let ms: Int64
    }

    private static let wanMean: [Float] = [
        -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
        -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
        -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
        -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
        -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
        0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
    ]
    private static let wanStd: [Float] = [
        0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
        0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
        0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
        0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
        0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
        0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
    ]

    nonisolated(unsafe) private static var qwenTokCache: [String: QwenTokenizer] = [:]
    nonisolated(unsafe) private static var t5TokCache: [String: T5Tokenizer] = [:]
    private static let tokLock = NSLock()

    public static func availableMemoryBytes() -> UInt64 {
        UInt64(os_proc_available_memory())
    }

    public static func streamPreference() -> StreamPreference {
        let raw = UserDefaults.standard.integer(forKey: "streamPreference")
        return StreamPreference(rawValue: raw) ?? .auto
    }

    public static func readerUsesGPU() -> Bool {
        if UserDefaults.standard.object(forKey: "readerUseGPU") == nil { return true }
        return UserDefaults.standard.bool(forKey: "readerUseGPU")
    }

    private static func resolveStreamMode(residentMinBytes: UInt64, alwaysStream: Bool) -> Int32 {
        switch streamPreference() {
        case .alwaysStream:
            return 1
        case .forceResident:
            return alwaysStream ? 1 : 0
        case .auto:
            if alwaysStream { return 1 }
            return availableMemoryBytes() >= residentMinBytes ? 0 : 1
        }
    }

    private static func qwenTokenizer(in dir: URL) throws -> QwenTokenizer {
        let url = dir.appendingPathComponent("qwen_tokenizer.json")
        tokLock.lock()
        if let hit = qwenTokCache[url.path] { tokLock.unlock(); return hit }
        tokLock.unlock()
        let tok = try QwenTokenizer(url: url)
        tokLock.lock()
        qwenTokCache[url.path] = tok
        tokLock.unlock()
        return tok
    }

    private static func t5Tokenizer(in dir: URL) throws -> T5Tokenizer {
        let url = dir.appendingPathComponent("t5_tokenizer.json")
        tokLock.lock()
        if let hit = t5TokCache[url.path] { tokLock.unlock(); return hit }
        tokLock.unlock()
        let tok = try T5Tokenizer(url: url)
        tokLock.lock()
        t5TokCache[url.path] = tok
        tokLock.unlock()
        return tok
    }

    private static func makeWorkDir(_ name: String) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("anima_\(name)_\(UUID().uuidString.prefix(8))", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private static func writeF32(_ url: URL, _ values: [Float]) throws {
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: url, options: .atomic)
    }

    private static func writeI32(_ url: URL, _ values: [Int32]) throws {
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: url, options: .atomic)
    }

    private static func readF32(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        let count = data.count / MemoryLayout<Float>.size
        var out = [Float](repeating: 0, count: count)
        _ = out.withUnsafeMutableBytes { dst in
            data.copyBytes(to: dst, count: count * MemoryLayout<Float>.size)
        }
        return out
    }

    private static func rgbFloatsToCGImage(_ rgb: [Float], width: Int, height: Int) throws -> CGImage {
        let count = width * height
        guard rgb.count == count * 3 else {
            throw NSError(domain: "AnimaDrawer", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Picture decoder gave \(rgb.count) floats, expected \(count * 3)"])
        }
        var rgba = [UInt8](repeating: 255, count: count * 4)
        for k in 0..<count {
            rgba[k * 4] = UInt8(min(max(rgb[3 * k], 0), 1) * 255 + 0.5)
            rgba[k * 4 + 1] = UInt8(min(max(rgb[3 * k + 1], 0), 1) * 255 + 0.5)
            rgba[k * 4 + 2] = UInt8(min(max(rgb[3 * k + 2], 0), 1) * 255 + 0.5)
            rgba[k * 4 + 3] = 255
        }
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let provider = CGDataProvider(data: Data(rgba) as CFData),
              let cg = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: colorSpace,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
              ) else {
            throw NSError(domain: "AnimaDrawer", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed creating CGImage"])
        }
        return cg
    }

    private static func loadCroppedRGB(from fileURL: URL, width: Int, height: Int) throws -> [UInt8] {
        guard let src = UIImage(contentsOfFile: fileURL.path)?.cgImage else {
            throw NSError(domain: "AnimaDrawer", code: 3, userInfo: [NSLocalizedDescriptionKey: "Could not load source picture"])
        }
        let scale = max(Double(width) / Double(src.width), Double(height) / Double(src.height))
        let cw = min(Int(Double(width) / scale), src.width)
        let ch = min(Int(Double(height) / scale), src.height)
        let rect = CGRect(x: (src.width - cw) / 2, y: (src.height - ch) / 2, width: cw, height: ch)
        guard let cropped = src.cropping(to: rect) else {
            throw NSError(domain: "AnimaDrawer", code: 4, userInfo: [NSLocalizedDescriptionKey: "Could not crop source picture"])
        }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        ) else {
            throw NSError(domain: "AnimaDrawer", code: 5, userInfo: [NSLocalizedDescriptionKey: "Could not create resize context"])
        }
        ctx.interpolationQuality = .high
        ctx.draw(cropped, in: CGRect(x: 0, y: 0, width: width, height: height))
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[3 * i] = rgba[4 * i]
            rgb[3 * i + 1] = rgba[4 * i + 1]
            rgb[3 * i + 2] = rgba[4 * i + 2]
        }
        return rgb
    }

    private static func animaSigmas(steps: Int) -> [Float] {
        let tab = (0..<1000).map { i -> Float in
            let t = Double(i + 1) / 1000.0
            return Float(3.0 * t / (1.0 + 2.0 * t))
        }
        let ss = 1000.0 / Double(steps)
        return (0...steps).map { k in k == steps ? 0 : tab[999 - Int(Double(k) * ss)] }
    }

    private static func kleinSigmas(steps: Int, seq: Int) -> [Float] {
        let mu = Sampling.kleinMu(steps: steps, seq: seq)
        return (0...steps).map { i in
            let t = 1.0 - Double(i) / Double(steps)
            if t <= 0 { return 0 }
            return Float(exp(mu) / (exp(mu) + (1.0 / t - 1.0)))
        }
    }

    private static func loadSigmasTxt(_ dir: URL, fallback: [Float]) -> [Float] {
        guard let txt = try? String(contentsOf: dir.appendingPathComponent("sigmas.txt"), encoding: .utf8) else {
            return fallback
        }
        let vals = txt.split(whereSeparator: { $0.isWhitespace }).compactMap { Float($0) }.filter { $0 > 0 && $0 <= 1 }
        return vals.isEmpty ? fallback : vals
    }

    private static func decodeFlux2(drawnFile: URL, h: Int, w: Int, wdir: URL, cancel: CancelToken) throws -> CGImage {
        let C = 128
        let z = try readF32(drawnFile)
        guard z.count == h * w * C else {
            throw NSError(domain: "AnimaDrawer", code: 6, userInfo: [NSLocalizedDescriptionKey: "Engine gave \(z.count) floats, expected \(h * w * C)"])
        }
        var lat = [Float](repeating: 0, count: z.count)
        for y in 0..<h {
            for x in 0..<w {
                for c in 0..<32 {
                    for i in 0..<2 {
                        for j in 0..<2 {
                            lat[((2 * y + i) * (2 * w) + 2 * x + j) * 32 + c] = z[((y * w + x) * 32 + c) * 4 + i * 2 + j]
                        }
                    }
                }
            }
        }
        let dec = drawnFile.deletingLastPathComponent().appendingPathComponent("dec", isDirectory: true)
        try FileManager.default.createDirectory(at: dec, withIntermediateDirectories: true)
        try writeF32(dec.appendingPathComponent("lat.f32"), lat)
        try "\(2 * h) \(2 * w)\n".write(to: dec.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)
        var cfg = AnimaRunConfig()
        cfg.loops = 0
        try AnimaEngine.run(ggufPath: wdir.appendingPathComponent("tae_f2.gguf").path, workDir: dec.path, config: cfg, shouldCancel: { cancel.isCancelled })
        let rgb = try readF32(dec.appendingPathComponent("gpu_rgb.f32"))
        return try rgbFloatsToCGImage(rgb, width: w * 16, height: h * 16)
    }

    private static func encodeFlux2(rgb: [UInt8], width: Int, height: Int, wdir: URL, work: URL, cancel: CancelToken) throws -> [Float] {
        let h = height / 16, w = width / 16, C = 128
        let enc = work.appendingPathComponent("enc", isDirectory: true)
        try FileManager.default.createDirectory(at: enc, withIntermediateDirectories: true)
        var pic = [Float](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            pic[4 * i] = Float(rgb[3 * i]) / 255.0
            pic[4 * i + 1] = Float(rgb[3 * i + 1]) / 255.0
            pic[4 * i + 2] = Float(rgb[3 * i + 2]) / 255.0
        }
        try writeF32(enc.appendingPathComponent("lat.f32"), pic)
        try "\(height) \(width)\n".write(to: enc.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)
        var cfg = AnimaRunConfig()
        cfg.loops = 0
        try AnimaEngine.run(ggufPath: wdir.appendingPathComponent("taee_f2.gguf").path, workDir: enc.path, config: cfg, shouldCancel: { cancel.isCancelled })
        let e = try readF32(enc.appendingPathComponent("gpu_rgb.f32"))
        guard e.count == 4 * h * w * 32 else {
            throw NSError(domain: "AnimaDrawer", code: 7, userInfo: [NSLocalizedDescriptionKey: "Picture encoder gave \(e.count) floats, expected \(4 * h * w * 32)"])
        }
        var ref = [Float](repeating: 0, count: h * w * C)
        for y in 0..<h {
            for x in 0..<w {
                for c in 0..<32 {
                    for i in 0..<2 {
                        for j in 0..<2 {
                            ref[((y * w + x) * 32 + c) * 4 + i * 2 + j] = e[((2 * y + i) * (2 * w) + 2 * x + j) * 32 + c]
                        }
                    }
                }
            }
        }
        return ref
    }

    private static func kleinRope(P: inout [Float], Q: inout [Float], row: Int, id: (Double, Double, Double, Double)) {
        let axes = [id.0, id.1, id.2, id.3]
        for a in 0..<4 {
            for i in 0..<16 {
                let ang = axes[a] * pow(2000.0, -(2.0 * Double(i)) / 32.0)
                let k = row * 128 + a * 16 + i
                let c = Float(cos(ang))
                let s = Float(sin(ang))
                P[k] = c; P[k + 64] = c
                Q[k] = -s; Q[k + 64] = s
            }
        }
    }

    private static func checkFiles(_ dir: URL, _ names: [String], title: String) throws {
        for n in names where !FileManager.default.fileExists(atPath: dir.appendingPathComponent(n).path) {
            throw NSError(domain: "AnimaDrawer", code: 8, userInfo: [NSLocalizedDescriptionKey: "\(title) file missing: \(n)"])
        }
    }

    public static func draw(
        job: Job,
        cancel: CancelToken,
        onProgress: @escaping @Sendable (Int, Int, String) -> Void
    ) async throws -> DrawResult {
        await ForegroundMonitor.shared.waitUntilActive()
        if cancel.isCancelled {
            throw AnimaMetalError(status: 6, message: "cancelled")
        }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let model = ModelCatalog.byId(job.model) ?? ModelCatalog.anima
        let wdir = model.directory
        let (width, height) = DrawSettings.bigModels.contains(job.model)
            ? (768, 768)
            : DrawSettings.pictureSize(tier: job.model == "klein" ? 1 : job.tier, shape: job.shape)
        let plan = DrawSettings.plan(for: job, width: width, height: height, modelDir: wdir)
        let threads = Int32(min(max(ProcessInfo.processInfo.activeProcessorCount, 2), 6))
        let srcURL = job.sourceFile.map { QueueStore.directory.appendingPathComponent($0) }

        let work = try makeWorkDir(job.model)
        defer { try? FileManager.default.removeItem(at: work) }

        let loraPath = try LoRAStore.packForDrawing(model: job.model, uses: job.loras, workDir: work)
        let seed32 = Int32(truncatingIfNeeded: job.seed & 0x7FFF_FFFF)

        switch job.model {
        case "anima":
            try checkFiles(wdir, ["anima_q8.gguf", "anima_q8.cen", "anima_reader.gguf", "anima_adapter.gguf", "tae_w21.gguf", "qwen_tokenizer.json", "t5_tokenizer.json"], title: "Anima")
            onProgress(0, plan.steps, "Reading prompt…")
            let qTok = try qwenTokenizer(in: wdir)
            let tTok = try t5Tokenizer(in: wdir)
            let toks = AnimaTokens.encode(text: job.prompt, qwen: qTok, t5: tTok)
            try writeI32(work.appendingPathComponent("qwen.i32"), toks.qwen)
            try writeI32(work.appendingPathComponent("t5.i32"), toks.t5)
            try writeF32(work.appendingPathComponent("t5w.f32"), toks.t5Weights)
            try AnimaEngine.runTextTaps(
                readerGGUF: wdir.appendingPathComponent("anima_reader.gguf").path,
                idsOrTextPath: work.appendingPathComponent("qwen.i32").path,
                outDir: work.path, threads: threads, mode: "anima",
                adapterGGUF: wdir.appendingPathComponent("anima_adapter.gguf").path,
                t5IdsPath: work.appendingPathComponent("t5.i32").path,
                t5WeightsPath: work.appendingPathComponent("t5w.f32").path,
                useGPU: readerUsesGPU()
            )
            if cancel.isCancelled { throw AnimaMetalError(status: 6, message: "cancelled") }
            let hp = height / 16, wp = width / 16
            var rng = JavaRandom(seed: job.seed)
            let lat = (0..<(16 * 4 * hp * wp)).map { _ in rng.nextGaussianFloat() }
            var x = [Float](repeating: 0, count: hp * wp * 68)
            for c in 0..<16 {
                for y in 0..<(2 * hp) {
                    for xx in 0..<(2 * wp) {
                        x[((y / 2) * wp + xx / 2) * 68 + c * 4 + (y % 2) * 2 + xx % 2] = lat[(c * 2 * hp + y) * 2 * wp + xx]
                    }
                }
            }
            try writeF32(work.appendingPathComponent("patches.f32"), x)
            let sg = DrawSettings.sigmaFloats(plan: plan, own: animaSigmas(steps: plan.steps), appendZero: true)
            try writeF32(work.appendingPathComponent("sigmas.f32"), sg)

            onProgress(0, plan.steps, "Drawing…")
            var usedANE = false
            if job.loras.isEmpty && ProcessInfo.processInfo.environment["ANIMA_FORCE_GPU"] != "1" {
                usedANE = try AnimaANEDrawer.draw(
                    modelDir: wdir,
                    workDir: work,
                    width: width,
                    height: height,
                    sampler: plan.samplerName,
                    sigmas: sg,
                    seed: job.seed,
                    onProgress: { step, total, label in onProgress(step, total, label) },
                    shouldCancel: { cancel.isCancelled }
                )
            }
            if !usedANE {
                var cfg = AnimaRunConfig()
                cfg.width = Int32(width); cfg.height = Int32(height)
                cfg.drawSteps = Int32(plan.steps)
                cfg.cenPath = wdir.appendingPathComponent("anima_q8.cen").path
                cfg.loraPath = loraPath
                cfg.sampler = plan.samplerName
                cfg.erFirst = Float(plan.erFirst)
                cfg.seed = seed32
                cfg.streamMode = resolveStreamMode(residentMinBytes: 2_600_000_000, alwaysStream: false)
                try AnimaEngine.run(
                    ggufPath: wdir.appendingPathComponent("anima_q8.gguf").path,
                    workDir: work.path, config: cfg,
                    onProgress: { p in onProgress(Int(p.stepIndex) + 1, Int(p.totalSteps), "step \(p.stepIndex + 1) of \(p.totalSteps)") },
                    shouldCancel: { cancel.isCancelled }
                )
            }
            onProgress(plan.steps, plan.steps, "Decoding picture…")
            let z = try readF32(work.appendingPathComponent("draw.f32"))
            guard z.count == hp * wp * 68 else {
                throw NSError(domain: "AnimaDrawer", code: 9, userInfo: [NSLocalizedDescriptionKey: "Unexpected latent count \(z.count)"])
            }
            var l2 = [Float](repeating: 0, count: 4 * hp * wp * 16)
            for y in 0..<(2 * hp) {
                for xx in 0..<(2 * wp) {
                    for c in 0..<16 {
                        l2[(y * 2 * wp + xx) * 16 + c] = z[((y / 2) * wp + xx / 2) * 68 + c * 4 + (y % 2) * 2 + xx % 2]
                    }
                }
            }
            let dec = work.appendingPathComponent("dec", isDirectory: true)
            try FileManager.default.createDirectory(at: dec, withIntermediateDirectories: true)
            try writeF32(dec.appendingPathComponent("lat.f32"), l2)
            try "\(2 * hp) \(2 * wp)\n".write(to: dec.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)
            var dcfg = AnimaRunConfig(); dcfg.loops = 0
            try AnimaEngine.run(ggufPath: wdir.appendingPathComponent("tae_w21.gguf").path, workDir: dec.path, config: dcfg, shouldCancel: { cancel.isCancelled })
            let rgb = try readF32(dec.appendingPathComponent("gpu_rgb.f32"))
            let img = try rgbFloatsToCGImage(rgb, width: width, height: height)
            let ms = Int64((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            return DrawResult(image: img, videoURL: nil, width: width, height: height, isVideo: false, ms: ms)

        case "klein":
            try checkFiles(wdir, ["klein_q8.gguf", "tae_f2.gguf", "taee_f2.gguf", "klein_reader.gguf", "qwen_tokenizer.json"], title: "Klein")
            onProgress(0, plan.steps, "Reading prompt…")
            let ids = KleinTokens.encode(job.prompt, qwen: try qwenTokenizer(in: wdir))
            try writeI32(work.appendingPathComponent("ids.i32"), ids)
            try AnimaEngine.runTextTaps(
                readerGGUF: wdir.appendingPathComponent("klein_reader.gguf").path,
                idsOrTextPath: work.appendingPathComponent("ids.i32").path,
                outDir: work.path, threads: threads, mode: "klein",
                useGPU: readerUsesGPU() && availableMemoryBytes() >= 4_500_000_000
            )
            let h = height / 16, w = width / 16, Li = h * w, C = 128
            var Lr = 0
            if let srcURL {
                let rgb = try loadCroppedRGB(from: srcURL, width: width, height: height)
                let ref = try encodeFlux2(rgb: rgb, width: width, height: height, wdir: wdir, work: work, cancel: cancel)
                try writeF32(work.appendingPathComponent("ref.f32"), ref)
                Lr = Li
            }
            let Ni = Li + Lr, Lt = ids.count
            let Lp = (Ni + Lt + 7) / 8 * 8 - Ni - Lt
            let N = Ni + Lt + Lp
            var P = [Float](repeating: 1, count: N * 128)
            var Q = [Float](repeating: 0, count: N * 128)
            for r in 0..<(Lr > 0 ? 2 : 1) {
                for y in 0..<h {
                    for x in 0..<w {
                        kleinRope(P: &P, Q: &Q, row: r * Li + y * w + x, id: (r == 1 ? 10.0 : 0.0, Double(y), Double(x), 0.0))
                    }
                }
            }
            for t in 0..<Lt { kleinRope(P: &P, Q: &Q, row: Ni + t, id: (0, 0, 0, Double(t))) }
            try writeF32(work.appendingPathComponent("rope_P.f32"), P)
            try writeF32(work.appendingPathComponent("rope_Q.f32"), Q)
            try writeF32(work.appendingPathComponent("sigmas.f32"), DrawSettings.sigmaFloats(plan: plan, own: kleinSigmas(steps: plan.steps, seq: Li), appendZero: true))
            var rng = JavaRandom(seed: job.seed)
            try writeF32(work.appendingPathComponent("noise.f32"), (0..<(Li * C)).map { _ in rng.nextGaussianFloat() })
            try writeF32(work.appendingPathComponent("img.f32"), [Float](repeating: 0, count: Ni * C))
            try writeF32(work.appendingPathComponent("sigma.f32"), [1.0])
            try "\(Ni) \(Lt) \(Lp) \(width) \(height)\n".write(to: work.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)

            onProgress(0, plan.steps, "Drawing…")
            var usedKleinANE = false
            if job.loras.isEmpty {
                let sg = DrawSettings.sigmaFloats(plan: plan, own: kleinSigmas(steps: plan.steps, seq: Li), appendZero: true)
                usedKleinANE = try KleinANEDrawer.draw(
                    modelDir: wdir,
                    workDir: work,
                    width: width,
                    height: height,
                    lt: Lt,
                    isEdit: Lr > 0,
                    sampler: plan.samplerName,
                    sigmas: sg,
                    seed: job.seed,
                    onProgress: { step, total, label in onProgress(step, total, label) },
                    shouldCancel: { cancel.isCancelled }
                )
            }
            if !usedKleinANE {
                var cfg = AnimaRunConfig()
                cfg.drawSteps = 1; cfg.loraPath = loraPath; cfg.sampler = plan.samplerName; cfg.erFirst = Float(plan.erFirst); cfg.seed = seed32
                cfg.streamMode = resolveStreamMode(residentMinBytes: 5_000_000_000, alwaysStream: false)
                try AnimaEngine.run(
                    ggufPath: wdir.appendingPathComponent("klein_q8.gguf").path, workDir: work.path, config: cfg,
                    onProgress: { p in onProgress(Int(p.stepIndex) + 1, Int(p.totalSteps), "step \(p.stepIndex + 1) of \(p.totalSteps)") },
                    shouldCancel: { cancel.isCancelled }
                )
            }
            onProgress(plan.steps, plan.steps, "Decoding picture…")
            let img = try decodeFlux2(drawnFile: work.appendingPathComponent("draw.f32"), h: h, w: w, wdir: wdir, cancel: cancel)
            let ms = Int64((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            return DrawResult(image: img, videoURL: nil, width: width, height: height, isVideo: false, ms: ms)

        case "krea":
            try checkFiles(wdir, ["krea_q4.gguf", "tae_w21.gguf", "krea_reader.gguf", "qwen_tokenizer.json"], title: "Krea")
            let own: [Float] = [1.0, 0.9499281, 0.8877230, 0.8083667, 0.7036315, 0.5590252, 0.3464282, 0.0031514, 0]
            let sg = DrawSettings.sigmaFloats(plan: plan, own: own, appendZero: true)
            let steps = sg.count - 1
            onProgress(0, steps, "Reading prompt…")
            let ids = KreaTokens.encode(job.prompt, qwen: try qwenTokenizer(in: wdir))
            let Lt = ids.count - KreaTokens.dropRows
            guard Lt >= 1 && ids.count <= 512 else {
                throw NSError(domain: "AnimaDrawer", code: 10, userInfo: [NSLocalizedDescriptionKey: "Prompt too long for Krea"])
            }
            try writeI32(work.appendingPathComponent("ids.i32"), ids)
            try AnimaEngine.runTextTaps(
                readerGGUF: wdir.appendingPathComponent("krea_reader.gguf").path,
                idsOrTextPath: work.appendingPathComponent("ids.i32").path,
                outDir: work.path, threads: threads, mode: "krea", dropRows: Int32(KreaTokens.dropRows),
                useGPU: readerUsesGPU() && availableMemoryBytes() >= 4_500_000_000
            )
            let lh = height / 8, lw = width / 8, Ni = (lh / 2) * (lw / 2)
            let Lp = (Ni + Lt + 7) / 8 * 8 - Ni - Lt
            var rng = JavaRandom(seed: job.seed)
            try writeF32(work.appendingPathComponent("noise.f32"), (0..<(16 * lh * lw)).map { _ in rng.nextGaussianFloat() })
            try writeF32(work.appendingPathComponent("sigmas.f32"), sg)
            try "\(Ni) \(Lt) \(Lp) \(width) \(height)\n".write(to: work.appendingPathComponent("engine.txt"), atomically: true, encoding: .utf8)

            onProgress(0, steps, "Drawing…")
            var cfg = AnimaRunConfig()
            cfg.drawSteps = 1; cfg.loraPath = loraPath; cfg.sampler = plan.samplerName; cfg.erFirst = Float(plan.erFirst); cfg.seed = seed32
            cfg.streamMode = 1
            try AnimaEngine.run(
                ggufPath: wdir.appendingPathComponent("krea_q4.gguf").path, workDir: work.path, config: cfg,
                onProgress: { p in onProgress(Int(p.stepIndex) + 1, Int(p.totalSteps), "step \(p.stepIndex + 1) of \(p.totalSteps)") },
                shouldCancel: { cancel.isCancelled }
            )
            onProgress(steps, steps, "Decoding picture…")
            let dec = work.appendingPathComponent("dec", isDirectory: true)
            try FileManager.default.createDirectory(at: dec, withIntermediateDirectories: true)
            try FileManager.default.moveItem(at: work.appendingPathComponent("draw.f32"), to: dec.appendingPathComponent("lat.f32"))
            try "\(lh) \(lw)\n".write(to: dec.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)
            var dcfg = AnimaRunConfig(); dcfg.loops = 0
            try AnimaEngine.run(ggufPath: wdir.appendingPathComponent("tae_w21.gguf").path, workDir: dec.path, config: dcfg, shouldCancel: { cancel.isCancelled })
            let img = try rgbFloatsToCGImage(try readF32(dec.appendingPathComponent("gpu_rgb.f32")), width: width, height: height)
            let ms = Int64((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            return DrawResult(image: img, videoURL: nil, width: width, height: height, isVideo: false, ms: ms)

        case "qwen":
            try checkFiles(wdir, ["qwen_q4.gguf", "tae_qwen.gguf", "qimg_reader.gguf", "qwen_tokenizer.json"], title: "Qwen-Image")
            let own: [Float] = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
            let sg = DrawSettings.sigmaFloats(plan: plan, own: own, appendZero: false)
            let steps = sg.count
            onProgress(0, steps, "Reading prompt…")
            let ids = QwenImageTokens.encode(job.prompt, edit: false, qwen: try qwenTokenizer(in: wdir))
            var s0 = -1, seen = 0
            for (i, id) in ids.enumerated() where id == 151644 {
                seen += 1
                if seen == 2 { s0 = i; break }
            }
            let nc = ids.count - max(s0, 0)
            guard s0 >= 0 && nc <= 128 else {
                throw NSError(domain: "AnimaDrawer", code: 11, userInfo: [NSLocalizedDescriptionKey: "Prompt too long for Qwen-Image (max ~120 tokens)"])
            }
            try writeI32(work.appendingPathComponent("ids.i32"), ids)
            try AnimaEngine.runTextTaps(
                readerGGUF: wdir.appendingPathComponent("qimg_reader.gguf").path,
                idsOrTextPath: work.appendingPathComponent("ids.i32").path,
                outDir: work.path, threads: threads, mode: "qimg",
                useGPU: readerUsesGPU() && availableMemoryBytes() >= 5_500_000_000
            )
            let D = 4096
            let hid = try readF32(work.appendingPathComponent("hidden.f32"))
            var ctxRows = [Float](repeating: 0, count: 128 * D)
            ctxRows.replaceSubrange(0..<(nc * D), with: hid[(s0 * D)..<((s0 + nc) * D)])
            try writeF32(work.appendingPathComponent("ctx.f32"), ctxRows)
            try? FileManager.default.removeItem(at: work.appendingPathComponent("hidden.f32"))
            let h = height / 16, w = width / 16
            var rng = JavaRandom(seed: job.seed)
            try writeF32(work.appendingPathComponent("noise.f32"), (0..<(h * w * 64)).map { _ in rng.nextGaussianFloat() })
            try writeF32(work.appendingPathComponent("sigmas.f32"), sg)
            try "\(nc) \(width) \(height)\n".write(to: work.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)

            onProgress(0, steps, "Drawing…")
            var cfg = AnimaRunConfig()
            cfg.drawSteps = 1; cfg.loraPath = loraPath; cfg.sampler = plan.samplerName; cfg.erFirst = Float(plan.erFirst); cfg.seed = seed32
            cfg.streamMode = 1
            try AnimaEngine.run(
                ggufPath: wdir.appendingPathComponent("qwen_q4.gguf").path, workDir: work.path, config: cfg,
                onProgress: { p in onProgress(Int(p.stepIndex) + 1, Int(p.totalSteps), "step \(p.stepIndex + 1) of \(p.totalSteps)") },
                shouldCancel: { cancel.isCancelled }
            )
            onProgress(steps, steps, "Decoding picture…")
            let dec = work.appendingPathComponent("dec", isDirectory: true)
            try FileManager.default.createDirectory(at: dec, withIntermediateDirectories: true)
            try FileManager.default.moveItem(at: work.appendingPathComponent("draw.f32"), to: dec.appendingPathComponent("lat.f32"))
            try "\(h) \(w)\n".write(to: dec.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)
            var dcfg = AnimaRunConfig(); dcfg.loops = 0
            try AnimaEngine.run(ggufPath: wdir.appendingPathComponent("tae_qwen.gguf").path, workDir: dec.path, config: dcfg, shouldCancel: { cancel.isCancelled })
            let img = try rgbFloatsToCGImage(try readF32(dec.appendingPathComponent("gpu_rgb.f32")), width: width, height: height)
            let ms = Int64((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            return DrawResult(image: img, videoURL: nil, width: width, height: height, isVideo: false, ms: ms)

        case "fibo":
            guard let srcURL else {
                throw NSError(domain: "AnimaDrawer", code: 12, userInfo: [NSLocalizedDescriptionKey: "Fibo only edits pictures: choose a picture first"])
            }
            try checkFiles(wdir, ["fibo_q8.gguf", "tae_f2.gguf", "taee_f2.gguf", "fibo_reader.gguf", "fibo_reader_mmproj.gguf"], title: "Fibo")
            let own = loadSigmasTxt(wdir, fallback: [1.0, 0.904531, 0.759511, 0.512844])
            let sg = DrawSettings.sigmaFloats(plan: plan, own: own, appendZero: false)
            let steps = sg.count
            onProgress(0, steps, "Reading picture & prompt…")
            let rgb = try loadCroppedRGB(from: srcURL, width: width, height: height)
            let picURL = work.appendingPathComponent("pic.rgb")
            let instrURL = work.appendingPathComponent("instr.txt")
            try Data(rgb).write(to: picURL, options: .atomic)
            try job.prompt.trimmingCharacters(in: .whitespacesAndNewlines).write(to: instrURL, atomically: true, encoding: .utf8)
            try AnimaEngine.runFiboTaps(
                readerGGUF: wdir.appendingPathComponent("fibo_reader.gguf").path,
                mmprojGGUF: wdir.appendingPathComponent("fibo_reader_mmproj.gguf").path,
                pictureRGBPath: picURL.path, width: Int32(width), height: Int32(height),
                instructionPath: instrURL.path, outDir: work.path, threads: threads,
                useGPU: readerUsesGPU() && availableMemoryBytes() >= 4_500_000_000
            )
            let ref = try encodeFlux2(rgb: rgb, width: width, height: height, wdir: wdir, work: work, cancel: cancel)
            try writeF32(work.appendingPathComponent("ref.f32"), ref)
            let h = height / 16, w = width / 16
            var rng = JavaRandom(seed: job.seed)
            try writeF32(work.appendingPathComponent("noise.f32"), (0..<(h * w * 128)).map { _ in rng.nextGaussianFloat() })
            try writeF32(work.appendingPathComponent("sigmas.f32"), sg)

            onProgress(0, steps, "Drawing…")
            var cfg = AnimaRunConfig()
            cfg.drawSteps = 1; cfg.loraPath = loraPath; cfg.sampler = plan.samplerName; cfg.erFirst = Float(plan.erFirst); cfg.seed = seed32
            cfg.streamMode = 1
            try AnimaEngine.run(
                ggufPath: wdir.appendingPathComponent("fibo_q8.gguf").path, workDir: work.path, config: cfg,
                onProgress: { p in onProgress(Int(p.stepIndex) + 1, Int(p.totalSteps), "step \(p.stepIndex + 1) of \(p.totalSteps)") },
                shouldCancel: { cancel.isCancelled }
            )
            onProgress(steps, steps, "Decoding picture…")
            let img = try decodeFlux2(drawnFile: work.appendingPathComponent("draw.f32"), h: h, w: w, wdir: wdir, cancel: cancel)
            let ms = Int64((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            return DrawResult(image: img, videoURL: nil, width: width, height: height, isVideo: false, ms: ms)

        case "moss":
            try checkFiles(wdir, ["moss_q8.gguf", "tae_f2.gguf", "moss_reader.gguf"], title: "MOSS")
            let own = loadSigmasTxt(wdir, fallback: [1.0, 0.968, 0.926, 0.871, 0.791, 0.671, 0.463, 0.024])
            let sg = DrawSettings.sigmaFloats(plan: plan, own: own, appendZero: false)
            let steps = sg.count
            onProgress(0, steps, "Reading prompt…")
            let ptxt = work.appendingPathComponent("prompt.txt")
            try "<|im_start|>user\n\(job.prompt.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n<|im_start|>assistant\n<think>\n"
                .write(to: ptxt, atomically: true, encoding: .utf8)
            try AnimaEngine.runTextTaps(
                readerGGUF: wdir.appendingPathComponent("moss_reader.gguf").path,
                idsOrTextPath: ptxt.path, outDir: work.path, threads: threads, mode: "last",
                useGPU: readerUsesGPU() && availableMemoryBytes() >= 5_500_000_000
            )
            let cond = try readF32(work.appendingPathComponent("hidden.f32"))
            let nc = cond.count / 4096
            try writeF32(work.appendingPathComponent("ctx.f32"), cond)
            try? FileManager.default.removeItem(at: work.appendingPathComponent("hidden.f32"))
            let h = height / 16, w = width / 16
            var rng = JavaRandom(seed: job.seed)
            try writeF32(work.appendingPathComponent("noise.f32"), (0..<(h * w * 128)).map { _ in rng.nextGaussianFloat() })
            try writeF32(work.appendingPathComponent("sigmas.f32"), sg)
            try "\(nc) \(width) \(height)\n".write(to: work.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)

            onProgress(0, steps, "Drawing…")
            var cfg = AnimaRunConfig()
            cfg.drawSteps = 1; cfg.loraPath = loraPath; cfg.sampler = plan.samplerName; cfg.erFirst = Float(plan.erFirst); cfg.seed = seed32
            cfg.streamMode = 1
            try AnimaEngine.run(
                ggufPath: wdir.appendingPathComponent("moss_q8.gguf").path, workDir: work.path, config: cfg,
                onProgress: { p in onProgress(Int(p.stepIndex) + 1, Int(p.totalSteps), "step \(p.stepIndex + 1) of \(p.totalSteps)") },
                shouldCancel: { cancel.isCancelled }
            )
            onProgress(steps, steps, "Decoding picture…")
            let img = try decodeFlux2(drawnFile: work.appendingPathComponent("draw.f32"), h: h, w: w, wdir: wdir, cancel: cancel)
            let ms = Int64((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            return DrawResult(image: img, videoURL: nil, width: width, height: height, isVideo: false, ms: ms)

        case "wan":
            guard let srcURL else {
                throw NSError(domain: "AnimaDrawer", code: 13, userInfo: [NSLocalizedDescriptionKey: "Wan needs a start picture to animate"])
            }
            try checkFiles(wdir, ["wan_q8.gguf", "wanenc.gguf", "tae_w22.gguf", "umt5_reader.gguf"], title: "Wan")
            let fr = 49
            let T = (fr - 1) / 4 + 1
            let hl = height / 16, wl = width / 16, Hp = hl / 2, Wp = wl / 2, L = T * Hp * Wp
            let sg = DrawSettings.sigmaFloats(plan: plan, own: [1.0, 0.9375, 0.833333, 0.625, 0], appendZero: true)
            let steps = sg.count - 1
            onProgress(0, steps, "Reading prompt…")
            let ptxt = work.appendingPathComponent("prompt.txt")
            try job.prompt.trimmingCharacters(in: .whitespacesAndNewlines).write(to: ptxt, atomically: true, encoding: .utf8)
            try AnimaEngine.runTextTaps(
                readerGGUF: wdir.appendingPathComponent("umt5_reader.gguf").path,
                idsOrTextPath: ptxt.path, outDir: work.path, threads: threads, mode: "last",
                useGPU: false
            )
            let rows = try readF32(work.appendingPathComponent("hidden.f32"))
            let D = 4096
            var ctxRows = [Float](repeating: 0, count: 512 * D)
            let copyLen = min(rows.count, 512 * D)
            ctxRows.replaceSubrange(0..<copyLen, with: rows[0..<copyLen])
            try writeF32(work.appendingPathComponent("ctx.f32"), ctxRows)
            try? FileManager.default.removeItem(at: work.appendingPathComponent("hidden.f32"))

            onProgress(0, steps, "Encoding start picture…")
            let rgb = try loadCroppedRGB(from: srcURL, width: width, height: height)
            let enc = work.appendingPathComponent("enc", isDirectory: true)
            try FileManager.default.createDirectory(at: enc, withIntermediateDirectories: true)
            let h2 = height / 2, w2 = width / 2
            var pin = [Float](repeating: 0, count: h2 * w2 * 12)
            for y in 0..<height {
                for x in 0..<width {
                    let o = (y * width + x) * 3
                    let vals = [Float(rgb[o]) / 255.0, Float(rgb[o + 1]) / 255.0, Float(rgb[o + 2]) / 255.0]
                    for ch in 0..<3 {
                        pin[((y / 2) * w2 + x / 2) * 12 + ch * 4 + (y % 2) * 2 + (x % 2)] = vals[ch] * 2.0 - 1.0
                    }
                }
            }
            try writeF32(enc.appendingPathComponent("lat.f32"), pin)
            try "\(h2) \(w2)\n".write(to: enc.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)
            var ecfg = AnimaRunConfig(); ecfg.loops = 0
            try AnimaEngine.run(ggufPath: wdir.appendingPathComponent("wanenc.gguf").path, workDir: enc.path, config: ecfg, shouldCancel: { cancel.isCancelled })
            let mu = try readF32(enc.appendingPathComponent("gpu_rgb.f32"))
            guard mu.count == hl * wl * 48 else {
                throw NSError(domain: "AnimaDrawer", code: 14, userInfo: [NSLocalizedDescriptionKey: "Wan encoder gave \(mu.count) floats"])
            }
            var first = [Float](repeating: 0, count: Hp * Wp * 192)
            for hp in 0..<Hp {
                for wp in 0..<Wp {
                    for c in 0..<48 {
                        for dy in 0..<2 {
                            for dx in 0..<2 {
                                first[(hp * Wp + wp) * 192 + c * 4 + dy * 2 + dx] =
                                    (mu[((2 * hp + dy) * wl + 2 * wp + dx) * 48 + c] - wanMean[c]) / wanStd[c]
                            }
                        }
                    }
                }
            }
            try writeF32(work.appendingPathComponent("first.f32"), first)

            var P = [Float](repeating: 0, count: L * 128)
            var Q = [Float](repeating: 0, count: L * 128)
            let dims = [44, 42, 42]
            var n = 0
            for t in 0..<T {
                for y in 0..<Hp {
                    for x in 0..<Wp {
                        var k = 0
                        let positions = [t, y, x]
                        for a in 0..<3 {
                            for i in 0..<(dims[a] / 2) {
                                let ang = Double(positions[a]) * pow(10000.0, -2.0 * Double(i) / Double(dims[a]))
                                let co = Float(cos(ang)), si = Float(sin(ang))
                                P[n * 128 + k] = co; P[n * 128 + 64 + k] = co
                                Q[n * 128 + k] = -si; Q[n * 128 + 64 + k] = si
                                k += 1
                            }
                        }
                        n += 1
                    }
                }
            }
            try writeF32(work.appendingPathComponent("rope_P.f32"), P)
            try writeF32(work.appendingPathComponent("rope_Q.f32"), Q)
            var rng = JavaRandom(seed: job.seed)
            let noise = (0..<(L * 192)).map { _ in rng.nextGaussianFloat() }
            try writeF32(work.appendingPathComponent("noise.f32"), noise)
            try writeF32(work.appendingPathComponent("img.f32"), noise)
            try writeF32(work.appendingPathComponent("sigmas.f32"), sg)
            try writeF32(work.appendingPathComponent("sigma.f32"), [1.0])
            try "\(L) 512 \(T) \(Hp) \(Wp) \(width) \(height) \(fr)\n".write(to: work.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)

            onProgress(0, steps, "Drawing…")
            var cfg = AnimaRunConfig()
            cfg.drawSteps = 1; cfg.loraPath = loraPath; cfg.sampler = plan.samplerName; cfg.erFirst = Float(plan.erFirst); cfg.seed = seed32
            cfg.streamMode = 1
            try AnimaEngine.run(
                ggufPath: wdir.appendingPathComponent("wan_q8.gguf").path, workDir: work.path, config: cfg,
                onProgress: { p in onProgress(Int(p.stepIndex) + 1, Int(p.totalSteps), "step \(p.stepIndex + 1) of \(p.totalSteps)") },
                shouldCancel: { cancel.isCancelled }
            )
            onProgress(steps, steps, "Decoding frames…")
            let z = try readF32(work.appendingPathComponent("draw.f32"))
            let dec = work.appendingPathComponent("dec", isDirectory: true)
            try FileManager.default.createDirectory(at: dec, withIntermediateDirectories: true)
            var lat = [Float](repeating: 0, count: T * hl * wl * 48)
            for t in 0..<T {
                for hp in 0..<Hp {
                    for wp in 0..<Wp {
                        for ch in 0..<48 {
                            for dy in 0..<2 {
                                for dx in 0..<2 {
                                    lat[((t * hl + 2 * hp + dy) * wl + 2 * wp + dx) * 48 + ch] =
                                        z[((t * Hp + hp) * Wp + wp) * 192 + ch * 4 + dy * 2 + dx] * wanStd[ch] + wanMean[ch]
                                }
                            }
                        }
                    }
                }
            }
            try writeF32(dec.appendingPathComponent("lat.f32"), lat)
            try "\(hl) \(wl) \(T)\n".write(to: dec.appendingPathComponent("info.txt"), atomically: true, encoding: .utf8)
            var dcfg = AnimaRunConfig(); dcfg.loops = 0
            try AnimaEngine.run(ggufPath: wdir.appendingPathComponent("tae_w22.gguf").path, workDir: dec.path, config: dcfg, shouldCancel: { cancel.isCancelled })
            onProgress(steps, steps, "Encoding MP4…")
            let outName = "anima_\(Int64(Date().timeIntervalSince1970 * 1000))_\(job.seed).mp4"
            let outURL = GalleryStore.directory.appendingPathComponent(outName)
            try await VideoExporter.exportMP4(
                rgbFloatFile: dec.appendingPathComponent("gpu_rgb.f32"),
                frameCount: fr, width: width, height: height, fps: 16, outputURL: outURL
            )
            let ms = Int64((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            return DrawResult(image: nil, videoURL: outURL, width: width, height: height, isVideo: true, ms: ms)

        default:
            throw NSError(domain: "AnimaDrawer", code: 99, userInfo: [NSLocalizedDescriptionKey: "Unknown model \(job.model)"])
        }
    }
}
