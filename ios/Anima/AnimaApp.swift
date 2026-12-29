import AnimaMetal
import AVFoundation
import SwiftUI
import UIKit
import UserNotifications

@main
struct AnimaApp: App {
    @UIApplicationDelegateAdaptor(AnimaAppDelegate.self) private var appDelegate
    @Environment(\.colorScheme) private var systemScheme
    private let look = LookStore.shared

    var body: some Scene {
        WindowGroup {
            let dark = look.isDark(systemScheme: systemScheme)
            let palette = PaperColors.palette(style: look.style, dark: dark)
            AppRootView()
                .environment(\.paper, palette)
                .preferredColorScheme(look.preferredColorScheme)
                .task {
                    ForegroundMonitor.shared.syncInitialState()
                    UIApplication.shared.isIdleTimerDisabled = false
                    QueueRunner.shared.kick()
                    if ReleaseVerifier.shouldRun {
                        await ReleaseVerifier.runAll()
                    } else if ModelBenchmarkRunner.shouldRun {
                        await ModelBenchmarkRunner.runAll()
                    }
                }
        }
    }
}

final class AnimaAppDelegate: NSObject, UIApplicationDelegate, UNUserNotificationCenterDelegate {
    func application(
        _ application: UIApplication,
        didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]? = nil
    ) -> Bool {
        let center = UNUserNotificationCenter.current()
        center.delegate = self
        center.requestAuthorization(options: [.alert, .sound, .badge]) { _, _ in }
        return true
    }

    func application(
        _ application: UIApplication,
        handleEventsForBackgroundURLSession identifier: String,
        completionHandler: @escaping () -> Void
    ) {
        if identifier == ModelDownloader.backgroundSessionIdentifier {
            ModelDownloader.shared.backgroundCompletionHandler = completionHandler
        } else {
            completionHandler()
        }
    }

    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        completionHandler([.banner, .sound])
    }

    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse,
        withCompletionHandler completionHandler: @escaping () -> Void
    ) {
        if let entryId = response.notification.request.content.userInfo["entryId"] as? String {
            Task { @MainActor in
                NotificationCenter.default.post(name: .animaOpenGalleryEntry, object: entryId)
            }
        }
        completionHandler()
    }
}

/// Automated real-device Release verification harness (`ANIMA_RELEASE_VERIFY=1`).
/// Exercises every end-to-end subsystem and writes `Documents/release_verify.log` + PNGs.
enum ReleaseVerifier {
    static var shouldRun: Bool {
        ProcessInfo.processInfo.environment["ANIMA_RELEASE_VERIFY"] == "1"
            || CommandLine.arguments.contains("--release-verify")
    }

    private static var logURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("release_verify.log")
    }

    private static func log(_ line: String) {
        let stamped = "\(line)\n"
        print("[VERIFY] \(line)")
        guard let data = stamped.data(using: .utf8) else { return }
        if FileManager.default.fileExists(atPath: logURL.path),
           let fh = try? FileHandle(forWritingTo: logURL) {
            fh.seekToEndOfFile()
            fh.write(data)
            try? fh.close()
        } else {
            try? data.write(to: logURL, options: .atomic)
        }
    }

    private static func deviceMeta() async -> (model: String, os: String, battery: Int, state: Int) {
        await MainActor.run {
            UIDevice.current.isBatteryMonitoringEnabled = true
            return (
                UIDevice.current.model,
                UIDevice.current.systemVersion,
                Int(UIDevice.current.batteryLevel * 100),
                UIDevice.current.batteryState.rawValue
            )
        }
    }

    static func runAll() async {
        try? FileManager.default.removeItem(at: logURL)
        await ForegroundMonitor.shared.waitUntilActive(timeoutSeconds: 10)
        let dm0 = await deviceMeta()
        log("START release_verify device=\(dm0.model) os=\(dm0.os)")
        if let info = try? AnimaEngine.probe() {
            log("GPU name=\(info.name) workingSetMB=\(info.recommendedWorkingSetBytes / (1024 * 1024)) neuralAccel=\(info.supportsNeuralAccelerators)")
        }
        if let qb = try? AnimaEngine.quickBench() {
            log(String(format: "MICRO_BENCH usedM4=%d q8=%.2fT q4=%.2fT hc=%.2fT",
                       qb.usedMetal4 ? 1 : 0, qb.q8Tflops, qb.q4Tflops, qb.hcTflops))
        } else {
            log("GPU ERROR probe failed")
        }
        log("MEM init fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) physMB=\(DeviceStats.physicalMB()) thermal=\(DeviceStats.thermalName()) battery=\(dm0.battery)% state=\(dm0.state)")

        // 1. Live HuggingFace manifest checks across all 9 base + 2 ANE repos
        var mfOK = 0
        var mfTotal = 0
        for m in ModelCatalog.all {
            mfTotal += 1
            do {
                let mf = try await ModelDownloader.shared.fetchManifest(for: m)
                let v0 = mf.variants.first
                let bytes = v0.map { mf.bytes(for: $0.id) } ?? 0
                log("MANIFEST OK \(m.id) ver=\(mf.version) variants=\(mf.variants.count) size=\(ModelCatalog.formatGB(bytes))")
                mfOK += 1
            } catch {
                log("MANIFEST FAIL \(m.id) err=\(error.localizedDescription)")
            }
            if let addon = m.aneAddon {
                mfTotal += 1
                do {
                    let amf = try await ModelDownloader.shared.fetchANEManifest(for: m)
                    let v0 = amf.variants.first
                    let bytes = v0.map { amf.bytes(for: $0.id) } ?? 0
                    log("MANIFEST OK \(addon.id) ver=\(amf.version) variants=\(amf.variants.count) size=\(ModelCatalog.formatGB(bytes))")
                    mfOK += 1
                } catch {
                    log("MANIFEST FAIL \(addon.id) err=\(error.localizedDescription)")
                }
            }
        }
        log("MANIFEST_SUMMARY \(mfOK)/\(mfTotal)")

        // 2. Real Anima 512x512 4-step draw (base)
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        if ModelCatalog.anima.installedVariant() != nil || FileManager.default.fileExists(atPath: ModelCatalog.anima.directory.appendingPathComponent("anima_q8.gguf").path) {
            await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
            let cpu0 = DeviceStats.processCPUTimeSeconds()
            let t0 = DispatchTime.now().uptimeNanoseconds
            do {
                let job = Job(
                    id: "verify_base", model: "anima",
                    prompt: "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors",
                    seed: 42, steps: 4, tier: 0, shape: 0, origin: "verify"
                )
                let res = try await ComputeGate.shared.withDrawing {
                    try await MetalDrawer.draw(job: job, cancel: CancelToken()) { step, total, label in
                        log("BASE_PROG \(step)/\(total) \(label)")
                    }
                }
                let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
                let cpuPct = (DeviceStats.processCPUTimeSeconds() - cpu0) / max(dt, 0.001) / Double(max(ProcessInfo.processInfo.activeProcessorCount, 1)) * 100.0
                if let cg = res.image, let png = UIImage(cgImage: cg).pngData() {
                    try png.write(to: docs.appendingPathComponent("verify_anima_base.png"), options: .atomic)
                    log(String(format: "ANIMA_BASE OK %dx%d ms=%lld chipMB=%llu fpMB=%d availMB=%d cpu=%.1f%% thermal=%@",
                               res.width, res.height, res.ms, AnimaEngine.lastChipBytes() / (1024 * 1024),
                               DeviceStats.footprintMB(), DeviceStats.availableMB(), cpuPct, DeviceStats.thermalName()))
                } else {
                    log("ANIMA_BASE FAIL no image")
                }
            } catch {
                log("ANIMA_BASE FAIL \(error.localizedDescription)")
            }

            // 3. Real LoRA inspect + pack + 512x512 4-step draw
            let loras = LoRAStore.forModel("anima")
            if let first = loras.first {
                do {
                    log("LORA_INFO model=\(first.model) rank=\(first.rank) used=\(first.used) skipped=\(first.skipped) file=\(first.file)")
                    let job = Job(
                        id: "verify_lora", model: "anima",
                        prompt: "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors",
                        seed: 42, steps: 4, tier: 0, shape: 0, origin: "verify",
                        loras: [LoraUse(name: first.file, strength: 0.8)]
                    )
                    let res = try await ComputeGate.shared.withDrawing {
                        try await MetalDrawer.draw(job: job, cancel: CancelToken()) { step, total, label in
                            log("LORA_PROG \(step)/\(total) \(label)")
                        }
                    }
                    if let cg = res.image, let png = UIImage(cgImage: cg).pngData() {
                        try png.write(to: docs.appendingPathComponent("verify_anima_lora.png"), options: .atomic)
                        log(String(format: "ANIMA_LORA OK %dx%d ms=%lld chipMB=%llu fpMB=%d availMB=%d thermal=%@",
                                   res.width, res.height, res.ms, AnimaEngine.lastChipBytes() / (1024 * 1024),
                                   DeviceStats.footprintMB(), DeviceStats.availableMB(), DeviceStats.thermalName()))
                    } else {
                        log("ANIMA_LORA FAIL no image")
                    }
                } catch {
                    log("ANIMA_LORA FAIL \(error.localizedDescription)")
                }
            } else {
                log("ANIMA_LORA SKIP no anima lora seeded")
            }

            // 4. Mid-draw cancel test (expect rc=6)
            do {
                let tok = CancelToken()
                let canceller = Task.detached {
                    try? await Task.sleep(for: .milliseconds(2500))
                    tok.cancel()
                }
                let job = Job(
                    id: "verify_cancel", model: "anima",
                    prompt: "1girl, solo, outdoors, blue sky",
                    seed: 99, steps: 8, tier: 0, shape: 0, origin: "verify"
                )
                _ = try await ComputeGate.shared.withDrawing {
                    try await MetalDrawer.draw(job: job, cancel: tok) { step, total, label in
                        log("CANCEL_PROG \(step)/\(total) \(label)")
                    }
                }
                canceller.cancel()
                log("CANCEL_TEST FAIL finished instead of cancelling")
            } catch let err as AnimaMetalError {
                log("CANCEL_TEST \(err.isCancelled ? "OK" : "FAIL") status=\(err.status) msg=\(err.message)")
            } catch {
                log("CANCEL_TEST FAIL other=\(error.localizedDescription)")
            }
            await MainActor.run { UIApplication.shared.isIdleTimerDisabled = false }
        } else {
            log("ANIMA_BASE SKIP model not seeded")
        }

        // 5. In-process Metal Qwen3.5-0.8B chat + draw_picture tool call + unload
        let chatURL = ModelCatalog.smallChat.directory.appendingPathComponent("Qwen3.5-0.8B-Q8_0.gguf")
        if FileManager.default.fileExists(atPath: chatURL.path) {
            do {
                try await ComputeGate.shared.withChat {
                    let tLoad = DispatchTime.now().uptimeNanoseconds
                    try AnimaChat.load(ggufPath: chatURL.path, contextSize: 4096, threads: 4, useGPU: true)
                    let loadMs = (DispatchTime.now().uptimeNanoseconds - tLoad) / 1_000_000
                    log("CHAT_LOAD OK ms=\(loadMs) fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB())")

                    let hiMsgs = #"[{"role":"user","content":"Say hello in one short sentence."}]"#
                    var hiText = ""
                    for try await ev in AnimaChat.complete(messagesJSON: hiMsgs, toolsJSON: nil, enableThinking: false, maxTokens: 64) {
                        if case .text(let s) = ev { hiText += s }
                    }
                    log("CHAT_GREET OK text=\(hiText.replacingOccurrences(of: "\n", with: " "))")

                    let sys = ChatTools.systemPrompt()
                    let reqObj: [[String: String]] = [
                        ["role": "system", "content": sys],
                        ["role": "user", "content": "Draw an anime girl under cherry blossoms with anima"],
                    ]
                    let reqJSON = String(decoding: try JSONSerialization.data(withJSONObject: reqObj), as: UTF8.self)
                    var toolCalls: [(String, String)] = []
                    var replyText = ""
                    for try await ev in AnimaChat.complete(messagesJSON: reqJSON, toolsJSON: ChatTools.drawToolJSON, enableThinking: false, temperature: 0.2, maxTokens: 256) {
                        switch ev {
                        case .text(let s): replyText += s
                        case .toolCall(let n, let a): toolCalls.append((n, a))
                        default: break
                        }
                    }
                    log("CHAT_TOOL \(toolCalls.isEmpty ? "WARN_NO_TOOL" : "OK") count=\(toolCalls.count) calls=\(toolCalls) text=\(replyText.replacingOccurrences(of: "\n", with: " "))")

                    AnimaChat.unload()
                    log("CHAT_UNLOAD OK loaded=\(AnimaChat.loadedPath() != nil) fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB())")
                }
            } catch {
                log("CHAT_TEST FAIL \(error.localizedDescription)")
            }
        } else {
            log("CHAT_TEST SKIP smallchat not seeded")
        }

        // 6. Stationary idle CPU% audit (5 s)
        AnimaEngine.reset()
        AnimaChat.unload()
        try? await Task.sleep(for: .seconds(1))
        let idleCpu0 = DeviceStats.processCPUTimeSeconds()
        let idleWall0 = DispatchTime.now().uptimeNanoseconds
        try? await Task.sleep(for: .seconds(5))
        let idleDt = Double(DispatchTime.now().uptimeNanoseconds - idleWall0) / 1e9
        let idleCpuPct = max(0.0, (DeviceStats.processCPUTimeSeconds() - idleCpu0) / max(idleDt, 0.001) / Double(max(ProcessInfo.processInfo.activeProcessorCount, 1)) * 100.0)
        let dm1 = await deviceMeta()
        let idleDisabled = await MainActor.run { UIApplication.shared.isIdleTimerDisabled }
        log(String(format: "IDLE_AUDIT dt=%.2fs cpu=%.3f%% fpMB=%d availMB=%d thermal=%@ battery=%d%% idleTimerDisabled=%@",
                   idleDt, idleCpuPct, DeviceStats.footprintMB(), DeviceStats.availableMB(),
                   DeviceStats.thermalName(), dm1.battery,
                   idleDisabled ? "true" : "false"))
        log("DONE release_verify")
    }
}

/// Automated full-model benchmark & end-to-end verification runner (`ANIMA_BENCH_MODELS=anima,klein,...`).
/// Writes detailed phase timings, memory peaks, thermals, battery, and outputs to `Documents/bench_all.log`.
enum ModelBenchmarkRunner {
    static var rawModels: String {
        ProcessInfo.processInfo.environment["ANIMA_BENCH_MODELS"] ?? ""
    }

    static var shouldRun: Bool {
        !rawModels.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    static var shouldCleanup: Bool {
        (ProcessInfo.processInfo.environment["ANIMA_BENCH_CLEANUP"] ?? "1") != "0"
    }

    private static var docsURL: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
    }

    private static var logURL: URL {
        docsURL.appendingPathComponent("bench_all.log")
    }

    private static var source768URL: URL {
        QueueStore.directory.appendingPathComponent("bench_src_768.png")
    }

    private static func log(_ line: String) {
        let stamped = "\(line)\n"
        print("[BENCH] \(line)")
        guard let data = stamped.data(using: .utf8) else { return }
        if FileManager.default.fileExists(atPath: logURL.path),
           let fh = try? FileHandle(forWritingTo: logURL) {
            fh.seekToEndOfFile()
            fh.write(data)
            try? fh.close()
        } else {
            try? data.write(to: logURL, options: .atomic)
        }
    }

    private static func deviceMeta() async -> (model: String, os: String, battery: Int, state: Int) {
        await MainActor.run {
            UIDevice.current.isBatteryMonitoringEnabled = true
            return (
                UIDevice.current.model,
                UIDevice.current.systemVersion,
                Int(UIDevice.current.batteryLevel * 100),
                UIDevice.current.batteryState.rawValue
            )
        }
    }

    private final class PhaseTracker: @unchecked Sendable {
        private let lock = NSLock()
        private let tStart: UInt64
        private var tDitStart: UInt64?
        private var tDecodeStart: UInt64?
        private var stepTimesMs: [Double] = []
        private var tLastStep: UInt64?
        private var peakFpMB: Int = 0
        private var minAvailMB: Int = Int.max

        init() {
            let now = DispatchTime.now().uptimeNanoseconds
            self.tStart = now
            self.peakFpMB = DeviceStats.footprintMB()
            self.minAvailMB = DeviceStats.availableMB()
        }

        func sampleMemory() {
            let fp = DeviceStats.footprintMB()
            let av = DeviceStats.availableMB()
            lock.lock()
            if fp > peakFpMB { peakFpMB = fp }
            if av < minAvailMB { minAvailMB = av }
            lock.unlock()
        }

        func onProgress(step: Int, total: Int, label: String) {
            let now = DispatchTime.now().uptimeNanoseconds
            sampleMemory()
            lock.lock()
            if label == "Drawing…" {
                if tDitStart == nil {
                    tDitStart = now
                    tLastStep = now
                }
            } else if label.hasPrefix("step ") {
                if tDitStart == nil { tDitStart = now }
                if let prev = tLastStep {
                    stepTimesMs.append(Double(now - prev) / 1e6)
                }
                tLastStep = now
            } else if label.hasPrefix("Decoding") || label.hasPrefix("Encoding MP4") {
                if tDecodeStart == nil { tDecodeStart = now }
            }
            lock.unlock()
            log("  PROG \(step)/\(total) \(label) fpMB=\(DeviceStats.footprintMB())")
        }

        func summary() -> (readerEncMs: Int64, ditMs: Int64, ditAvgMs: Double, decodeMs: Int64, totalMs: Int64, peakFpMB: Int, minAvailMB: Int, stepsLogged: Int) {
            let now = DispatchTime.now().uptimeNanoseconds
            lock.lock()
            defer { lock.unlock() }
            let totalMs = Int64((now - tStart) / 1_000_000)
            let ditStart = tDitStart ?? now
            let decStart = tDecodeStart ?? now
            let readerEncMs = Int64((ditStart - tStart) / 1_000_000)
            let ditMs = Int64((max(decStart, ditStart) - ditStart) / 1_000_000)
            let decodeMs = Int64((max(now, decStart) - decStart) / 1_000_000)
            let avg = stepTimesMs.isEmpty ? 0.0 : (stepTimesMs.reduce(0, +) / Double(stepTimesMs.count))
            return (readerEncMs, ditMs, avg, decodeMs, totalMs, peakFpMB, minAvailMB == Int.max ? DeviceStats.availableMB() : minAvailMB, stepTimesMs.count)
        }
    }

    private static func ensureInstalled(_ model: ModelInfo) async -> Bool {
        if model.installedVariant() != nil {
            log("DOWNLOAD SKIP \(model.id) already installed")
            return true
        }
        let freeGB = ModelCatalog.formatGB(ModelCatalog.availableStorageBytes())
        if let localBase = ProcessInfo.processInfo.environment["ANIMA_BENCH_LOCAL_URL"], !localBase.isEmpty {
            let ok = await pullFromLocalServer(model: model, baseURL: localBase.trimmingCharacters(in: CharacterSet(charactersIn: "/")))
            if ok { return true }
            if ProcessInfo.processInfo.environment["ANIMA_BENCH_LOCAL_ONLY"] == "1" {
                return false
            }
        }
        log("DOWNLOAD START \(model.id) free=\(freeGB)")
        do {
            let mf = try await ModelDownloader.shared.fetchManifest(for: model)
            let vid = mf.variants.first?.id ?? "gpu"
            let expectedBytes = mf.bytes(for: vid)
            let t0 = DispatchTime.now().uptimeNanoseconds
            await MainActor.run {
                ModelDownloader.shared.start(model: model, manifest: mf, variantId: vid)
            }
            var lastLog = t0
            while true {
                try? await Task.sleep(for: .seconds(2))
                let (running, failed, frac, status) = await MainActor.run { () -> (Bool, Bool, Double, String) in
                    let st = ModelDownloader.shared.tasks[model.id]
                    return (st?.running ?? false, st?.failed ?? false, st?.fraction ?? 0, st?.status ?? "")
                }
                let now = DispatchTime.now().uptimeNanoseconds
                if !running {
                    let secs = max(Double(now - t0) / 1e9, 0.001)
                    if failed {
                        log("DOWNLOAD FAIL \(model.id) status=\(status)")
                        return false
                    }
                    let mbps = (Double(expectedBytes) / 1e6) / secs
                    log(String(format: "DOWNLOAD OK %@ size=%@ time=%.1fs rate=%.1fMB/s free=%@",
                               model.id, ModelCatalog.formatGB(expectedBytes), secs, mbps,
                               ModelCatalog.formatGB(ModelCatalog.availableStorageBytes())))
                    return true
                }
                if Double(now - lastLog) / 1e9 >= 15.0 {
                    lastLog = now
                    log(String(format: "  DL %@ %.1f%% %@", model.id, frac * 100.0, status))
                }
            }
        } catch {
            log("DOWNLOAD FAIL \(model.id) err=\(error.localizedDescription)")
            return false
        }
    }

    private static func pullFromLocalServer(model: ModelInfo, baseURL: String) async -> Bool {
        guard let mfURL = URL(string: "\(baseURL)/\(model.id)/manifest.json") else {
            log("LOCAL_DL FALLBACK invalid baseURL=\(baseURL)")
            return false
        }
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 30
        cfg.timeoutIntervalForResource = 1800
        let session = URLSession(configuration: cfg)
        defer { session.finishTasksAndInvalidate() }

        let t0 = DispatchTime.now().uptimeNanoseconds
        log("LOCAL_DL START \(model.id) from \(baseURL)/\(model.id)/ free=\(ModelCatalog.formatGB(ModelCatalog.availableStorageBytes()))")
        do {
            let (mfData, mfResp) = try await session.data(from: mfURL)
            if let http = mfResp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                throw NSError(domain: "AnimaLocalDL", code: http.statusCode,
                              userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) for manifest.json"])
            }
            let manifest = try JSONDecoder().decode(ModelManifest.self, from: mfData)
            guard let variant = manifest.variants.first else {
                throw NSError(domain: "AnimaLocalDL", code: -1, userInfo: [NSLocalizedDescriptionKey: "No variants in manifest"])
            }
            let dir = model.ensureDirectory()
            let fm = FileManager.default
            let wanted = manifest.shared + variant.files
            var totalBytes: Int64 = 0
            for (idx, f) in wanted.enumerated() {
                let dst = dir.appendingPathComponent(f.name)
                let curSize = (try? fm.attributesOfItem(atPath: dst.path))?[.size] as? Int64 ?? -1
                if curSize == f.size {
                    totalBytes += f.size
                    continue
                }
                guard let fileURL = URL(string: "\(baseURL)/\(model.id)/\(f.name)") else {
                    throw NSError(domain: "AnimaLocalDL", code: -2, userInfo: [NSLocalizedDescriptionKey: "Bad URL for \(f.name)"])
                }
                let tf0 = DispatchTime.now().uptimeNanoseconds
                let (tmpURL, resp) = try await session.download(from: fileURL)
                if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
                    try? fm.removeItem(at: tmpURL)
                    throw NSError(domain: "AnimaLocalDL", code: http.statusCode,
                                  userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) for \(f.name)"])
                }
                let gotSize = (try? fm.attributesOfItem(atPath: tmpURL.path))?[.size] as? Int64 ?? -1
                if gotSize != f.size {
                    try? fm.removeItem(at: tmpURL)
                    throw NSError(domain: "AnimaLocalDL", code: -3,
                                  userInfo: [NSLocalizedDescriptionKey: "Size mismatch \(f.name): \(gotSize) != \(f.size)"])
                }
                try? fm.removeItem(at: dst)
                try fm.moveItem(at: tmpURL, to: dst)
                let fdt = max(Double(DispatchTime.now().uptimeNanoseconds - tf0) / 1e9, 0.001)
                totalBytes += f.size
                log(String(format: "  LOCAL_DL %d/%d %@ %.1f MB in %.1fs (%.1f MB/s)",
                           idx + 1, wanted.count, f.name, Double(f.size) / 1e6, fdt, Double(f.size) / 1e6 / fdt))
            }
            try mfData.write(to: model.manifestFile, options: .atomic)
            let shaData = try JSONEncoder().encode(Dictionary(uniqueKeysWithValues: wanted.map { ($0.name, $0.sha256) }))
            try shaData.write(to: model.installedFile, options: .atomic)
            try "\(manifest.version)".write(to: model.versionFile, atomically: true, encoding: .utf8)
            try variant.id.write(to: model.variantFile, atomically: true, encoding: .utf8)
            await MainActor.run { ModelDownloader.shared.refreshInstalled() }
            let secs = max(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9, 0.001)
            log(String(format: "LOCAL_DL OK %@ size=%@ time=%.1fs rate=%.1fMB/s free=%@",
                       model.id, ModelCatalog.formatGB(totalBytes), secs, Double(totalBytes) / 1e6 / secs,
                       ModelCatalog.formatGB(ModelCatalog.availableStorageBytes())))
            return true
        } catch {
            log("LOCAL_DL FALLBACK \(model.id) err=\(error.localizedDescription)")
            return false
        }
    }

    private static func ensureSource768() -> String? {
        let fm = FileManager.default
        if fm.fileExists(atPath: source768URL.path) {
            return source768URL.lastPathComponent
        }
        let saved = docsURL.appendingPathComponent("bench_anima_768_4s.png")
        if fm.fileExists(atPath: saved.path) {
            try? fm.removeItem(at: source768URL)
            try? fm.copyItem(at: saved, to: source768URL)
            return source768URL.lastPathComponent
        }
        // Fallback synthetic 768x768 scene (sky + meadow + sun) if anima was not run first
        let renderer = UIGraphicsImageRenderer(size: CGSize(width: 768, height: 768))
        let img = renderer.image { ctx in
            let cg = ctx.cgContext
            cg.setFillColor(UIColor(red: 0.45, green: 0.68, blue: 0.95, alpha: 1).cgColor)
            cg.fill(CGRect(x: 0, y: 0, width: 768, height: 480))
            cg.setFillColor(UIColor(red: 0.30, green: 0.62, blue: 0.32, alpha: 1).cgColor)
            cg.fill(CGRect(x: 0, y: 480, width: 768, height: 288))
            cg.setFillColor(UIColor(red: 1.0, green: 0.92, blue: 0.55, alpha: 1).cgColor)
            cg.fillEllipse(in: CGRect(x: 520, y: 90, width: 130, height: 130))
        }
        if let data = img.pngData() {
            try? data.write(to: source768URL, options: .atomic)
            return source768URL.lastPathComponent
        }
        return nil
    }

    private static func runDrawCase(tag: String, job: Job, outPNG: String?, copyToSource768: Bool = false) async -> MetalDrawer.DrawResult? {
        let tracker = PhaseTracker()
        let sampler = Task.detached(priority: .utility) {
            while !Task.isCancelled {
                tracker.sampleMemory()
                try? await Task.sleep(for: .milliseconds(250))
            }
        }
        defer { sampler.cancel() }

        let cpu0 = DeviceStats.processCPUTimeSeconds()
        let dm0 = await deviceMeta()
        log("CASE START \(tag) model=\(job.model) steps=\(job.steps) tier=\(job.tier) src=\(job.sourceFile ?? "none") fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) thermal=\(DeviceStats.thermalName()) bat=\(dm0.battery)%")
        do {
            let res = try await ComputeGate.shared.withDrawing {
                try await MetalDrawer.draw(job: job, cancel: CancelToken()) { step, total, label in
                    tracker.onProgress(step: step, total: total, label: label)
                }
            }
            sampler.cancel()
            let s = tracker.summary()
            let dt = max(Double(s.totalMs) / 1000.0, 0.001)
            let cpuPct = max(0.0, (DeviceStats.processCPUTimeSeconds() - cpu0) / dt / Double(max(ProcessInfo.processInfo.activeProcessorCount, 1)) * 100.0)
            let dm1 = await deviceMeta()

            if let outPNG, let cg = res.image, let png = UIImage(cgImage: cg).pngData() {
                let dst = docsURL.appendingPathComponent(outPNG)
                try png.write(to: dst, options: .atomic)
                if copyToSource768 {
                    try? FileManager.default.removeItem(at: source768URL)
                    try? png.write(to: source768URL, options: .atomic)
                }
            }
            log(String(format: "BENCH OK %@ res=%dx%d totalMs=%lld readerEncMs=%lld ditMs=%lld ditAvgMs=%.1f steps=%d decodeMs=%lld fillSec=%.2f stalls=%d peakFpMB=%d postFpMB=%d minAvailMB=%d cpu=%.1f%% thermal=%@ bat=%d%%->%d%%",
                       tag, res.width, res.height, s.totalMs, s.readerEncMs, s.ditMs, s.ditAvgMs, s.stepsLogged, s.decodeMs,
                       AnimaEngine.lastFillSeconds(), AnimaEngine.lastStalls(),
                       s.peakFpMB, DeviceStats.footprintMB(), s.minAvailMB, cpuPct, DeviceStats.thermalName(), dm0.battery, dm1.battery))
            return res
        } catch {
            sampler.cancel()
            let s = tracker.summary()
            log("BENCH FAIL \(tag) totalMs=\(s.totalMs) peakFpMB=\(s.peakFpMB) fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) thermal=\(DeviceStats.thermalName()) err=\(error.localizedDescription)")
            return nil
        }
    }

    private static func runChatCase(_ model: ModelInfo) async {
        let fileName = model.id == "ling" ? "Ling-3.0-tiny-Q4_0-npu2.gguf" : "Qwen3.5-0.8B-Q8_0.gguf"
        let url = model.directory.appendingPathComponent(fileName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            log("BENCH FAIL chat_\(model.id) missing \(fileName)")
            return
        }
        let avail = MetalDrawer.availableMemoryBytes()
        let threshold: UInt64 = model.id == "ling" ? 5_200_000_000 : 1_200_000_000
        let useGPU = avail >= threshold
        let backend = useGPU ? "Metal" : "CPU"
        let threads = Int32(min(max(ProcessInfo.processInfo.activeProcessorCount, 2), 6))
        let dm0 = await deviceMeta()
        log("CASE START chat_\(model.id) backend=\(backend) availBytes=\(avail) fpMB=\(DeviceStats.footprintMB()) thermal=\(DeviceStats.thermalName()) bat=\(dm0.battery)%")

        do {
            try await ComputeGate.shared.withChat {
                let tLoad = DispatchTime.now().uptimeNanoseconds
                try AnimaChat.load(ggufPath: url.path, contextSize: 4096, threads: threads, useGPU: useGPU)
                let loadMs = (DispatchTime.now().uptimeNanoseconds - tLoad) / 1_000_000
                let loadFp = DeviceStats.footprintMB()
                let loadAvail = DeviceStats.availableMB()
                log("CHAT_LOAD OK \(model.id) backend=\(backend) loadMs=\(loadMs) fpMB=\(loadFp) availMB=\(loadAvail)")

                let storyMsgs = #"[{"role":"user","content":"Write a short, vivid paragraph about a lantern-lit alley in the rain."}]"#
                let tGen = DispatchTime.now().uptimeNanoseconds
                var tFirst: UInt64?
                var chunks = 0
                var text = ""
                for try await ev in AnimaChat.complete(messagesJSON: storyMsgs, toolsJSON: nil, enableThinking: false, temperature: 0.2, maxTokens: 128) {
                    switch ev {
                    case .text(let s):
                        if tFirst == nil { tFirst = DispatchTime.now().uptimeNanoseconds }
                        chunks += 1
                        text += s
                    case .thinking:
                        if tFirst == nil { tFirst = DispatchTime.now().uptimeNanoseconds }
                        chunks += 1
                    default:
                        break
                    }
                }
                let tEnd = DispatchTime.now().uptimeNanoseconds
                let ttftMs = tFirst.map { Int64(($0 - tGen) / 1_000_000) } ?? -1
                let genMs = Int64((tEnd - tGen) / 1_000_000)
                let decodeMs = max(Double(tEnd - (tFirst ?? tGen)) / 1e9, 0.001)
                let chunksPerSec = Double(max(chunks - 1, 0)) / decodeMs
                let preview = text.replacingOccurrences(of: "\n", with: " ").prefix(120)
                log(String(format: "CHAT_GEN OK %@ backend=%@ ttftMs=%lld genMs=%lld chunks=%d chars=%d rate=%.2f/s peakFpMB=%d thermal=%@ preview=%@",
                           model.id, backend, ttftMs, genMs, chunks, text.count, chunksPerSec, DeviceStats.footprintMB(), DeviceStats.thermalName(), String(preview)))

                let reqObj: [[String: String]] = [
                    ["role": "system", "content": ChatTools.systemPrompt()],
                    ["role": "user", "content": "Draw an anime girl under cherry blossoms with anima"],
                ]
                let reqJSON = String(decoding: try JSONSerialization.data(withJSONObject: reqObj), as: UTF8.self)
                var toolCalls: [(String, String)] = []
                var reply = ""
                for try await ev in AnimaChat.complete(messagesJSON: reqJSON, toolsJSON: ChatTools.drawToolJSON, enableThinking: false, temperature: 0.2, maxTokens: 256) {
                    switch ev {
                    case .text(let s): reply += s
                    case .toolCall(let n, let a): toolCalls.append((n, a))
                    default: break
                    }
                }
                log("CHAT_TOOL \(toolCalls.isEmpty ? "WARN_NO_TOOL" : "OK") \(model.id) count=\(toolCalls.count) calls=\(toolCalls) text=\(reply.replacingOccurrences(of: "\n", with: " ").prefix(100))")

                AnimaChat.unload()
                log("CHAT_UNLOAD OK \(model.id) loaded=\(AnimaChat.loadedPath() != nil) fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB())")
            }
        } catch {
            AnimaChat.unload()
            log("BENCH FAIL chat_\(model.id) backend=\(backend) fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) err=\(error.localizedDescription)")
        }
    }

    private static func exportWanKeyframes(mp4URL: URL) async {
        let asset = AVURLAsset(url: mp4URL)
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero
        let frames: [(Int, String)] = [(0, "bench_wan_f0.png"), (24, "bench_wan_f24.png"), (48, "bench_wan_f48.png")]
        for (idx, name) in frames {
            let t = CMTime(value: CMTimeValue(idx), timescale: 16)
            do {
                let (cg, _) = try await gen.image(at: t)
                if let png = UIImage(cgImage: cg).pngData() {
                    try png.write(to: docsURL.appendingPathComponent(name), options: .atomic)
                    log("WAN_FRAME OK \(name) \(cg.width)x\(cg.height)")
                }
            } catch {
                log("WAN_FRAME FAIL \(name) err=\(error.localizedDescription)")
            }
        }
        if let dur = try? await asset.load(.duration) {
            let sz = (try? FileManager.default.attributesOfItem(atPath: mp4URL.path))?[.size] as? Int64 ?? 0
            log(String(format: "WAN_MP4 OK bytes=%lld duration=%.2fs", sz, CMTimeGetSeconds(dur)))
        }
    }

    static func runAll() async {
        try? FileManager.default.removeItem(at: logURL)
        await ForegroundMonitor.shared.waitUntilActive(timeoutSeconds: 10)
        await MainActor.run { UIApplication.shared.isIdleTimerDisabled = true }
        defer {
            Task { @MainActor in UIApplication.shared.isIdleTimerDisabled = false }
        }

        let ids = rawModels.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        let dm0 = await deviceMeta()
        log("START bench_all models=\(ids.joined(separator: ",")) cleanup=\(shouldCleanup) device=\(dm0.model) os=\(dm0.os)")
        if let info = try? AnimaEngine.probe() {
            log("GPU name=\(info.name) workingSetMB=\(info.recommendedWorkingSetBytes / (1024 * 1024)) neuralAccel=\(info.supportsNeuralAccelerators)")
        }
        if let qb = try? AnimaEngine.quickBench() {
            log(String(format: "MICRO_BENCH usedM4=%d q8=%.2fT q4=%.2fT hc=%.2fT",
                       qb.usedMetal4 ? 1 : 0, qb.q8Tflops, qb.q4Tflops, qb.hcTflops))
        }
        log("MEM init fpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) physMB=\(DeviceStats.physicalMB()) free=\(ModelCatalog.formatGB(ModelCatalog.availableStorageBytes())) thermal=\(DeviceStats.thermalName()) bat=\(dm0.battery)%")

        for id in ids {
            if id == "anima_ane_hf" {
                guard let animaModel = ModelCatalog.byId("anima"),
                      let addon = animaModel.aneAddon,
                      await ensureInstalled(animaModel) else {
                    log("MODEL SKIP anima_ane_hf (anima not installed)")
                    continue
                }
                do {
                    let aneMf = try await ModelDownloader.shared.fetchANEManifest(for: animaModel)
                    let v0 = aneMf.variants.first
                    let bytes = v0.map { aneMf.bytes(for: $0.id) } ?? 0
                    log("ANE_MANIFEST OK \(addon.id) ver=\(aneMf.version) files=\(v0?.files.count ?? 0) size=\(ModelCatalog.formatGB(bytes))")
                    if let kleinModel = ModelCatalog.byId("klein") {
                        let kMf = try await ModelDownloader.shared.fetchANEManifest(for: kleinModel)
                        let kv0 = kMf.variants.first
                        let kbytes = kv0.map { kMf.bytes(for: $0.id) } ?? 0
                        log("ANE_MANIFEST OK klein_ane ver=\(kMf.version) files=\(kv0?.files.count ?? 0) size=\(ModelCatalog.formatGB(kbytes))")
                    }
                    animaModel.deleteANEFiles()
                    await MainActor.run { ModelDownloader.shared.refreshInstalledSync() }
                    let tDl0 = DispatchTime.now().uptimeNanoseconds
                    await MainActor.run { ModelDownloader.shared.startANE(model: animaModel, manifest: aneMf) }
                    var lastStatus = ""
                    while await MainActor.run(body: { ModelDownloader.shared.isRunning(addon.id) }) {
                        let st = await MainActor.run { ModelDownloader.shared.tasks[addon.id]?.status ?? "" }
                        if st != lastStatus {
                            log("  ANE_DL \(st)")
                            lastStatus = st
                        }
                        try? await Task.sleep(for: .milliseconds(500))
                    }
                    let failed = await MainActor.run { ModelDownloader.shared.tasks[addon.id]?.failed ?? false }
                    let finalStatus = await MainActor.run { ModelDownloader.shared.tasks[addon.id]?.status ?? "" }
                    let dtDl = Double(DispatchTime.now().uptimeNanoseconds - tDl0) / 1e9
                    let hasW8 = AnimaANEDrawer.hasModels(in: animaModel.directory) == "w8"
                    let isInst = animaModel.isANEInstalled()
                    log(String(format: "ANE_DL_RESULT failed=%@ hasW8=%@ isANEInstalled=%@ time=%.1fs status=%@",
                               failed ? "true" : "false", hasW8 ? "true" : "false", isInst ? "true" : "false", dtDl, finalStatus))
                    if !failed && hasW8 && isInst {
                        unsetenv("ANIMA_FORCE_GPU")
                        setenv("ANIMA_ANE_VARIANT", "w8", 1)
                        _ = await runDrawCase(
                            tag: "anima_ane_hf_512_4s",
                            job: Job(id: "b_ane_hf_512_4", model: "anima",
                                     prompt: "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors",
                                     seed: 42, steps: 4, tier: 0, shape: 0, origin: "bench"),
                            outPNG: "bench_anima_ane_hf_512_4s.png"
                        )
                        unsetenv("ANIMA_ANE_VARIANT")
                    }
                } catch {
                    log("ANE_HF FAIL err=\(error.localizedDescription)")
                }
                AnimaEngine.reset()
                continue
            }
            if id == "anima_ane" {
                guard let animaModel = ModelCatalog.byId("anima"), await ensureInstalled(animaModel) else {
                    log("MODEL SKIP anima_ane (anima not installed)")
                    continue
                }
                let prompt = "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors"
                for variant in ["w8"] {
                    guard AnimaANEDrawer.hasModels(in: animaModel.directory, variant: variant) != nil else {
                        log("ANE SKIP variant=\(variant) (missing .mlmodelc bundles)")
                        continue
                    }
                    unsetenv("ANIMA_FORCE_GPU")
                    setenv("ANIMA_ANE_VARIANT", variant, 1)
                    _ = await runDrawCase(
                        tag: "anima_ane_\(variant)_512_4s",
                        job: Job(id: "b_ane_\(variant)_512_4", model: "anima", prompt: prompt,
                                 seed: 42, steps: 4, tier: 0, shape: 0, origin: "bench"),
                        outPNG: "bench_anima_ane_\(variant)_512_4s.png"
                    )
                    _ = await runDrawCase(
                        tag: "anima_ane_\(variant)_512_8s",
                        job: Job(id: "b_ane_\(variant)_512_8", model: "anima", prompt: prompt,
                                 seed: 42, steps: 8, tier: 0, shape: 0, origin: "bench"),
                        outPNG: "bench_anima_ane_\(variant)_512_8s.png"
                    )
                    _ = await runDrawCase(
                        tag: "anima_ane_\(variant)_768_4s",
                        job: Job(id: "b_ane_\(variant)_768_4", model: "anima", prompt: prompt,
                                 seed: 42, steps: 4, tier: 1, shape: 0, origin: "bench"),
                        outPNG: "bench_anima_ane_\(variant)_768_4s.png"
                    )
                }
                unsetenv("ANIMA_ANE_VARIANT")
                setenv("ANIMA_FORCE_GPU", "1", 1)
                _ = await runDrawCase(
                    tag: "anima_gpu_m4v2_512_4s",
                    job: Job(id: "b_gpu_512_4", model: "anima", prompt: prompt,
                             seed: 42, steps: 4, tier: 0, shape: 0, origin: "bench"),
                    outPNG: "bench_anima_gpu_m4v2_512_4s.png"
                )
                _ = await runDrawCase(
                    tag: "anima_gpu_m4v2_512_8s",
                    job: Job(id: "b_gpu_512_8", model: "anima", prompt: prompt,
                             seed: 42, steps: 8, tier: 0, shape: 0, origin: "bench"),
                    outPNG: "bench_anima_gpu_m4v2_512_8s.png"
                )
                _ = await runDrawCase(
                    tag: "anima_gpu_m4v2_768_4s",
                    job: Job(id: "b_gpu_768_4", model: "anima", prompt: prompt,
                             seed: 42, steps: 4, tier: 1, shape: 0, origin: "bench"),
                    outPNG: "bench_anima_gpu_m4v2_768_4s.png",
                    copyToSource768: true
                )
                unsetenv("ANIMA_FORCE_GPU")
                AnimaEngine.reset()
                log("MODEL_DONE anima_ane postFpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) free=\(ModelCatalog.formatGB(ModelCatalog.availableStorageBytes()))")
                continue
            }
            if id == "klein_ane" {
                guard let kleinModel = ModelCatalog.byId("klein"), await ensureInstalled(kleinModel) else {
                    log("MODEL SKIP klein_ane (klein not installed)")
                    continue
                }
                await MainActor.run { ModelDownloader.shared.refreshInstalled() }
                let t2iPrompt = "a cozy coffee shop interior with plants, warm morning light, film photography"
                let editPrompt = "change the season to snowy winter with soft snowfall"
                let src = ensureSource768()
                unsetenv("KLEIN_FORCE_GPU")
                if KleinANEDrawer.hasModels(in: kleinModel.directory) {
                    _ = await runDrawCase(
                        tag: "klein_ane_w8_768_8s_t2i",
                        job: Job(id: "b_kl_ane_t2i", model: "klein", prompt: t2iPrompt,
                                 seed: 42, steps: 8, tier: 1, shape: 0, origin: "bench"),
                        outPNG: "bench_klein_ane_t2i.png"
                    )
                    if let src, ProcessInfo.processInfo.environment["KLEIN_ANE_ALLOW_EDIT"] == "1" {
                        _ = await runDrawCase(
                            tag: "klein_ane_w8_768_8s_edit",
                            job: Job(id: "b_kl_ane_ed", model: "klein", prompt: editPrompt,
                                     seed: 42, steps: 8, tier: 1, shape: 0, sourceFile: src, origin: "bench"),
                            outPNG: "bench_klein_ane_edit.png"
                        )
                    }
                } else {
                    log("KLEIN_ANE SKIP (missing .mlmodelc bundles)")
                }
                setenv("KLEIN_FORCE_GPU", "1", 1)
                _ = await runDrawCase(
                    tag: "klein_gpu_m4v2_768_8s_t2i",
                    job: Job(id: "b_kl_gpu_t2i", model: "klein", prompt: t2iPrompt,
                             seed: 42, steps: 8, tier: 1, shape: 0, origin: "bench"),
                    outPNG: "bench_klein_gpu_t2i.png"
                )
                if let src {
                    _ = await runDrawCase(
                        tag: "klein_gpu_m4v2_768_8s_edit",
                        job: Job(id: "b_kl_gpu_ed", model: "klein", prompt: editPrompt,
                                 seed: 42, steps: 8, tier: 1, shape: 0, sourceFile: src, origin: "bench"),
                        outPNG: "bench_klein_gpu_edit.png"
                    )
                }
                unsetenv("KLEIN_FORCE_GPU")
                AnimaEngine.reset()
                log("MODEL_DONE klein_ane postFpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) free=\(ModelCatalog.formatGB(ModelCatalog.availableStorageBytes()))")
                if shouldCleanup {
                    kleinModel.deleteFiles()
                    await MainActor.run { ModelDownloader.shared.refreshInstalled() }
                    log("CLEANUP klein free=\(ModelCatalog.formatGB(ModelCatalog.availableStorageBytes()))")
                }
                continue
            }
            guard let model = ModelCatalog.byId(id) else {
                log("MODEL SKIP unknown id=\(id)")
                continue
            }
            guard await ensureInstalled(model) else {
                continue
            }
            await MainActor.run { ModelDownloader.shared.refreshInstalled() }

            switch id {
            case "anima":
                _ = await runDrawCase(
                    tag: "anima_512_4s",
                    job: Job(id: "b_a512_4", model: "anima",
                             prompt: "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors",
                             seed: 42, steps: 4, tier: 0, shape: 0, origin: "bench"),
                    outPNG: "bench_anima_512_4s.png"
                )
                _ = await runDrawCase(
                    tag: "anima_512_8s",
                    job: Job(id: "b_a512_8", model: "anima",
                             prompt: "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors",
                             seed: 42, steps: 8, tier: 0, shape: 0, origin: "bench"),
                    outPNG: "bench_anima_512_8s.png"
                )
                _ = await runDrawCase(
                    tag: "anima_768_4s",
                    job: Job(id: "b_a768_4", model: "anima",
                             prompt: "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors",
                             seed: 42, steps: 4, tier: 1, shape: 0, origin: "bench"),
                    outPNG: "bench_anima_768_4s.png",
                    copyToSource768: true
                )
                if let firstLoRA = LoRAStore.forModel("anima").first {
                    _ = await runDrawCase(
                        tag: "anima_512_4s_lora",
                        job: Job(id: "b_a512_l", model: "anima",
                                 prompt: "masterpiece, best quality, safe, 1girl, solo, silver hair, smile, cherry blossoms, outdoors",
                                 seed: 42, steps: 4, tier: 0, shape: 0, origin: "bench",
                                 loras: [LoraUse(name: firstLoRA.file, strength: 0.8)]),
                        outPNG: "bench_anima_lora.png"
                    )
                }

            case "klein":
                _ = await runDrawCase(
                    tag: "klein_768_8s_t2i",
                    job: Job(id: "b_kl_t2i", model: "klein",
                             prompt: "a cozy coffee shop interior with plants, warm morning light, film photography",
                             seed: 42, steps: 8, tier: 1, shape: 0, origin: "bench"),
                    outPNG: "bench_klein_t2i.png"
                )
                if let src = ensureSource768() {
                    _ = await runDrawCase(
                        tag: "klein_768_8s_edit",
                        job: Job(id: "b_kl_ed", model: "klein",
                                 prompt: "change the season to snowy winter with soft snowfall",
                                 seed: 42, steps: 8, tier: 1, shape: 0, sourceFile: src, origin: "bench"),
                        outPNG: "bench_klein_edit.png"
                    )
                }

            case "krea":
                _ = await runDrawCase(
                    tag: "krea_768_8s",
                    job: Job(id: "b_krea", model: "krea",
                             prompt: "a red fox sitting in fresh snow, morning light, sharp wildlife photograph",
                             seed: 42, steps: 8, tier: 1, shape: 0, origin: "bench"),
                    outPNG: "bench_krea.png"
                )

            case "qwen":
                _ = await runDrawCase(
                    tag: "qwen_768_8s",
                    job: Job(id: "b_qwen", model: "qwen",
                             prompt: "A digital painting of a knight in silver armor holding a glowing blue sword in a dark forest, dramatic lighting.",
                             seed: 42, steps: 8, tier: 1, shape: 0, origin: "bench"),
                    outPNG: "bench_qwen.png"
                )

            case "fibo":
                if let src = ensureSource768() {
                    _ = await runDrawCase(
                        tag: "fibo_768_4s_edit",
                        job: Job(id: "b_fibo", model: "fibo",
                                 prompt: "Make the sky a dramatic sunset with golden clouds and warm orange lighting",
                                 seed: 42, steps: 4, tier: 1, shape: 0, sourceFile: src, origin: "bench"),
                        outPNG: "bench_fibo.png"
                    )
                }

            case "moss":
                _ = await runDrawCase(
                    tag: "moss_768_8s",
                    job: Job(id: "b_moss", model: "moss",
                             prompt: "A tall stone lighthouse on a rocky cliff at sunset, waves crashing below, warm golden light.",
                             seed: 42, steps: 8, tier: 1, shape: 0, origin: "bench"),
                    outPNG: "bench_moss.png"
                )

            case "wan":
                if let src = ensureSource768() {
                    if let res = await runDrawCase(
                        tag: "wan_768_4s_49f",
                        job: Job(id: "b_wan", model: "wan",
                                 prompt: "She smiles gently and turns her head slowly toward the camera while cherry blossom petals drift in a light breeze.",
                                 seed: 42, steps: 4, tier: 1, shape: 0, sourceFile: src, origin: "bench"),
                        outPNG: nil
                    ), let videoURL = res.videoURL {
                        let dst = docsURL.appendingPathComponent("bench_wan.mp4")
                        try? FileManager.default.removeItem(at: dst)
                        try? FileManager.default.copyItem(at: videoURL, to: dst)
                        try? FileManager.default.removeItem(at: videoURL)
                        await exportWanKeyframes(mp4URL: dst)
                    }
                }

            case "smallchat", "ling":
                await runChatCase(model)

            default:
                log("MODEL SKIP unhandled \(id)")
            }

            AnimaEngine.reset()
            AnimaChat.unload()
            log("MODEL_DONE \(id) postFpMB=\(DeviceStats.footprintMB()) availMB=\(DeviceStats.availableMB()) free=\(ModelCatalog.formatGB(ModelCatalog.availableStorageBytes()))")

            if shouldCleanup && id != "anima" && id != "smallchat" {
                model.deleteFiles()
                await MainActor.run { ModelDownloader.shared.refreshInstalled() }
                log("CLEANUP \(id) free=\(ModelCatalog.formatGB(ModelCatalog.availableStorageBytes()))")
            }
        }

        await MainActor.run { UIApplication.shared.isIdleTimerDisabled = false }
        try? await Task.sleep(for: .seconds(1))
        let idleCpu0 = DeviceStats.processCPUTimeSeconds()
        let idleWall0 = DispatchTime.now().uptimeNanoseconds
        try? await Task.sleep(for: .seconds(5))
        let idleDt = Double(DispatchTime.now().uptimeNanoseconds - idleWall0) / 1e9
        let idleCpuPct = max(0.0, (DeviceStats.processCPUTimeSeconds() - idleCpu0) / max(idleDt, 0.001) / Double(max(ProcessInfo.processInfo.activeProcessorCount, 1)) * 100.0)
        let dm1 = await deviceMeta()
        let idleDisabled = await MainActor.run { UIApplication.shared.isIdleTimerDisabled }
        log(String(format: "IDLE_AUDIT dt=%.2fs cpu=%.3f%% fpMB=%d availMB=%d thermal=%@ battery=%d%% idleTimerDisabled=%@",
                   idleDt, idleCpuPct, DeviceStats.footprintMB(), DeviceStats.availableMB(),
                   DeviceStats.thermalName(), dm1.battery, idleDisabled ? "true" : "false"))
        log("DONE bench_all")
    }
}
