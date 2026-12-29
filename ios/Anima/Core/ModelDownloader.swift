import CryptoKit
import Darwin
import Foundation
import Observation

@MainActor
@Observable
public final class ModelDownloader {
    public static let shared = ModelDownloader()

    @Observable
    public final class TaskState: Identifiable {
        public let id: String
        public var running: Bool = true
        public var fraction: Double = 0
        public var status: String = "Starting…"
        public var failed: Bool = false

        init(id: String) { self.id = id }
    }

    public var tasks: [String: TaskState] = [:]
    public var installedVariants: [String: String] = [:]
    public var installedANE: Set<String> = []
    public var installTick: Int = 0
    public var backgroundCompletionHandler: (() -> Void)?

    public func isInstalled(_ modelId: String) -> Bool {
        installedVariants[modelId] != nil
    }

    public func isANEInstalled(_ modelId: String) -> Bool {
        installedANE.contains(modelId)
    }

    public var hasAnyInstalled: Bool {
        !installedVariants.isEmpty
    }

    public var installedCount: Int {
        installedVariants.count
    }

    public func refreshInstalledSync() {
        var found: [String: String] = [:]
        var foundANE: Set<String> = []
        for m in ModelCatalog.all {
            if let v = m.installedVariant() { found[m.id] = v }
            if m.isANEInstalled() { foundANE.insert(m.id) }
        }
        installedVariants = found
        installedANE = foundANE
    }

    public func refreshInstalled() {
        Task.detached(priority: .utility) { [weak self] in
            var found: [String: String] = [:]
            var foundANE: Set<String> = []
            for m in ModelCatalog.all {
                if let v = m.installedVariant() { found[m.id] = v }
                if m.isANEInstalled() { foundANE.insert(m.id) }
            }
            await MainActor.run {
                guard let self else { return }
                if self.installedVariants != found || self.installedANE != foundANE {
                    self.installedVariants = found
                    self.installedANE = foundANE
                    self.installTick += 1
                }
            }
        }
    }

    public static var backgroundSessionIdentifier: String {
        "\(Bundle.main.bundleIdentifier ?? "app.anima.ios").downloads"
    }

    @ObservationIgnored private var activeTasks: [String: Task<Void, Never>] = [:]
    @ObservationIgnored private let delegateProxy = DownloadSessionDelegate()
    @ObservationIgnored private var _session: URLSession?
    private var session: URLSession {
        if let s = _session { return s }
        let cfg = URLSessionConfiguration.background(withIdentifier: Self.backgroundSessionIdentifier)
        cfg.isDiscretionary = false
        cfg.sessionSendsLaunchEvents = true
        cfg.waitsForConnectivity = true
        cfg.allowsExpensiveNetworkAccess = true
        let s = URLSession(configuration: cfg, delegate: delegateProxy, delegateQueue: nil)
        _session = s
        return s
    }

    private init() {
        refreshInstalledSync()
        delegateProxy.onFinishEvents = { [weak self] in
            Task { @MainActor in
                let h = self?.backgroundCompletionHandler
                self?.backgroundCompletionHandler = nil
                h?()
            }
        }
    }

    public var isAnyRunning: Bool {
        tasks.values.contains { $0.running }
    }

    public func isRunning(_ modelId: String) -> Bool {
        tasks[modelId]?.running == true
    }

    public func fetchManifest(for model: ModelInfo) async throws -> ModelManifest {
        var req = URLRequest(url: model.manifestURL)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.timeoutInterval = 25
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw NSError(domain: "AnimaDownload", code: http.statusCode,
                          userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) fetching \(model.title) manifest"])
        }
        let manifest = try JSONDecoder().decode(ModelManifest.self, from: data)
        try? data.write(to: model.ensureDirectory().appendingPathComponent("manifest.json"), options: .atomic)
        model.noteVersionIfCurrent(manifest)
        return manifest
    }

    public func fetchANEManifest(for model: ModelInfo) async throws -> ModelManifest {
        guard let addon = model.aneAddon else {
            throw NSError(domain: "AnimaDownload", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "\(model.title) has no ANE add-on"])
        }
        var req = URLRequest(url: addon.manifestURL)
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.timeoutInterval = 25
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            throw NSError(domain: "AnimaDownload", code: http.statusCode,
                          userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) fetching \(model.title) ANE manifest"])
        }
        let manifest = try JSONDecoder().decode(ModelManifest.self, from: data)
        try? data.write(to: model.ensureDirectory().appendingPathComponent("ane_manifest.json"), options: .atomic)
        model.noteANEVersionIfCurrent(manifest)
        return manifest
    }

    public func startANE(model: ModelInfo, manifest: ModelManifest, variantId: String? = nil, beforeSwap: (@Sendable () -> Void)? = nil) {
        guard let addon = model.aneAddon else { return }
        guard !isRunning(addon.id) else { return }
        let vid = variantId ?? manifest.variants.first?.id ?? "ane_w8"
        guard let variant = manifest.variant(vid) else { return }

        let state = TaskState(id: addon.id)
        tasks[addon.id] = state

        let urlSession = self.session
        let t = Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            do {
                if model.isANEInstalled() {
                    beforeSwap?()
                }
                try await self.installANE(model: model, addon: addon, manifest: manifest, variant: variant, session: urlSession)
                await MainActor.run {
                    guard let st = self.tasks[addon.id] else { return }
                    st.fraction = 1.0
                    st.status = "ANE ready."
                    st.running = false
                    st.failed = false
                    self.activeTasks[addon.id] = nil
                    self.installedANE.insert(model.id)
                    self.installTick += 1
                    self.refreshInstalled()
                }
            } catch is CancellationError {
                await MainActor.run {
                    guard let st = self.tasks[addon.id] else { return }
                    st.status = "Cancelled."
                    st.running = false
                    st.failed = true
                    self.activeTasks[addon.id] = nil
                }
            } catch {
                await MainActor.run {
                    guard let st = self.tasks[addon.id] else { return }
                    st.status = error.localizedDescription
                    st.running = false
                    st.failed = true
                    self.activeTasks[addon.id] = nil
                }
            }
        }
        activeTasks[addon.id] = t
    }

    public func start(model: ModelInfo, manifest: ModelManifest, variantId: String? = nil, beforeSwap: (@Sendable () -> Void)? = nil) {
        guard !isRunning(model.id) else { return }
        let vid = variantId ?? manifest.variants.first?.id ?? "gpu"
        guard let variant = manifest.variant(vid) else { return }

        let state = TaskState(id: model.id)
        tasks[model.id] = state

        let urlSession = self.session
        let t = Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            do {
                if model.installedVariant() != nil {
                    beforeSwap?()
                }
                try await self.install(model: model, manifest: manifest, variant: variant, session: urlSession)
                await MainActor.run {
                    guard let st = self.tasks[model.id] else { return }
                    st.fraction = 1.0
                    st.status = "Done."
                    st.running = false
                    st.failed = false
                    self.activeTasks[model.id] = nil
                    self.installedVariants[model.id] = variant.id
                    self.installTick += 1
                    self.refreshInstalled()
                }
            } catch is CancellationError {
                await MainActor.run {
                    guard let st = self.tasks[model.id] else { return }
                    st.status = "Cancelled."
                    st.running = false
                    st.failed = true
                    self.activeTasks[model.id] = nil
                }
            } catch {
                await MainActor.run {
                    guard let st = self.tasks[model.id] else { return }
                    st.status = error.localizedDescription
                    st.running = false
                    st.failed = true
                    self.activeTasks[model.id] = nil
                }
            }
        }
        activeTasks[model.id] = t
    }

    public func cancel(_ modelId: String) {
        activeTasks[modelId]?.cancel()
        delegateProxy.cancelModel(modelId)
    }

    private func install(model: ModelInfo, manifest: ModelManifest, variant: ModelVariant, session: URLSession) async throws {
        let dir = model.ensureDirectory()
        let fm = FileManager.default
        let oldVariant = try? String(contentsOf: model.variantFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        let switching = oldVariant != variant.id
        let wanted = manifest.shared + variant.files
        let shas = model.installedShas()

        let need = wanted.filter { f in
            let fileURL = dir.appendingPathComponent(f.name)
            let sz = (try? fm.attributesOfItem(atPath: fileURL.path))?[.size] as? Int64 ?? -1
            let sameSha = shas[f.name].map { $0 == f.sha256 } ?? true
            let isShared = manifest.shared.contains(f)
            return !(sz == f.size && sameSha && (!switching || isShared))
        }
        let total = need.reduce(Int64(0)) { $0 + $1.size }
        var completedBytes: Int64 = 0

        for (idx, f) in need.enumerated() {
            try Task.checkCancellation()
            let partURL = dir.appendingPathComponent(f.name + ".part")
            try fm.createDirectory(at: partURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let existingSize = (try? fm.attributesOfItem(atPath: partURL.path))?[.size] as? Int64 ?? -1
            if existingSize != f.size {
                guard let url = URL(string: manifest.base + f.path) else {
                    throw NSError(domain: "AnimaDownload", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid file URL for \(f.name)"])
                }
                let baseBytes = completedBytes
                let modelId = model.id
                let tempFile = try await delegateProxy.download(
                    session: session,
                    modelId: modelId,
                    url: url,
                    expectedBytes: f.size
                ) { [weak self] fileDone in
                    let done = baseBytes + fileDone
                    let frac = total > 0 ? Double(done) / Double(total) : 1.0
                    let msg = "Downloading \(idx + 1)/\(need.count)… \(ModelCatalog.formatGB(done)) of \(ModelCatalog.formatGB(total))"
                    Task { @MainActor in
                        self?.tasks[modelId]?.fraction = frac
                        self?.tasks[modelId]?.status = msg
                    }
                }
                try? fm.removeItem(at: partURL)
                try fm.moveItem(at: tempFile, to: partURL)
            }

            try Task.checkCancellation()
            let modelId = model.id
            let checkFrac = total > 0 ? Double(completedBytes + f.size) / Double(total) : 1.0
            let checkMsg = "Checking \(idx + 1) of \(need.count)…"
            await MainActor.run {
                self.tasks[modelId]?.fraction = checkFrac
                self.tasks[modelId]?.status = checkMsg
            }
            let gotSize = (try? fm.attributesOfItem(atPath: partURL.path))?[.size] as? Int64 ?? -1
            let digest = try Self.sha256Hex(fileURL: partURL)
            if gotSize != f.size || digest != f.sha256 {
                try? fm.removeItem(at: partURL)
                throw NSError(domain: "AnimaDownload", code: 2,
                              userInfo: [NSLocalizedDescriptionKey: "\(f.name) arrived damaged — please download again"])
            }
            completedBytes += f.size
        }

        try? fm.removeItem(at: model.variantFile)
        for f in need {
            let src = dir.appendingPathComponent(f.name + ".part")
            let dst = dir.appendingPathComponent(f.name)
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? fm.removeItem(at: dst)
            try fm.moveItem(at: src, to: dst)
        }
        let shaMap = Dictionary(uniqueKeysWithValues: wanted.map { ($0.name, $0.sha256) })
        let shaData = try JSONEncoder().encode(shaMap)
        try shaData.write(to: model.installedFile, options: .atomic)
        try "\(manifest.version)".write(to: model.versionFile, atomically: true, encoding: .utf8)
        try variant.id.write(to: model.variantFile, atomically: true, encoding: .utf8)

        let topNames = wanted.map { f in
            f.name.split(separator: "/").first.map(String.init) ?? f.name
        }
        let keep = Set(topNames)
            .union(model.aneAddon?.bundleDirs ?? [])
            .union([
                "manifest.json", "installed.json", "variant.txt", "version.txt",
                "ane_manifest.json", "ane_installed.json", "ane_variant.txt", "ane_version.txt",
            ])
        if let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) {
            for u in items where !keep.contains(u.lastPathComponent) && !u.lastPathComponent.hasSuffix(".part") {
                try? fm.removeItem(at: u)
            }
        }
    }

    private func installANE(
        model: ModelInfo,
        addon: ANEAddonInfo,
        manifest: ModelManifest,
        variant: ModelVariant,
        session: URLSession
    ) async throws {
        let dir = model.ensureDirectory()
        let fm = FileManager.default
        let oldVariant = try? String(contentsOf: model.aneVariantFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)
        let switching = oldVariant != variant.id
        let wanted = manifest.shared + variant.files
        let shas = model.installedANEShas()

        let need = wanted.filter { f in
            let fileURL = dir.appendingPathComponent(f.name)
            let sz = (try? fm.attributesOfItem(atPath: fileURL.path))?[.size] as? Int64 ?? -1
            let sameSha = shas[f.name].map { $0 == f.sha256 } ?? true
            let isShared = manifest.shared.contains(f)
            return !(sz == f.size && sameSha && (!switching || isShared))
        }
        let total = need.reduce(Int64(0)) { $0 + $1.size }
        var completedBytes: Int64 = 0

        for (idx, f) in need.enumerated() {
            try Task.checkCancellation()
            let partURL = dir.appendingPathComponent(f.name + ".part")
            try fm.createDirectory(at: partURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let existingSize = (try? fm.attributesOfItem(atPath: partURL.path))?[.size] as? Int64 ?? -1
            if existingSize != f.size {
                guard let url = URL(string: manifest.base + f.path) else {
                    throw NSError(domain: "AnimaDownload", code: 1,
                                  userInfo: [NSLocalizedDescriptionKey: "Invalid file URL for \(f.name)"])
                }
                let baseBytes = completedBytes
                let taskId = addon.id
                let tempFile = try await delegateProxy.download(
                    session: session,
                    modelId: taskId,
                    url: url,
                    expectedBytes: f.size
                ) { [weak self] fileDone in
                    let done = baseBytes + fileDone
                    let frac = total > 0 ? Double(done) / Double(total) : 1.0
                    let msg = "Downloading ANE \(idx + 1)/\(need.count)… \(ModelCatalog.formatGB(done)) of \(ModelCatalog.formatGB(total))"
                    Task { @MainActor in
                        self?.tasks[taskId]?.fraction = frac
                        self?.tasks[taskId]?.status = msg
                    }
                }
                try? fm.removeItem(at: partURL)
                try fm.moveItem(at: tempFile, to: partURL)
            }

            try Task.checkCancellation()
            let taskId = addon.id
            let checkFrac = total > 0 ? Double(completedBytes + f.size) / Double(total) : 1.0
            let checkMsg = "Checking ANE \(idx + 1) of \(need.count)…"
            await MainActor.run {
                self.tasks[taskId]?.fraction = checkFrac
                self.tasks[taskId]?.status = checkMsg
            }
            let gotSize = (try? fm.attributesOfItem(atPath: partURL.path))?[.size] as? Int64 ?? -1
            let digest = try Self.sha256Hex(fileURL: partURL)
            if gotSize != f.size || digest != f.sha256 {
                try? fm.removeItem(at: partURL)
                throw NSError(domain: "AnimaDownload", code: 2,
                              userInfo: [NSLocalizedDescriptionKey: "\(f.name) arrived damaged — please download again"])
            }
            completedBytes += f.size
        }

        try? fm.removeItem(at: model.aneVariantFile)
        for f in need {
            let src = dir.appendingPathComponent(f.name + ".part")
            let dst = dir.appendingPathComponent(f.name)
            try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? fm.removeItem(at: dst)
            try fm.moveItem(at: src, to: dst)
        }
        let shaMap = Dictionary(uniqueKeysWithValues: wanted.map { ($0.name, $0.sha256) })
        let shaData = try JSONEncoder().encode(shaMap)
        try shaData.write(to: model.aneInstalledFile, options: .atomic)
        try "\(manifest.version)".write(to: model.aneVersionFile, atomically: true, encoding: .utf8)
        try variant.id.write(to: model.aneVariantFile, atomically: true, encoding: .utf8)

        for bundleDir in addon.bundleDirs {
            Self.removePartFiles(in: dir.appendingPathComponent(bundleDir))
        }
    }

    private static func removePartFiles(in root: URL) {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(at: root, includingPropertiesForKeys: nil) else { return }
        for case let u as URL in enumerator where u.lastPathComponent.hasSuffix(".part") {
            try? fm.removeItem(at: u)
        }
    }

    private static func sha256Hex(fileURL: URL) throws -> String {
        let fd = fileURL.path.withCString { Darwin.open($0, O_RDONLY) }
        guard fd >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno),
                          userInfo: [NSLocalizedDescriptionKey: "Could not open \(fileURL.lastPathComponent) for verification"])
        }
        defer { Darwin.close(fd) }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        let bufSize = 1 << 20
        let buf = UnsafeMutableRawPointer.allocate(byteCount: bufSize, alignment: 16)
        defer { buf.deallocate() }
        var hasher = SHA256()
        while true {
            try Task.checkCancellation()
            let n = Darwin.read(fd, buf, bufSize)
            if n == 0 { break }
            if n < 0 {
                if errno == EINTR { continue }
                throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno),
                              userInfo: [NSLocalizedDescriptionKey: "Read error verifying \(fileURL.lastPathComponent)"])
            }
            hasher.update(bufferPointer: UnsafeRawBufferPointer(start: buf, count: n))
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

private final class DownloadSessionDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private struct Entry {
        let modelId: String
        let continuation: CheckedContinuation<URL, Error>
        let onBytes: @Sendable (Int64) -> Void
        var tempCopy: URL?
        var task: URLSessionDownloadTask?
    }

    private let lock = NSLock()
    private var entries: [Int: Entry] = [:]
    var onFinishEvents: (@Sendable () -> Void)?

    func download(
        session: URLSession,
        modelId: String,
        url: URL,
        expectedBytes: Int64,
        onBytes: @escaping @Sendable (Int64) -> Void
    ) async throws -> URL {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                let task = session.downloadTask(with: url)
                let tid = task.taskIdentifier
                lock.lock()
                entries[tid] = Entry(modelId: modelId, continuation: cont, onBytes: onBytes, tempCopy: nil, task: task)
                lock.unlock()
                task.resume()
            }
        } onCancel: {
            self.cancelModel(modelId)
        }
    }

    func cancelModel(_ modelId: String) {
        lock.lock()
        let hits = entries.values.filter { $0.modelId == modelId }.compactMap(\.task)
        lock.unlock()
        hits.forEach { $0.cancel() }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64,
                    totalBytesExpectedToWrite: Int64) {
        lock.lock()
        let cb = entries[downloadTask.taskIdentifier]?.onBytes
        lock.unlock()
        cb?(totalBytesWritten)
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        let fm = FileManager.default
        let staging = fm.temporaryDirectory.appendingPathComponent("anima-dl-\(UUID().uuidString).tmp")
        do {
            try? fm.removeItem(at: staging)
            try fm.moveItem(at: location, to: staging)
            lock.lock()
            entries[downloadTask.taskIdentifier]?.tempCopy = staging
            lock.unlock()
        } catch {
            lock.lock()
            let e = entries.removeValue(forKey: downloadTask.taskIdentifier)
            lock.unlock()
            e?.continuation.resume(throwing: error)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lock.lock()
        guard let e = entries.removeValue(forKey: task.taskIdentifier) else {
            lock.unlock()
            return
        }
        lock.unlock()

        if let error {
            if let tmp = e.tempCopy { try? FileManager.default.removeItem(at: tmp) }
            if (error as NSError).code == NSURLErrorCancelled {
                e.continuation.resume(throwing: CancellationError())
            } else {
                e.continuation.resume(throwing: error)
            }
            return
        }
        if let http = task.response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            if let tmp = e.tempCopy { try? FileManager.default.removeItem(at: tmp) }
            e.continuation.resume(throwing: NSError(
                domain: "AnimaDownload", code: http.statusCode,
                userInfo: [NSLocalizedDescriptionKey: "Download failed (HTTP \(http.statusCode))"]
            ))
            return
        }
        if let tmp = e.tempCopy {
            e.continuation.resume(returning: tmp)
        } else {
            e.continuation.resume(throwing: NSError(
                domain: "AnimaDownload", code: -1,
                userInfo: [NSLocalizedDescriptionKey: "Download finished without a file"]
            ))
        }
    }

    func urlSessionDidFinishEvents(forBackgroundURLSession session: URLSession) {
        onFinishEvents?()
    }
}
