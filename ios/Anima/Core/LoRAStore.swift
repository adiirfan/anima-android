import AnimaMetal
import Foundation

public struct StoredLoRA: Codable, Sendable, Equatable, Identifiable {
    public let file: String
    public let model: String
    public var title: String
    public let rank: Int
    public let bytes: Int64
    public let date: Double
    public let used: Int
    public let skipped: Int

    public var id: String { file }

    public var detailText: String {
        "rank \(rank) · \(LoRAStore.formatSize(bytes))" +
            (skipped > 0 ? " · \(skipped) layer\(skipped == 1 ? "" : "s") left out" : "")
    }
}

public enum LoRAStore {
    public static let gpuLimitBytes: UInt64 = 1_500_000_000
    private static let lock = NSLock()
    nonisolated(unsafe) private static var indexCache: [String: StoredLoRA]?

    public static let directory: URL = {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = appSup.appendingPathComponent("Anima/loras", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        var mutable = dir
        try? mutable.setResourceValues(rv)
        return dir
    }()

    private static var indexFile: URL { directory.appendingPathComponent("index.json") }

    private static func loadIndex() -> [String: StoredLoRA] {
        if let cached = indexCache { return cached }
        let map = (try? Data(contentsOf: indexFile)).flatMap {
            try? JSONDecoder().decode([String: StoredLoRA].self, from: $0)
        } ?? [:]
        indexCache = map
        return map
    }

    private static func saveIndex(_ map: [String: StoredLoRA]) {
        indexCache = map
        if let data = try? JSONEncoder().encode(map) {
            try? data.write(to: indexFile, options: .atomic)
        }
    }

    public static func defaultTitle(_ fileName: String) -> String {
        fileName.hasSuffix(".safetensors") ? String(fileName.dropLast(12)) : fileName
    }

    public static func formatSize(_ bytes: Int64) -> String {
        if bytes >= 1_000_000_000 { return String(format: "%.1f GB", Double(bytes) / 1e9) }
        if bytes >= 1_000_000 { return "\((bytes + 500_000) / 1_000_000) MB" }
        return "\(max(1, (bytes + 500) / 1000)) KB"
    }

    public static func infos() -> [StoredLoRA] {
        lock.lock()
        defer { lock.unlock() }
        let fm = FileManager.default
        let dir = directory
        var idx = loadIndex()
        let urls = ((try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey])) ?? [])
            .filter { $0.pathExtension.lowercased() == "safetensors" }
            .sorted { $0.lastPathComponent.lowercased() < $1.lastPathComponent.lowercased() }
        var changed = false
        var out: [StoredLoRA] = []
        var alive = Set<String>()
        for u in urls {
            let name = u.lastPathComponent
            alive.insert(name)
            let rv = try? u.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
            let sz = Int64(rv?.fileSize ?? 0)
            let dt = rv?.contentModificationDate?.timeIntervalSince1970 ?? 0
            if let existing = idx[name], existing.bytes == sz, abs(existing.date - dt) < 1.0 {
                out.append(existing)
                continue
            }
            let keepTitle = idx[name]?.title
            guard let info = try? AnimaEngine.inspectLoRA(safetensorsPath: u.path) else {
                if idx.removeValue(forKey: name) != nil { changed = true }
                continue
            }
            let rec = StoredLoRA(
                file: name, model: info.model,
                title: keepTitle ?? defaultTitle(name),
                rank: info.rank, bytes: sz, date: dt,
                used: info.usedLayers, skipped: info.skippedLayers
            )
            idx[name] = rec
            out.append(rec)
            changed = true
        }
        for k in Array(idx.keys) where !alive.contains(k) {
            idx.removeValue(forKey: k)
            changed = true
        }
        if changed { saveIndex(idx) }
        return out
    }

    public static func forModel(_ modelId: String) -> [StoredLoRA] {
        infos().filter { $0.model == modelId }
    }

    public static func title(for fileName: String) -> String {
        lock.lock()
        defer { lock.unlock() }
        return loadIndex()[fileName]?.title ?? defaultTitle(fileName)
    }

    public static func fileURL(for fileName: String) -> URL? {
        guard !fileName.isEmpty, !fileName.contains("/") else { return nil }
        let u = directory.appendingPathComponent(fileName)
        return FileManager.default.fileExists(atPath: u.path) ? u : nil
    }

    private static func freeName(display: String) -> String {
        let stripped = display.hasSuffix(".safetensors") ? String(display.dropLast(12)) : display
        let cleaned = stripped.replacingOccurrences(of: "[^A-Za-z0-9._-]", with: "_", options: .regularExpression)
            .trimmingCharacters(in: CharacterSet(charactersIn: "._"))
        let base = String((cleaned.isEmpty ? "lora" : cleaned).prefix(80))
        let fm = FileManager.default
        var candidate = "\(base).safetensors"
        var n = 2
        while fm.fileExists(atPath: directory.appendingPathComponent(candidate).path) {
            candidate = "\(base)-\(n).safetensors"
            n += 1
        }
        return candidate
    }

    public static func add(from sourceURL: URL) throws -> StoredLoRA {
        let didAccess = sourceURL.startAccessingSecurityScopedResource()
        defer { if didAccess { sourceURL.stopAccessingSecurityScopedResource() } }
        let fm = FileManager.default
        lock.lock()
        let name = freeName(display: sourceURL.lastPathComponent)
        let dst = directory.appendingPathComponent(name)
        let tmp = directory.appendingPathComponent("\(name).part")
        fm.createFile(atPath: dst.path, contents: Data())
        lock.unlock()
        do {
            try? fm.removeItem(at: tmp)
            try fm.copyItem(at: sourceURL, to: tmp)
            _ = try AnimaEngine.inspectLoRA(safetensorsPath: tmp.path)
            try? fm.removeItem(at: dst)
            try fm.moveItem(at: tmp, to: dst)
        } catch {
            try? fm.removeItem(at: tmp)
            try? fm.removeItem(at: dst)
            throw error
        }
        guard let added = infos().first(where: { $0.file == name }) else {
            throw NSError(domain: "AnimaLoRA", code: 1, userInfo: [NSLocalizedDescriptionKey: "Could not register LoRA"])
        }
        return added
    }

    public static func rename(file: String, newTitle: String) {
        _ = infos()
        lock.lock()
        defer { lock.unlock() }
        var idx = loadIndex()
        guard var rec = idx[file] else { return }
        let trimmed = String(newTitle.trimmingCharacters(in: .whitespacesAndNewlines).prefix(80))
        rec.title = trimmed.isEmpty ? defaultTitle(file) : trimmed
        idx[file] = rec
        saveIndex(idx)
    }

    public static func remove(file: String) {
        if !file.isEmpty && !file.contains("/") {
            try? FileManager.default.removeItem(at: directory.appendingPathComponent(file))
        }
        lock.lock()
        defer { lock.unlock() }
        var idx = loadIndex()
        if idx.removeValue(forKey: file) != nil {
            saveIndex(idx)
        }
    }

    public static func packForDrawing(model: String, uses: [LoraUse], workDir: URL) throws -> String? {
        let active = uses.filter { $0.strength != 0 }
        guard !active.isEmpty else { return nil }
        var items: [(path: String, strength: Float)] = []
        for u in active {
            guard let url = fileURL(for: u.name) else {
                throw NSError(domain: "AnimaLoRA", code: 2,
                              userInfo: [NSLocalizedDescriptionKey: "The LoRA \"\(title(for: u.name))\" is no longer in the app"])
            }
            items.append((url.path, u.strength))
        }
        let outURL = workDir.appendingPathComponent("lora.ulora")
        _ = try AnimaEngine.packLoRAs(items: items, outputULoraPath: outURL.path, modelHint: model, gpuLimitBytes: gpuLimitBytes)
        return outURL.path
    }
}
