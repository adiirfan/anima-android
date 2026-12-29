import Foundation

public struct ModelFileInfo: Codable, Sendable, Equatable {
    public let path: String
    public let name: String
    public let size: Int64
    public let sha256: String
}

public struct ModelVariant: Codable, Sendable, Equatable {
    public let id: String
    public let label: String
    public let about: String
    public let files: [ModelFileInfo]
}

public struct ModelManifest: Codable, Sendable, Equatable {
    public let base: String
    public let shared: [ModelFileInfo]
    public let variants: [ModelVariant]
    public let version: Int
    public let notes: String

    public init(base: String, shared: [ModelFileInfo], variants: [ModelVariant], version: Int = 1, notes: String = "") {
        self.base = base
        self.shared = shared
        self.variants = variants
        self.version = version
        self.notes = notes
    }

    enum CodingKeys: String, CodingKey {
        case base, shared, variants, version, notes
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        base = try c.decode(String.self, forKey: .base)
        shared = try c.decode([ModelFileInfo].self, forKey: .shared)
        version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 1
        notes = try c.decodeIfPresent(String.self, forKey: .notes) ?? ""
        let dict = try c.decode([String: RawVariant].self, forKey: .variants)
        variants = dict.keys.sorted().compactMap { key in
            guard let rv = dict[key] else { return nil }
            return ModelVariant(id: key, label: rv.label, about: rv.about, files: rv.files)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(base, forKey: .base)
        try c.encode(shared, forKey: .shared)
        try c.encode(version, forKey: .version)
        try c.encode(notes, forKey: .notes)
        var dict: [String: RawVariant] = [:]
        for v in variants { dict[v.id] = RawVariant(label: v.label, about: v.about, files: v.files) }
        try c.encode(dict, forKey: .variants)
    }

    private struct RawVariant: Codable {
        let label: String
        let about: String
        let files: [ModelFileInfo]
    }

    public func variant(_ id: String) -> ModelVariant? {
        variants.first { $0.id == id }
    }

    public func bytes(for variantId: String) -> Int64 {
        guard let v = variant(variantId) else { return 0 }
        return (shared + v.files).reduce(0) { $0 + $1.size }
    }
}

public struct ANEAddonInfo: Sendable, Equatable {
    public let id: String
    public let manifestURL: URL
    public let minAvailableBytes: Int64
    public let summary: String
    public let bundleDirs: [String]

    public var pageURL: URL? {
        let s = manifestURL.absoluteString
        guard let range = s.range(of: "/resolve/") else { return nil }
        return URL(string: String(s[..<range.lowerBound]))
    }
}

public struct ModelInfo: Sendable, Identifiable, Equatable {
    public let id: String
    public let title: String
    public let about: String
    public let licence: String
    public let manifestURL: URL
    public let subDir: String
    public let isChat: Bool
    public let isLoRAReady: Bool
    public let aneAddon: ANEAddonInfo?

    public init(
        id: String,
        title: String,
        about: String,
        licence: String,
        manifestURL: URL,
        subDir: String,
        isChat: Bool,
        isLoRAReady: Bool,
        aneAddon: ANEAddonInfo? = nil
    ) {
        self.id = id
        self.title = title
        self.about = about
        self.licence = licence
        self.manifestURL = manifestURL
        self.subDir = subDir
        self.isChat = isChat
        self.isLoRAReady = isLoRAReady
        self.aneAddon = aneAddon
    }

    public var pageURL: URL? {
        let s = manifestURL.absoluteString
        guard let range = s.range(of: "/resolve/") else { return nil }
        return URL(string: String(s[..<range.lowerBound]))
    }

    public var directory: URL {
        ModelCatalog.modelsRoot.appendingPathComponent(subDir, isDirectory: true)
    }

    @discardableResult
    public func ensureDirectory() -> URL {
        let dir = directory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        var mutable = dir
        try? mutable.setResourceValues(rv)
        return dir
    }

    public var manifestFile: URL { directory.appendingPathComponent("manifest.json") }
    public var variantFile: URL { directory.appendingPathComponent("variant.txt") }
    public var installedFile: URL { directory.appendingPathComponent("installed.json") }
    public var versionFile: URL { directory.appendingPathComponent("version.txt") }

    public func installedVariant() -> String? {
        guard let raw = try? String(contentsOf: variantFile, encoding: .utf8) else { return nil }
        let id = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else { return nil }
        let shas = installedShas()
        if !shas.isEmpty {
            return shas.keys.allSatisfy { FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path) } ? id : nil
        }
        guard let m = cachedManifest(), let v = m.variant(id) else { return nil }
        let files = m.shared + v.files
        let fm = FileManager.default
        let ok = files.allSatisfy { f in
            let path = directory.appendingPathComponent(f.name).path
            let attrs = try? fm.attributesOfItem(atPath: path)
            return (attrs?[.size] as? Int64) == f.size
        }
        return ok ? id : nil
    }

    public func installedVersion() -> Int {
        guard let raw = try? String(contentsOf: versionFile, encoding: .utf8),
              let v = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)) else { return 1 }
        return v
    }

    public func installedShas() -> [String: String] {
        guard let data = try? Data(contentsOf: installedFile),
              let map = try? JSONDecoder().decode([String: String].self, from: data) else { return [:] }
        return map
    }

    public func cachedManifest() -> ModelManifest? {
        guard let data = try? Data(contentsOf: manifestFile) else { return nil }
        return try? JSONDecoder().decode(ModelManifest.self, from: data)
    }

    public func outdatedFiles(against manifest: ModelManifest) -> [ModelFileInfo] {
        guard let id = installedVariant(), let v = manifest.variant(id) else { return [] }
        let have = installedShas()
        let fm = FileManager.default
        return (manifest.shared + v.files).filter { f in
            let path = directory.appendingPathComponent(f.name).path
            let sz = (try? fm.attributesOfItem(atPath: path))?[.size] as? Int64 ?? -1
            if let old = have[f.name], old != f.sha256 { return true }
            return sz != f.size && have[f.name] == nil
        }
    }

    public func noteVersionIfCurrent(_ manifest: ModelManifest) {
        if installedVariant() != nil && manifest.version > installedVersion() && outdatedFiles(against: manifest).isEmpty {
            try? "\(manifest.version)".write(to: versionFile, atomically: true, encoding: .utf8)
        }
    }

    public func deleteFiles() {
        let fm = FileManager.default
        try? fm.removeItem(at: variantFile)
        if let items = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
            for u in items where u.lastPathComponent != "manifest.json" {
                try? fm.removeItem(at: u)
            }
        }
    }

    public var aneManifestFile: URL { directory.appendingPathComponent("ane_manifest.json") }
    public var aneVariantFile: URL { directory.appendingPathComponent("ane_variant.txt") }
    public var aneInstalledFile: URL { directory.appendingPathComponent("ane_installed.json") }
    public var aneVersionFile: URL { directory.appendingPathComponent("ane_version.txt") }

    public func cachedANEManifest() -> ModelManifest? {
        guard let data = try? Data(contentsOf: aneManifestFile) else { return nil }
        return try? JSONDecoder().decode(ModelManifest.self, from: data)
    }

    public func installedANEShas() -> [String: String] {
        guard let data = try? Data(contentsOf: aneInstalledFile),
              let map = try? JSONDecoder().decode([String: String].self, from: data) else { return [:] }
        return map
    }

    public func installedANEVersion() -> Int {
        guard let raw = try? String(contentsOf: aneVersionFile, encoding: .utf8),
              let v = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)) else { return 1 }
        return v
    }

    public func isANEInstalled() -> Bool {
        guard let addon = aneAddon else { return false }
        let fm = FileManager.default
        let dirsOK = addon.bundleDirs.allSatisfy { name in
            var isDir: ObjCBool = false
            let path = directory.appendingPathComponent(name).path
            return fm.fileExists(atPath: path, isDirectory: &isDir) && isDir.boolValue
        }
        guard dirsOK else { return false }
        let shas = installedANEShas()
        if !shas.isEmpty {
            return shas.keys.allSatisfy { fm.fileExists(atPath: directory.appendingPathComponent($0).path) }
        }
        return true
    }

    public func aneOutdatedFiles(against manifest: ModelManifest) -> [ModelFileInfo] {
        guard isANEInstalled(), let v = manifest.variants.first else { return [] }
        let have = installedANEShas()
        let fm = FileManager.default
        return (manifest.shared + v.files).filter { f in
            let path = directory.appendingPathComponent(f.name).path
            let sz = (try? fm.attributesOfItem(atPath: path))?[.size] as? Int64 ?? -1
            if let old = have[f.name], old != f.sha256 { return true }
            return sz != f.size && have[f.name] == nil
        }
    }

    public func noteANEVersionIfCurrent(_ manifest: ModelManifest) {
        if isANEInstalled() && manifest.version > installedANEVersion() && aneOutdatedFiles(against: manifest).isEmpty {
            try? "\(manifest.version)".write(to: aneVersionFile, atomically: true, encoding: .utf8)
        }
    }

    public func deleteANEFiles() {
        guard let addon = aneAddon else { return }
        let fm = FileManager.default
        for name in addon.bundleDirs {
            try? fm.removeItem(at: directory.appendingPathComponent(name))
        }
        try? fm.removeItem(at: aneVariantFile)
        try? fm.removeItem(at: aneInstalledFile)
        try? fm.removeItem(at: aneVersionFile)
    }
}

public enum ModelCatalog {
    private static let hf = "https://huggingface.co/sebekblessing"
    private static let chat = "\(hf)/anima-chat-models/resolve/main"

    public static let modelsRoot: URL = {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let root = appSup.appendingPathComponent("Anima/models", isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        var mutable = root
        try? mutable.setResourceValues(rv)
        return root
    }()

    public static let anima = ModelInfo(
        id: "anima", title: "Anima",
        about: "Anime-style pictures from a prompt, in six sizes. The quickest to draw.",
        licence: "Anima is licensed for non-commercial use (CircleStone Labs Non-Commercial License). Pictures you make may be used for anything.",
        manifestURL: URL(string: "\(hf)/anima-gpu/resolve/main/manifest2.json")!,
        subDir: "anima", isChat: false, isLoRAReady: true,
        aneAddon: ANEAddonInfo(
            id: "anima_ane",
            manifestURL: URL(string: "\(hf)/anima-ane/resolve/main/manifest.json")!,
            minAvailableBytes: 0,
            summary: "Apple Neural Engine w8 (faster 512px draws)",
            bundleDirs: AnimaANEDrawer.modelFiles(variant: "w8")
        )
    )
    public static let klein = ModelInfo(
        id: "klein", title: "FLUX.2 klein 4B",
        about: "768px pictures from plain sentences, and edits your pictures.",
        licence: "FLUX.2 [klein] 4B is released by Black Forest Labs under the Apache 2.0 licence.",
        manifestURL: URL(string: "\(hf)/klein-4b-gpu/resolve/main/manifest2.json")!,
        subDir: "klein", isChat: false, isLoRAReady: true,
        aneAddon: ANEAddonInfo(
            id: "klein_ane",
            manifestURL: URL(string: "\(hf)/klein-4b-ane/resolve/main/manifest.json")!,
            minAvailableBytes: 4_600_000_000,
            summary: "Apple Neural Engine w8 (zero thermal throttle on 768px T2I; requires ~6 GB memory entitlement)",
            bundleDirs: KleinANEDrawer.modelFiles
        )
    )
    public static let krea = ModelInfo(
        id: "krea", title: "Krea 2 Turbo",
        about: "768×768 pictures from text in 8 steps (streamed from storage).",
        licence: "Krea 2 is released by Krea under the Krea 2 Community License.",
        manifestURL: URL(string: "\(hf)/krea-2-turbo-gpu/resolve/main/manifest.json")!,
        subDir: "krea", isChat: false, isLoRAReady: true
    )
    public static let qwen = ModelInfo(
        id: "qwen", title: "Qwen-Image 2.1",
        about: "768×768 pictures from plain sentences in 8 steps (text-to-image).",
        licence: "Qwen-Image 2.1 is released under the Qwen Research License: non-commercial use only. Built with Qwen.",
        manifestURL: URL(string: "\(hf)/qwen-image-2.1-gpu/resolve/main/manifest2.json")!,
        subDir: "qwen", isChat: false, isLoRAReady: true
    )
    public static let fibo = ModelInfo(
        id: "fibo", title: "Fibo 2.0 edit",
        about: "Changes your own pictures as you describe. Edits only.",
        licence: "Fibo 2.0 is released by Bria under CC BY-NC 4.0: non-commercial use only.",
        manifestURL: URL(string: "\(hf)/fibo-gpu/resolve/main/manifest2.json")!,
        subDir: "fibo", isChat: false, isLoRAReady: true
    )
    public static let moss = ModelInfo(
        id: "moss", title: "MOSS-Image",
        about: "768×768 pictures from plain sentences, in 8 steps.",
        licence: "MOSS-Image and its 8-step add-on are released under the Apache 2.0 licence.",
        manifestURL: URL(string: "\(hf)/moss-gpu/resolve/main/manifest2.json")!,
        subDir: "moss", isChat: false, isLoRAReady: true
    )
    public static let wan = ModelInfo(
        id: "wan", title: "Wan 2.2 clips",
        about: "Turns one of your pictures into a 3-second moving MP4 clip (49 frames).",
        licence: "Wan 2.2 (Alibaba), its LightTAE decoder and the umT5 prompt reader are released under the Apache 2.0 licence.",
        manifestURL: URL(string: "\(hf)/wan22-gpu/resolve/main/manifest2.json")!,
        subDir: "wan", isChat: false, isLoRAReady: true
    )
    public static let smallChat = ModelInfo(
        id: "smallchat", title: "Qwen3.5 0.8B (chat)",
        about: "Compact on-device chat model (0.8 GB) running on Metal GPU. Can queue pictures.",
        licence: "Qwen3.5 0.8B is released by the Qwen team (Alibaba) under the Apache 2.0 licence.",
        manifestURL: URL(string: "\(chat)/smallchat/manifest.json")!,
        subDir: "smallchat", isChat: true, isLoRAReady: false
    )
    public static let ling = ModelInfo(
        id: "ling", title: "Ling-3.0-tiny (chat)",
        about: "Larger chat model (4.5 GB) with stronger tool calling. Needs ~5 GB memory.",
        licence: "Ling-3.0-tiny is released by inclusionAI under the MIT licence.",
        manifestURL: URL(string: "\(chat)/ling/manifest.json")!,
        subDir: "ling", isChat: true, isLoRAReady: false
    )

    public static let pictureModels: [ModelInfo] = [anima, klein, krea, qwen, fibo, moss, wan]
    public static let createModels: [ModelInfo] = [anima, klein, krea, qwen, fibo, moss, wan]
    public static let setupPicture: [ModelInfo] = [anima, moss, fibo, wan, qwen, klein, krea]
    public static let chatModels: [ModelInfo] = [smallChat, ling]
    public static let all: [ModelInfo] = pictureModels + chatModels

    public static func byId(_ id: String) -> ModelInfo? {
        all.first { $0.id == id }
    }

    public static func availableStorageBytes() -> Int64 {
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let vals = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey, .volumeAvailableCapacityKey])
        return vals?.volumeAvailableCapacityForImportantUsage ?? Int64(vals?.volumeAvailableCapacity ?? 0)
    }

    public static func formatGB(_ bytes: Int64) -> String {
        String(format: "%.1f GB", Double(bytes) / 1e9)
    }
}
