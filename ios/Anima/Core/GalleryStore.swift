import AVFoundation
import Foundation
import ImageIO
import Observation
import Photos
import UIKit

public enum GalleryFilter: String, CaseIterable, Sendable {
    case all = "All"
    case pictures = "Pictures"
    case clips = "Clips"
    case edits = "Edits"

    public func matches(kind: String, isClip: Bool) -> Bool {
        switch self {
        case .all: return true
        case .clips: return isClip
        case .edits: return !isClip && kind == "edit"
        case .pictures: return !isClip && kind != "edit"
        }
    }
}

public enum GalleryGroups {
    public static func dayLabel(savedAtMs: Int64, nowMs: Int64, calendar: Calendar = .current) -> String {
        if savedAtMs <= 0 { return "Earlier" }
        let date = Date(timeIntervalSince1970: Double(savedAtMs) / 1000.0)
        let now = Date(timeIntervalSince1970: Double(nowMs) / 1000.0)
        if calendar.isDate(date, inSameDayAs: now) { return "Today" }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now),
           calendar.isDate(date, inSameDayAs: yesterday) { return "Yesterday" }
        let fmt = DateFormatter()
        fmt.locale = Locale(identifier: "en_US_POSIX")
        fmt.calendar = calendar
        fmt.dateFormat = calendar.component(.year, from: date) == calendar.component(.year, from: now)
            ? "d MMM" : "d MMM yyyy"
        return fmt.string(from: date)
    }

    public static func groupByDay<T>(
        items: [T],
        savedAtMs: (T) -> Int64,
        nowMs: Int64,
        calendar: Calendar = .current
    ) -> [(String, [T])] {
        var out: [(String, [T])] = []
        var lastComps: DateComponents?
        for item in items {
            let ms = savedAtMs(item)
            let comps: DateComponents? = ms <= 0 ? nil : calendar.dateComponents([.year, .month, .day], from: Date(timeIntervalSince1970: Double(ms) / 1000.0))
            if comps != lastComps || out.isEmpty {
                out.append((dayLabel(savedAtMs: ms, nowMs: nowMs, calendar: calendar), [item]))
                lastComps = comps
            } else {
                out[out.count - 1].1.append(item)
            }
        }
        return out
    }
}

public struct GalleryEntry: Codable, Sendable, Equatable, Hashable, Identifiable {
    public let id: String
    public let fileName: String
    public let prompt: String
    public let seed: Int64
    public let steps: Int
    public let ms: Int64
    public let width: Int
    public let height: Int
    public let savedAt: Int64
    public let kind: String   // "picture" or "edit"
    public let isVideo: Bool
    public let sampler: String
    public let scheduler: String
    public let loras: [LoraUse]

    public var fileURL: URL {
        GalleryStore.directory.appendingPathComponent(fileName)
    }

    public init(
        id: String = UUID().uuidString, fileName: String, prompt: String, seed: Int64, steps: Int,
        ms: Int64, width: Int, height: Int, savedAt: Int64 = Int64(Date().timeIntervalSince1970 * 1000),
        kind: String = "picture", isVideo: Bool = false,
        sampler: String = "", scheduler: String = "", loras: [LoraUse] = []
    ) {
        self.id = id
        self.fileName = fileName
        self.prompt = prompt
        self.seed = seed
        self.steps = steps
        self.ms = ms
        self.width = width
        self.height = height
        self.savedAt = savedAt
        self.kind = kind
        self.isVideo = isVideo
        self.sampler = sampler
        self.scheduler = scheduler
        self.loras = loras
    }
}

@MainActor
@Observable
public final class GalleryStore {
    public static let shared = GalleryStore()

    public var entries: [GalleryEntry] = []
    public var filter: GalleryFilter = .all

    // Bounded 48 MB thumbnail cache (matching Android LruCache limit)
    private let thumbCache: NSCache<NSString, UIImage> = {
        let c = NSCache<NSString, UIImage>()
        c.totalCostLimit = 48 * 1024 * 1024
        return c
    }()

    public nonisolated static let directory: URL = {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let dir = docs.appendingPathComponent("Gallery", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }()

    private nonisolated static var indexFile: URL {
        directory.appendingPathComponent("gallery.json")
    }

    private init() {
        reload()
    }

    public func reload() {
        let fm = FileManager.default
        let loaded = (try? Data(contentsOf: Self.indexFile)).flatMap {
            try? JSONDecoder().decode([GalleryEntry].self, from: $0)
        } ?? []
        let alive = loaded.filter { fm.fileExists(atPath: $0.fileURL.path) }
            .sorted { $0.savedAt > $1.savedAt }
        entries = alive
        if alive.count != loaded.count {
            persist(alive)
        }
    }

    private func persist(_ list: [GalleryEntry]) {
        if let data = try? JSONEncoder().encode(list) {
            try? data.write(to: Self.indexFile, options: .atomic)
        }
    }

    public func savePNG(
        cgImage: CGImage,
        prompt: String,
        seed: Int64,
        steps: Int,
        ms: Int64,
        kind: String = "picture",
        sampler: String = "",
        scheduler: String = "",
        loras: [LoraUse] = [],
        autoSaveToPhotos: Bool = false
    ) throws -> GalleryEntry {
        let now = Int64(Date().timeIntervalSince1970 * 1000)
        let name = "anima_\(now)_\(seed).png"
        let url = Self.directory.appendingPathComponent(name)
        let img = UIImage(cgImage: cgImage)
        guard let data = img.pngData() else {
            throw NSError(domain: "AnimaGallery", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed encoding PNG"])
        }
        try data.write(to: url, options: .atomic)
        let entry = GalleryEntry(
            fileName: name, prompt: prompt, seed: seed, steps: steps, ms: ms,
            width: cgImage.width, height: cgImage.height, savedAt: now, kind: kind,
            isVideo: false, sampler: sampler, scheduler: scheduler, loras: loras
        )
        entries.insert(entry, at: 0)
        persist(entries)
        if autoSaveToPhotos {
            Task.detached(priority: .utility) {
                try? await Self.saveToPhotosAlbum(url: url, isVideo: false)
            }
        }
        return entry
    }

    public func registerVideo(
        fileURL: URL,
        width: Int,
        height: Int,
        prompt: String,
        seed: Int64,
        steps: Int,
        ms: Int64,
        sampler: String = "",
        scheduler: String = "",
        loras: [LoraUse] = [],
        autoSaveToPhotos: Bool = false
    ) -> GalleryEntry {
        let now = Int64(Date().timeIntervalSince1970 * 1000)
        let entry = GalleryEntry(
            fileName: fileURL.lastPathComponent, prompt: prompt, seed: seed, steps: steps, ms: ms,
            width: width, height: height, savedAt: now, kind: "picture",
            isVideo: true, sampler: sampler, scheduler: scheduler, loras: loras
        )
        entries.insert(entry, at: 0)
        persist(entries)
        if autoSaveToPhotos {
            Task.detached(priority: .utility) {
                try? await Self.saveToPhotosAlbum(url: fileURL, isVideo: true)
            }
        }
        return entry
    }

    public func delete(_ entry: GalleryEntry) {
        deleteMany([entry])
    }

    public func deleteMany(_ items: [GalleryEntry]) {
        let gone = Set(items.map(\.id))
        let fm = FileManager.default
        for e in items {
            try? fm.removeItem(at: e.fileURL)
            thumbCache.removeObject(forKey: "\(e.id)@384" as NSString)
            thumbCache.removeObject(forKey: "\(e.id)@512" as NSString)
        }
        entries.removeAll { gone.contains($0.id) }
        persist(entries)
    }

    public func cachedThumbnail(for entry: GalleryEntry, maxPixel: Int = 384) -> UIImage? {
        thumbCache.object(forKey: "\(entry.id)@\(maxPixel)" as NSString)
    }

    public func loadThumbnail(for entry: GalleryEntry, maxPixel: Int = 384) async -> UIImage? {
        let key = "\(entry.id)@\(maxPixel)" as NSString
        if let hit = thumbCache.object(forKey: key) { return hit }
        let url = entry.fileURL
        let isVideo = entry.isVideo
        let img = await Task.detached(priority: .utility) { () -> UIImage? in
            if isVideo {
                let asset = AVURLAsset(url: url)
                let gen = AVAssetImageGenerator(asset: asset)
                gen.appliesPreferredTrackTransform = true
                gen.maximumSize = CGSize(width: maxPixel, height: maxPixel)
                if let cg = try? gen.copyCGImage(at: .zero, actualTime: nil) {
                    return UIImage(cgImage: cg)
                }
                return nil
            }
            guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: maxPixel,
                kCGImageSourceShouldCacheImmediately: true,
            ]
            guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
            return UIImage(cgImage: cg)
        }.value
        if let img, let cg = img.cgImage {
            thumbCache.setObject(img, forKey: key, cost: cg.bytesPerRow * cg.height)
        }
        return img
    }

    public func cachedLocalImage(url: URL, maxPixel: Int = 1024) -> UIImage? {
        thumbCache.object(forKey: "url:\(url.path)@\(maxPixel)" as NSString)
    }

    public func loadLocalImage(url: URL, maxPixel: Int = 1024) async -> UIImage? {
        let key = "url:\(url.path)@\(maxPixel)" as NSString
        if let hit = thumbCache.object(forKey: key) { return hit }
        let img = await Task.detached(priority: .utility) { () -> UIImage? in
            if maxPixel <= 0 {
                return UIImage(contentsOfFile: url.path)
            }
            guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: maxPixel,
                kCGImageSourceShouldCacheImmediately: true,
            ]
            guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else {
                return UIImage(contentsOfFile: url.path)
            }
            return UIImage(cgImage: cg)
        }.value
        if let img, let cg = img.cgImage {
            thumbCache.setObject(img, forKey: key, cost: cg.bytesPerRow * cg.height)
        }
        return img
    }

    public static func saveToPhotosAlbum(url: URL, isVideo: Bool) async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else {
            throw NSError(domain: "AnimaPhotos", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "Photo library permission denied. Enable Photos access in Settings."])
        }
        try await PHPhotoLibrary.shared().performChanges {
            if isVideo {
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            } else {
                PHAssetChangeRequest.creationRequestForAssetFromImage(atFileURL: url)
            }
        }
    }
}
