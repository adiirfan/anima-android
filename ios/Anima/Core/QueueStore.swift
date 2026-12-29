import Foundation
import Observation

@MainActor
@Observable
public final class QueueStore {
    public static let shared = QueueStore()

    public var jobs: [Job] = []
    public var changeTick: Int = 0

    public nonisolated static let directory: URL = {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = appSup.appendingPathComponent("Anima/queue", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        var mutable = dir
        try? mutable.setResourceValues(rv)
        return dir
    }()

    private nonisolated static var fileURL: URL {
        directory.appendingPathComponent("queue.json")
    }

    private init() {
        load()
        recoverInterrupted()
        prune(nowMs: Int64(Date().timeIntervalSince1970 * 1000))
    }

    private func load() {
        guard let data = try? Data(contentsOf: Self.fileURL),
              let list = try? JSONDecoder().decode([Job].self, from: data) else {
            jobs = []
            return
        }
        jobs = list
    }

    private func save() {
        if let data = try? JSONEncoder().encode(jobs) {
            try? data.write(to: Self.fileURL, options: .atomic)
        }
        changeTick += 1
    }

    public func get(_ id: String) -> Job? {
        jobs.first { $0.id == id }
    }

    public func add(_ job: Job) {
        jobs.append(job)
        save()
    }

    public func update(_ id: String, _ transform: (Job) -> Job) {
        guard let idx = jobs.firstIndex(where: { $0.id == id }) else { return }
        jobs[idx] = transform(jobs[idx])
        save()
    }

    public func remove(ids: Set<String>) {
        let before = jobs.count
        jobs.removeAll { ids.contains($0.id) }
        if jobs.count != before { save() }
    }

    public func nextWaiting() -> Job? {
        jobs.first { $0.state == .waiting }
    }

    public func waitingCount() -> Int {
        jobs.filter { $0.state == .waiting || $0.state == .drawing }.count
    }

    public func recoverInterrupted() {
        guard jobs.contains(where: { $0.state == .drawing }) else { return }
        jobs = jobs.map { j in
            guard j.state == .drawing else { return j }
            if j.tries >= 1 {
                var c = j
                c.state = .failed
                c.error = "Interrupted while drawing (low memory or app closed). Keep Anima open while drawing, then Retry."
                return c
            }
            var c = j
            c.state = .waiting
            c.tries += 1
            return c
        }
        save()
    }

    public func prune(nowMs: Int64, keepMs: Int64 = 7 * 86_400_000) {
        let before = jobs.count
        jobs.removeAll { j in
            j.state != .waiting && j.state != .drawing && (nowMs - j.created) >= keepMs
        }
        if jobs.count != before { save() }
    }
}
