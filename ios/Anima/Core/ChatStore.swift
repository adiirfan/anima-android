import Foundation

public enum ChatMsg: Codable, Sendable, Equatable, Identifiable {
    case user(id: String, text: String, imageFile: String?)
    case assistant(id: String, text: String, thinking: String)
    case toolCall(id: String, callId: String, name: String, argsJson: String)
    case toolResult(id: String, callId: String, resultJson: String)
    case picture(id: String, jobId: String)
    case choice(id: String, prompt: String, shape: String, count: Int, model: String,
                askModel: Bool, askSize: Bool, askSteps: Bool, tier: Int, steps: Int)

    public var id: String {
        switch self {
        case .user(let id, _, _),
             .assistant(let id, _, _),
             .toolCall(let id, _, _, _),
             .toolResult(let id, _, _),
             .picture(let id, _),
             .choice(let id, _, _, _, _, _, _, _, _, _):
            return id
        }
    }
}

public struct Conversation: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var title: String
    public var updated: Int64
    public var thinking: Bool
    public var msgs: [ChatMsg]

    public init(id: String, title: String, updated: Int64, thinking: Bool, msgs: [ChatMsg]) {
        self.id = id
        self.title = title
        self.updated = updated
        self.thinking = thinking
        self.msgs = msgs
    }
}

public final class ChatStore: @unchecked Sendable {
    public let directory: URL
    private let lock = NSLock()
    private var cache: [String: Conversation] = [:]

    public init(directory: URL) {
        self.directory = directory
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var rv = URLResourceValues()
        rv.isExcludedFromBackup = true
        var mutable = directory
        try? mutable.setResourceValues(rv)
        let urls = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        for u in urls where u.pathExtension == "json" {
            if let data = try? Data(contentsOf: u),
               let conv = try? JSONDecoder().decode(Conversation.self, from: data) {
                cache[conv.id] = conv
            }
        }
    }

    private func file(_ id: String) -> URL {
        directory.appendingPathComponent("\(id).json")
    }

    public func list() -> [Conversation] {
        lock.lock()
        defer { lock.unlock() }
        return cache.values.sorted { $0.updated > $1.updated }
    }

    public func get(_ id: String) -> Conversation? {
        lock.lock()
        defer { lock.unlock() }
        return cache[id]
    }

    public func save(_ conv: Conversation) {
        lock.lock()
        cache[conv.id] = conv
        let target = file(conv.id)
        lock.unlock()
        if let data = try? JSONEncoder().encode(conv) {
            try? data.write(to: target, options: .atomic)
        }
    }

    public func delete(_ id: String) {
        lock.lock()
        cache.removeValue(forKey: id)
        let target = file(id)
        lock.unlock()
        let fm = FileManager.default
        try? fm.removeItem(at: target)
        if let items = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) {
            for u in items where u.lastPathComponent.hasPrefix("\(id)-") {
                try? fm.removeItem(at: u)
            }
        }
    }

    public func rename(_ id: String, title: String) {
        if var c = get(id) {
            c.title = title
            save(c)
        }
    }
}
