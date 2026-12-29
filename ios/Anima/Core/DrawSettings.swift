import Foundation

public struct LoraUse: Codable, Sendable, Equatable, Hashable, Identifiable {
    public var name: String
    public var strength: Float

    public var id: String { name }

    public init(name: String, strength: Float) {
        self.name = name
        self.strength = strength
    }
}

public enum JobState: String, Codable, Sendable {
    case waiting = "WAITING"
    case drawing = "DRAWING"
    case done = "DONE"
    case failed = "FAILED"
    case cancelled = "CANCELLED"
}

public struct Job: Codable, Sendable, Equatable, Identifiable {
    public var id: String
    public var created: Int64
    public var model: String
    public var prompt: String
    public var seed: Int64
    public var steps: Int
    public var tier: Int
    public var shape: Int
    public var sourceFile: String?
    public var origin: String
    public var state: JobState
    public var resultFile: String?
    public var resultIsVideo: Bool
    public var error: String?
    public var ms: Int64
    public var width: Int
    public var height: Int
    public var tries: Int
    public var sampler: String
    public var scheduler: String
    public var loras: [LoraUse]

    public init(
        id: String, created: Int64 = Int64(Date().timeIntervalSince1970 * 1000),
        model: String, prompt: String, seed: Int64, steps: Int,
        tier: Int = 0, shape: Int = 0, sourceFile: String? = nil, origin: String = "create",
        state: JobState = .waiting, resultFile: String? = nil, resultIsVideo: Bool = false,
        error: String? = nil, ms: Int64 = 0, width: Int = 0, height: Int = 0, tries: Int = 0,
        sampler: String = "", scheduler: String = "", loras: [LoraUse] = []
    ) {
        self.id = id
        self.created = created
        self.model = model
        self.prompt = prompt
        self.seed = seed
        self.steps = steps
        self.tier = tier
        self.shape = shape
        self.sourceFile = sourceFile
        self.origin = origin
        self.state = state
        self.resultFile = resultFile
        self.resultIsVideo = resultIsVideo
        self.error = error
        self.ms = ms
        self.width = width
        self.height = height
        self.tries = tries
        self.sampler = sampler
        self.scheduler = scheduler
        self.loras = loras
    }

    public var modelDisplayName: String {
        switch model {
        case "klein": return "Klein"
        case "krea": return "Krea"
        case "qwen": return "Qwen-Image"
        case "fibo": return "Fibo edit"
        case "moss": return "MOSS"
        case "wan": return "Wan clip"
        default: return "Anima"
        }
    }
}

public enum DrawSettings {
    public struct Usual: Sendable {
        public let steps: Int
        public let sampler: String
    }

    public static let sizeTiers = ["512", "768"]
    public static let shapes = ["Square", "Tall 9:16", "Wide 16:9"]
    public static let bigModels: Set<String> = ["qwen", "fibo", "moss", "wan", "krea"]
    public static let needsPicture: Set<String> = ["fibo", "wan"]
    public static let textOnly: Set<String> = ["anima", "krea", "moss"]
    public static let maxLoRAs = 4

    private static let sizes: [[(Int, Int)]] = [
        [(512, 512), (384, 672), (672, 384)],
        [(768, 768), (576, 1024), (1024, 576)],
    ]

    public static func pictureSize(tier: Int, shape: Int) -> (Int, Int) {
        let t = min(max(tier, 0), sizes.count - 1)
        let s = min(max(shape, 0), sizes[t].count - 1)
        return sizes[t][s]
    }

    public static func sizeIndex(width: Int, height: Int) -> (Int, Int)? {
        for (t, row) in sizes.enumerated() {
            for (s, wh) in row.enumerated() where wh.0 == width && wh.1 == height {
                return (t, s)
            }
        }
        return nil
    }

    public static func takesPicture(model: String) -> Bool {
        needsPicture.contains(model) || model == "klein"
    }

    public static func levelsCount(file: URL) -> Int? {
        guard let txt = try? String(contentsOf: file, encoding: .utf8) else { return nil }
        let n = txt.split(whereSeparator: { $0.isWhitespace })
            .compactMap { Double($0) }
            .filter { $0 > 0 && $0 <= 1 }
            .count
        return n > 0 ? n : nil
    }

    public static func usual(model: String, modelDir: URL? = nil) -> Usual {
        switch model {
        case "klein", "krea", "qwen":
            return Usual(steps: 8, sampler: "euler")
        case "fibo":
            let st = modelDir.flatMap { levelsCount(file: $0.appendingPathComponent("sigmas.txt")) } ?? 4
            return Usual(steps: st, sampler: "euler")
        case "moss":
            let st = modelDir.flatMap { levelsCount(file: $0.appendingPathComponent("sigmas.txt")) } ?? 8
            return Usual(steps: st, sampler: "euler")
        case "wan":
            return Usual(steps: 4, sampler: "lcm")
        default:
            return Usual(steps: 8, sampler: "euler")
        }
    }

    public static func plan(for job: Job, width: Int, height: Int, modelDir: URL? = nil) -> Sampling.Plan {
        let u = usual(model: job.model, modelDir: modelDir)
        let defaultSteps = job.model == "anima" ? max(job.steps, 1) : u.steps
        let m = Sampling.model(
            name: job.model, defaultSteps: defaultSteps, defaultSampler: u.sampler,
            width: width, height: height, steps: job.steps
        )
        return Sampling.plan(model: m, steps: job.steps, sampler: job.sampler, scheduler: job.scheduler)
    }

    public static func sigmaFloats(plan: Sampling.Plan, own: [Float], appendZero: Bool) -> [Float] {
        guard let s = plan.sigmas else { return own }
        var out = s.map { Float($0) }
        if appendZero { out.append(0) }
        return out
    }
}
