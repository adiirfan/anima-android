import Foundation

/// Exact Swift port of `Sampling.kt` — ComfyUI-compatible samplers, schedulers, and sigma curves.
public enum Sampling {
    public static let samplers = ["euler", "euler_ancestral", "dpmpp_2m", "heun", "lcm", "er_sde"]
    public static let schedulers = ["simple", "normal", "beta", "karras"]
    public static let maxSteps = 50

    public enum Curve: Sendable, Equatable {
        case shift(Double)
        case mu(Double)

        public func sigma(_ t: Double) -> Double {
            switch self {
            case .shift(let s):
                return s == 1.0 ? t : (s * t / (1.0 + (s - 1.0) * t))
            case .mu(let m):
                return t <= 0.0 ? 0.0 : (exp(m) / (exp(m) + (1.0 / t - 1.0)))
            }
        }

        public var table: [Double] {
            switch self {
            case .shift:
                return (0..<1000).map { sigma(Double($0 + 1) / 1000.0) }
            case .mu:
                return (0..<10000).map { sigma(Double($0 + 1) / 10000.0) }
            }
        }

        public func erSdeFirst() -> Double {
            Double(Float(sigma(1.0 - 1e-4)))
        }
    }

    public struct Model: Sendable {
        public let name: String
        public let defaultSteps: Int
        public let defaultSampler: String
        public let curve: Curve
        public let own: (@Sendable (Int) -> [Double])?
    }

    public struct Plan: Sendable, Equatable {
        public let steps: Int
        public let samplerIndex: Int  // -1 = model's own
        public let samplerName: String?
        public let sigmas: [Double]?
        public let erFirst: Double
    }

    public static func schedule(_ curve: Curve, name: String, steps: Int) -> [Double] {
        precondition(steps >= 1)
        let tab = curve.table
        switch name {
        case "simple":
            let ss = Double(tab.count) / Double(steps)
            return (0..<steps).map { x in tab[tab.count - 1 - Int(Double(x) * ss)] }
        case "normal":
            let start = tab[tab.count - 1]
            let end = tab[0]
            return (0..<steps).map { x in
                curve.sigma(steps == 1 ? start : start + (end - start) * Double(x) / Double(steps - 1))
            }
        case "beta":
            let total = Double(tab.count - 1)
            var out: [Double] = []
            var last = -1.0
            for x in 0..<steps {
                let t = rint(betaPpf(1.0 - Double(x) / Double(steps), 0.6, 0.6) * total)
                if t != last {
                    out.append(tab[Int(t)])
                }
                last = t
            }
            return out
        case "karras":
            let lo = pow(tab[0], 1.0 / 7.0)
            let hi = pow(tab[tab.count - 1], 1.0 / 7.0)
            return (0..<steps).map { x in
                let f = steps == 1 ? 0.0 : Double(x) / Double(steps - 1)
                return pow(hi + f * (lo - hi), 7.0)
            }
        default:
            return schedule(curve, name: "simple", steps: steps)
        }
    }

    public static func nodes(_ curve: Curve, steps: Int) -> [Double] {
        (0..<steps).map { k in curve.sigma(1.0 - Double(k) / Double(steps)) }
    }

    public static func kleinMu(steps: Int, seq: Int) -> Double {
        let a1 = 8.73809524e-05, b1 = 1.89833333
        let a2 = 0.00016927, b2 = 0.45666666
        if seq > 4300 { return a2 * Double(seq) + b2 }
        let m200 = a2 * Double(seq) + b2
        let m10 = a1 * Double(seq) + b1
        let a = (m200 - m10) / 190.0
        return a * Double(steps) + (m200 - 200.0 * a)
    }

    public static func model(
        name: String, defaultSteps: Int, defaultSampler: String,
        width: Int, height: Int, steps: Int
    ) -> Model {
        let tokens = (width / 16) * (height / 16)
        switch name {
        case "klein":
            let st = steps > 0 ? steps : defaultSteps
            return Model(name: name, defaultSteps: defaultSteps, defaultSampler: defaultSampler,
                         curve: .mu(kleinMu(steps: st, seq: tokens)), own: nil)
        case "krea":
            return Model(name: name, defaultSteps: defaultSteps, defaultSampler: defaultSampler,
                         curve: .mu(1.15), own: { n in
                             (0..<n).map { k in
                                 let t = n == 1 ? 1.0 : 1.0 + (1.0 / 1000.0 - 1.0) * Double(k) / Double(n - 1)
                                 return Curve.mu(1.15).sigma(t)
                             }
                         })
        case "qwen":
            let lightning = Curve.mu(0.5 + 0.4 * Double(tokens - 256) / (8192.0 - 256.0))
            return Model(name: name, defaultSteps: defaultSteps, defaultSampler: defaultSampler,
                         curve: .shift(3.1), own: { n in nodes(lightning, steps: n) })
        case "fibo":
            return Model(name: name, defaultSteps: defaultSteps, defaultSampler: defaultSampler,
                         curve: .mu(1.15), own: { n in nodes(.mu(1.15), steps: n) })
        case "moss":
            return Model(name: name, defaultSteps: defaultSteps, defaultSampler: defaultSampler,
                         curve: .shift(5.0), own: { n in schedule(.shift(5.0), name: "simple", steps: n) })
        case "wan":
            return Model(name: name, defaultSteps: defaultSteps, defaultSampler: defaultSampler,
                         curve: .shift(5.0), own: { n in nodes(.shift(5.0), steps: n) })
        default:
            return Model(name: name, defaultSteps: defaultSteps, defaultSampler: defaultSampler,
                         curve: .shift(3.0), own: nil)
        }
    }

    public static func plan(model m: Model, steps: Int, sampler: String, scheduler: String) -> Plan {
        let n = min(max(steps <= 0 ? m.defaultSteps : steps, 1), maxSteps)
        let idx: Int
        let sName: String?
        if sampler.isEmpty || sampler == m.defaultSampler {
            idx = -1
            sName = nil
        } else {
            idx = samplers.firstIndex(of: sampler) ?? -1
            sName = idx >= 0 ? sampler : nil
        }
        let sig: [Double]?
        if !scheduler.isEmpty {
            sig = schedule(m.curve, name: scheduler, steps: n)
        } else if n == m.defaultSteps {
            sig = nil
        } else {
            sig = m.own?(n)
        }
        return Plan(steps: sig?.count ?? n, samplerIndex: idx, samplerName: sName, sigmas: sig, erFirst: m.curve.erSdeFirst())
    }

    // ---- scipy.stats.beta.ppf (exact match with Sampling.kt) ----

    private static func lnGamma(_ x: Double) -> Double {
        let g: [Double] = [
            76.18009172947146, -86.50532032941677, 24.01409824083091,
            -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5,
        ]
        var y = x
        let tmp = x + 5.5 - (x + 0.5) * log(x + 5.5)
        var ser = 1.000000000190015
        for c in g {
            y += 1.0
            ser += c / y
        }
        return -tmp + log(2.5066282746310005 * ser / x)
    }

    private static func betaCf(_ a: Double, _ b: Double, _ x: Double) -> Double {
        let tiny = 1e-300
        var c = 1.0
        var d = 1.0 - (a + b) * x / (a + 1.0)
        if abs(d) < tiny { d = tiny }
        d = 1.0 / d
        var h = d
        for m in 1...300 {
            let m2 = Double(2 * m)
            let dm = Double(m)
            var aa = dm * (b - dm) * x / ((a + m2 - 1.0) * (a + m2))
            d = 1.0 + aa * d; if abs(d) < tiny { d = tiny }
            c = 1.0 + aa / c; if abs(c) < tiny { c = tiny }
            d = 1.0 / d; h *= d * c
            aa = -(a + dm) * (a + b + dm) * x / ((a + m2) * (a + m2 + 1.0))
            d = 1.0 + aa * d; if abs(d) < tiny { d = tiny }
            c = 1.0 + aa / c; if abs(c) < tiny { c = tiny }
            d = 1.0 / d
            let del = d * c; h *= del
            if abs(del - 1.0) < 1e-15 { break }
        }
        return h
    }

    public static func betaCdf(_ x: Double, _ a: Double, _ b: Double) -> Double {
        if x <= 0.0 { return 0.0 }
        if x >= 1.0 { return 1.0 }
        let front = exp(lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * log(x) + b * log(1.0 - x))
        return x < (a + 1.0) / (a + b + 2.0)
            ? front * betaCf(a, b, x) / a
            : 1.0 - front * betaCf(b, a, 1.0 - x) / b
    }

    public static func betaPpf(_ p: Double, _ a: Double, _ b: Double) -> Double {
        if p <= 0.0 { return 0.0 }
        if p >= 1.0 { return 1.0 }
        var lo = 0.0, hi = 1.0
        for _ in 0..<200 {
            let mid = (lo + hi) * 0.5
            if betaCdf(mid, a, b) < p { lo = mid } else { hi = mid }
        }
        return (lo + hi) * 0.5
    }
}
