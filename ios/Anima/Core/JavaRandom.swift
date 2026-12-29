import Foundation

/// Exact port of `java.util.Random` (48-bit LCG + polar Box-Muller Gaussian) so seeds match Android.
public struct JavaRandom: Sendable {
    private static let multiplier: UInt64 = 0x5DEECE66D
    private static let addend: UInt64 = 0xB
    private static let mask: UInt64 = (1 << 48) - 1

    private var seed: UInt64
    private var nextNextGaussian: Double = 0
    private var haveNextNextGaussian: Bool = false

    public init(seed: Int64) {
        self.seed = (UInt64(bitPattern: seed) ^ Self.multiplier) & Self.mask
    }

    private mutating func next(bits: Int) -> Int32 {
        seed = (seed &* Self.multiplier &+ Self.addend) & Self.mask
        return Int32(truncatingIfNeeded: seed >> (48 - bits))
    }

    public mutating func nextDouble() -> Double {
        let hi = Int64(next(bits: 26)) << 27
        let lo = Int64(next(bits: 27))
        return Double(hi + lo) / Double(Int64(1) << 53)
    }

    public mutating func nextGaussian() -> Double {
        if haveNextNextGaussian {
            haveNextNextGaussian = false
            return nextNextGaussian
        }
        var v1 = 0.0
        var v2 = 0.0
        var s = 0.0
        repeat {
            v1 = 2.0 * nextDouble() - 1.0
            v2 = 2.0 * nextDouble() - 1.0
            s = v1 * v1 + v2 * v2
        } while s >= 1.0 || s == 0.0
        let multiplier = Foundation.sqrt(-2.0 * Foundation.log(s) / s)
        nextNextGaussian = v2 * multiplier
        haveNextNextGaussian = true
        return v1 * multiplier
    }

    public mutating func nextGaussianFloat() -> Float {
        Float(nextGaussian())
    }
}
