import Foundation

/// Pure-Swift HuggingFace `tokenizer.json` engine implementing exact ComfyUI rules:
/// - `QwenTokenizer`: NFC, longest-match added tokens, ICU regex pre-tokenizer, GPT-2 byte-level BPE.
/// - `T5Tokenizer`: SentencePiece `Precompiled` double-array trie normalizer, `Metaspace`, Unigram Viterbi DP.
/// - `AnimaTokenizer`, `KleinTokens`, `KreaTokens`, `QwenImageTokens`: exact port of `Tokens.kt`.
public final class QwenTokenizer: @unchecked Sendable {
    private let vocab: [String: Int]
    private let mergeRanks: [String: Int]
    private let addedTokens: [(String, Int)]  // sorted longest first
    private let preRegex: NSRegularExpression
    private let byteEncoder: [UInt8: Character]
    private var bpeCache: [String: [String]] = [:]
    private let cacheLock = NSLock()

    public init(url: URL) throws {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let rawVocab = model["vocab"] as? [String: Int] else {
            throw NSError(domain: "AnimaTokenizer", code: 1, userInfo: [NSLocalizedDescriptionKey: "Invalid Qwen tokenizer.json"])
        }
        self.vocab = rawVocab

        var ranks: [String: Int] = [:]
        if let merges = model["merges"] as? [[String]] {
            ranks.reserveCapacity(merges.count)
            for (i, pair) in merges.enumerated() where pair.count == 2 {
                ranks["\(pair[0])\u{0}\(pair[1])"] = i
            }
        } else if let merges = model["merges"] as? [String] {
            ranks.reserveCapacity(merges.count)
            for (i, line) in merges.enumerated() {
                if let sp = line.firstIndex(of: " ") {
                    let a = line[..<sp]
                    let b = line[line.index(after: sp)...]
                    ranks["\(a)\u{0}\(b)"] = i
                }
            }
        }
        self.mergeRanks = ranks

        var added: [(String, Int)] = []
        if let rawAdded = root["added_tokens"] as? [[String: Any]] {
            for item in rawAdded {
                if let content = item["content"] as? String, let id = item["id"] as? Int {
                    added.append((content, id))
                }
            }
        }
        added.sort { $0.0.count > $1.0.count }
        self.addedTokens = added

        let pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
        self.preRegex = try NSRegularExpression(pattern: pattern, options: [])
        self.byteEncoder = Self.buildByteEncoder()
    }

    private static func buildByteEncoder() -> [UInt8: Character] {
        var bs: [UInt8] = []
        bs.append(contentsOf: 33...126)
        bs.append(contentsOf: 161...172)
        bs.append(contentsOf: 174...255)
        var cs: [UInt32] = bs.map { UInt32($0) }
        var present = Set(bs)
        var n: UInt32 = 0
        for b in UInt8(0)...UInt8(255) {
            if !present.contains(b) {
                bs.append(b)
                cs.append(256 + n)
                n += 1
                present.insert(b)
            }
        }
        var map: [UInt8: Character] = [:]
        for (b, c) in zip(bs, cs) {
            if let sc = Unicode.Scalar(c) {
                map[b] = Character(sc)
            }
        }
        return map
    }

    public func encode(_ text: String) -> [Int32] {
        if text.isEmpty { return [] }
        // Split around added tokens first (longest match), applying NFC + regex + BPE only to normal spans.
        var ids: [Int32] = []
        var idx = text.startIndex
        var bufStart = idx
        func flushNormal(_ end: String.Index) {
            guard bufStart < end else { return }
            let nfc = String(text[bufStart..<end]).precomposedStringWithCanonicalMapping
            encodeNormal(nfc, into: &ids)
        }
        while idx < text.endIndex {
            var matched: (String, Int)?
            if text[idx] == "<" {
                let rem = text[idx...]
                for entry in addedTokens where rem.hasPrefix(entry.0) {
                    matched = entry
                    break
                }
            }
            if let m = matched {
                flushNormal(idx)
                ids.append(Int32(m.1))
                idx = text.index(idx, offsetBy: m.0.count)
                bufStart = idx
            } else {
                idx = text.index(after: idx)
            }
        }
        flushNormal(text.endIndex)
        return ids
    }

    private func encodeNormal(_ text: String, into ids: inout [Int32]) {
        guard !text.isEmpty else { return }
        let ns = text as NSString
        let matches = preRegex.matches(in: text, options: [], range: NSRange(location: 0, length: ns.length))
        for m in matches {
            let piece = ns.substring(with: m.range)
            var mapped = ""
            mapped.reserveCapacity(piece.utf8.count)
            for b in piece.utf8 {
                if let ch = byteEncoder[b] {
                    mapped.append(ch)
                }
            }
            for tok in bpe(mapped) {
                if let id = vocab[tok] {
                    ids.append(Int32(id))
                }
            }
        }
    }

    private func bpe(_ token: String) -> [String] {
        cacheLock.lock()
        if let cached = bpeCache[token] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()

        var word = token.map { String($0) }
        if word.count <= 1 { return word }

        while word.count > 1 {
            var bestRank = Int.max
            var bestIdx = -1
            for i in 0..<(word.count - 1) {
                let key = "\(word[i])\u{0}\(word[i + 1])"
                if let r = mergeRanks[key], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            let merged = word[bestIdx] + word[bestIdx + 1]
            word[bestIdx] = merged
            word.remove(at: bestIdx + 1)
        }

        cacheLock.lock()
        if bpeCache.count < 16384 {
            bpeCache[token] = word
        }
        cacheLock.unlock()
        return word
    }
}

/// SentencePiece `Precompiled` double-array trie decoder + Metaspace + Unigram Viterbi DP.
public final class T5Tokenizer: @unchecked Sendable {
    private let scores: [Double]
    private let unkId: Int32
    private let addedTokens: [(String, Int32)]
    private let trie: [String: (Int32, Double)]  // fallback piece -> (id, score)
    private let maxPieceBytes: Int
    private let spTrie: [UInt32]
    private let spPool: [UInt8]
    private let hasPrecompiled: Bool

    public init(url: URL) throws {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let rawVocab = model["vocab"] as? [[Any]] else {
            throw NSError(domain: "AnimaTokenizer", code: 2, userInfo: [NSLocalizedDescriptionKey: "Invalid T5 tokenizer.json"])
        }
        self.unkId = Int32((model["unk_id"] as? Int) ?? 2)

        var sc: [Double] = []
        sc.reserveCapacity(rawVocab.count)
        var map: [String: (Int32, Double)] = [:]
        var maxLen = 1
        for (i, entry) in rawVocab.enumerated() where entry.count == 2 {
            let tok = entry[0] as? String ?? ""
            let s = (entry[1] as? NSNumber)?.doubleValue ?? 0.0
            sc.append(s)
            if map[tok] == nil || s > map[tok]!.1 {
                map[tok] = (Int32(i), s)
            }
            if tok.utf8.count > maxLen { maxLen = tok.utf8.count }
        }
        self.scores = sc
        self.trie = map
        self.maxPieceBytes = maxLen

        var added: [(String, Int32)] = []
        if let rawAdded = root["added_tokens"] as? [[String: Any]] {
            for item in rawAdded {
                if let content = item["content"] as? String, let id = item["id"] as? Int {
                    added.append((content, Int32(id)))
                }
            }
        }
        added.sort { $0.0.count > $1.0.count }
        self.addedTokens = added

        // Decode SentencePiece precompiled_charsmap if present in normalizer
        var decodedTrie: [UInt32] = []
        var decodedPool: [UInt8] = []
        var found = false
        func scanNorm(_ obj: [String: Any]) {
            if let t = obj["type"] as? String, t == "Precompiled",
               let b64 = obj["precompiled_charsmap"] as? String,
               let blob = Data(base64Encoded: b64), blob.count >= 4 {
                let bytes = [UInt8](blob)
                let trieSize = Int(UInt32(bytes[0]) | (UInt32(bytes[1]) << 8) | (UInt32(bytes[2]) << 16) | (UInt32(bytes[3]) << 24))
                if trieSize % 4 == 0 && 4 + trieSize <= bytes.count {
                    let count = trieSize / 4
                    decodedTrie.reserveCapacity(count)
                    for i in 0..<count {
                        let o = 4 + i * 4
                        let u = UInt32(bytes[o]) | (UInt32(bytes[o + 1]) << 8) | (UInt32(bytes[o + 2]) << 16) | (UInt32(bytes[o + 3]) << 24)
                        decodedTrie.append(u)
                    }
                    decodedPool = Array(bytes[(4 + trieSize)...])
                    found = true
                }
            } else if let list = obj["normalizers"] as? [[String: Any]] {
                for sub in list { scanNorm(sub) }
            }
        }
        if let norm = root["normalizer"] as? [String: Any] {
            scanNorm(norm)
        }
        self.spTrie = decodedTrie
        self.spPool = decodedPool
        self.hasPrecompiled = found
    }

    private func precompiledTransform(_ input: String) -> String {
        guard hasPrecompiled, !spTrie.isEmpty else { return input }
        let bytes = Array(input.utf8)
        var out: [UInt8] = []
        out.reserveCapacity(bytes.count + 8)

        var i = 0
        while i < bytes.count {
            var nodePos = 0
            var bestLen = 0
            var bestVal: UInt32 = 0
            var foundMatch = false
            // Darts Double-Array Trie traversal (sentencepiece::normalizer::PrefixMatcher)
            let rootUnit = spTrie[nodePos]
            var idx = Int((rootUnit >> 10) << ((rootUnit & (1 << 9)) != 0 ? 2 : 0))
            var j = i
            while j < bytes.count {
                let c = UInt32(bytes[j])
                let nextIdx = idx ^ Int(c)
                if nextIdx >= spTrie.count { break }
                let unit = spTrie[nextIdx]
                // Label check: lower 8 bits (when has_leaf=0) or bit 31 check
                if (unit & ((1 << 31) | 0xFF)) != c { break }
                idx = nextIdx
                let offset = Int((unit >> 10) << ((unit & (1 << 9)) != 0 ? 2 : 0))
                idx ^= offset
                j += 1
                // Check leaf at idx (offset 0 byte)
                if (unit & (1 << 8)) != 0, idx < spTrie.count {
                    let leaf = spTrie[idx]
                    bestVal = leaf & 0x7FFF_FFFF
                    bestLen = j - i
                    foundMatch = true
                }
            }
            if foundMatch, bestLen > 0 {
                let poolOff = Int(bestVal)
                if poolOff < spPool.count {
                    var k = poolOff
                    while k < spPool.count && spPool[k] != 0 {
                        out.append(spPool[k])
                        k += 1
                    }
                    i += bestLen
                    continue
                }
            }
            // No match: copy one full UTF-8 character
            let b0 = bytes[i]
            let charLen: Int
            if b0 < 0x80 { charLen = 1 }
            else if (b0 & 0xE0) == 0xC0 { charLen = 2 }
            else if (b0 & 0xF0) == 0xE0 { charLen = 3 }
            else if (b0 & 0xF8) == 0xF0 { charLen = 4 }
            else { charLen = 1 }
            let end = min(bytes.count, i + charLen)
            out.append(contentsOf: bytes[i..<end])
            i = end
        }
        return String(decoding: out, as: UTF8.self)
    }

    private func normalize(_ raw: String) -> String {
        // T5 tokenizer.json normalizer sequence: Precompiled -> Replace(" {2,}", " ") (matching SentencePiece)
        var s = precompiledTransform(raw)
        // Collapse repeated ASCII spaces matching t5_tokenizer.json
        var collapsed = ""
        collapsed.reserveCapacity(s.count)
        var prevSpace = false
        for ch in s {
            if ch == " " {
                if !prevSpace { collapsed.append(" ") }
                prevSpace = true
            } else {
                collapsed.append(ch)
                prevSpace = false
            }
        }
        s = collapsed.trimmingCharacters(in: CharacterSet(charactersIn: " "))
        if s.isEmpty { return "" }
        // Metaspace: replace ' ' with '▁' and prepend '▁' if not already starting with it (prepend_scheme: "first")
        let meta = s.replacingOccurrences(of: " ", with: "\u{2581}")
        return meta.hasPrefix("\u{2581}") ? meta : ("\u{2581}" + meta)
    }

    public func encode(_ text: String) -> [Int32] {
        if text.isEmpty { return [] }
        // Split around added tokens (e.g. <extra_id_0>, </s>, <pad>)
        var out: [Int32] = []
        var idx = text.startIndex
        var bufStart = idx
        func flushNormal(_ end: String.Index) {
            guard bufStart < end else { return }
            let piece = String(text[bufStart..<end])
            let norm = normalize(piece)
            if !norm.isEmpty {
                out.append(contentsOf: viterbiEncode(norm))
            }
        }
        while idx < text.endIndex {
            var matched: (String, Int32)?
            if text[idx] == "<" {
                let rem = text[idx...]
                for entry in addedTokens where rem.hasPrefix(entry.0) {
                    matched = entry
                    break
                }
            }
            if let m = matched {
                flushNormal(idx)
                out.append(m.1)
                idx = text.index(idx, offsetBy: m.0.count)
                bufStart = idx
            } else {
                idx = text.index(after: idx)
            }
        }
        flushNormal(text.endIndex)
        return out
    }

    private func viterbiEncode(_ text: String) -> [Int32] {
        let chars = Array(text)
        let n = chars.count
        guard n > 0 else { return [] }
        // Precompute UTF-8 byte offsets per character
        let bytes = Array(text.utf8)
        var byteOff = [Int](repeating: 0, count: n + 1)
        var pos = 0
        for i in 0..<n {
            byteOff[i] = pos
            pos += String(chars[i]).utf8.count
        }
        byteOff[n] = pos

        let negInf = -1e30
        let unkScore = (scores.min() ?? -10.0) - 10.0
        var best = [Double](repeating: negInf, count: n + 1)
        var prev = [Int](repeating: -1, count: n + 1)
        var bestId = [Int32](repeating: unkId, count: n + 1)
        best[0] = 0.0

        for i in 0..<n {
            if best[i] <= negInf / 2 { continue }
            var matchedAny = false
            var end = i + 1
            while end <= n {
                let blen = byteOff[end] - byteOff[i]
                if blen > maxPieceBytes { break }
                let sub = String(decoding: bytes[byteOff[i]..<byteOff[end]], as: UTF8.self)
                if let (id, sc) = trie[sub] {
                    matchedAny = true
                    let cand = best[i] + sc
                    if cand > best[end] {
                        best[end] = cand
                        prev[end] = i
                        bestId[end] = id
                    }
                }
                end += 1
            }
            if !matchedAny || best[i + 1] <= negInf / 2 {
                let cand = best[i] + unkScore
                if cand > best[i + 1] {
                    best[i + 1] = cand
                    prev[i + 1] = i
                    bestId[i + 1] = unkId
                }
            }
        }

        // Backtrack and merge consecutive UNK tokens (matching SentencePiece/HF Unigram)
        var rev: [Int32] = []
        var cur = n
        while cur > 0 {
            let id = bestId[cur]
            if id == unkId, let last = rev.last, last == unkId {
                // Fuse adjacent UNKs
            } else {
                rev.append(id)
            }
            cur = prev[cur]
        }
        return rev.reversed()
    }
}

/// Exact port of `Tokens.kt` (ComfyUI emphasis, escaping, embedding split, and model templates).
public enum AnimaTokens {
    public struct Result: Sendable {
        public let qwen: [Int32]
        public let t5: [Int32]
        public let t5Weights: [Float]
    }

    public static func encode(text: String, qwen: QwenTokenizer, t5: T5Tokenizer) -> Result {
        var q: [Int32] = []
        var t: [Int32] = []
        var w: [Float] = []
        for (segment, weight) in tokenWeights(escapeImportant(text), current: 1.0) {
            for word in splitEmbeddings(unescapeImportant(segment)) {
                if word.isEmpty { continue }
                q.append(contentsOf: qwen.encode(word))
                let tids = t5.encode(word)
                t.append(contentsOf: tids)
                w.append(contentsOf: repeatElement(weight, count: tids.count))
            }
        }
        t.append(1)
        w.append(1.0)
        return Result(qwen: q, t5: t, t5Weights: w)
    }

    private static func escapeImportant(_ s: String) -> String {
        s.replacingOccurrences(of: "\\)", with: "\u{0}\u{1}")
         .replacingOccurrences(of: "\\(", with: "\u{0}\u{2}")
    }

    private static func unescapeImportant(_ s: String) -> String {
        s.replacingOccurrences(of: "\u{0}\u{1}", with: ")")
         .replacingOccurrences(of: "\u{0}\u{2}", with: "(")
    }

    private static func splitEmbeddings(_ s: String) -> [String] {
        guard let re = try? NSRegularExpression(pattern: "(?<=\\s)embedding:") else { return [s] }
        let ns = s as NSString
        let matches = re.matches(in: s, range: NSRange(location: 0, length: ns.length))
        if matches.isEmpty { return [s] }
        var out: [String] = []
        var start = 0
        for (i, m) in matches.enumerated() {
            let chunk = ns.substring(with: NSRange(location: start, length: m.range.location - start))
            out.append(i == 0 ? chunk : ("embedding:" + chunk))
            start = m.range.location + m.range.length
        }
        out.append("embedding:" + ns.substring(from: start))
        return out
    }

    private static func parseParentheses(_ s: String) -> [String] {
        var result: [String] = []
        var cur = ""
        var nesting = 0
        for ch in s {
            if ch == "(" {
                if nesting == 0 {
                    if !cur.isEmpty { result.append(cur) }
                    cur = "("
                } else {
                    cur.append(ch)
                }
                nesting += 1
            } else if ch == ")" {
                nesting -= 1
                if nesting == 0 {
                    cur.append(")")
                    result.append(cur)
                    cur = ""
                } else {
                    cur.append(ch)
                }
            } else {
                cur.append(ch)
            }
        }
        if !cur.isEmpty { result.append(cur) }
        return result
    }

    private static func tokenWeights(_ s: String, current: Float) -> [(String, Float)] {
        var out: [(String, Float)] = []
        for item in parseParentheses(s) {
            if item.count >= 2 && item.first == "(" && item.last == ")" {
                var x = String(item.dropFirst().dropLast())
                var weight = current * 1.1
                if let colon = x.lastIndex(of: ":"), colon > x.startIndex {
                    let tail = x[x.index(after: colon)...].trimmingCharacters(in: .whitespaces)
                    if let parsed = Float(tail) {
                        weight = parsed
                        x = String(x[..<colon])
                    }
                }
                out.append(contentsOf: tokenWeights(x, current: weight))
            } else {
                out.append((item, current))
            }
        }
        return out
    }
}

public enum KleinTokens {
    public static func encode(_ text: String, qwen: QwenTokenizer) -> [Int32] {
        qwen.encode("<|im_start|>user\n\(text)<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }
}

public enum KreaTokens {
    public static let dropRows = 34
    private static let prefix = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
    private static let suffix = "<|im_end|>\n<|im_start|>assistant\n"

    public static func encode(_ text: String, qwen: QwenTokenizer) -> [Int32] {
        qwen.encode(prefix + text + suffix)
    }
}

public enum QwenImageTokens {
    private static let system = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
    private static let padId: Int32 = 151655
    public static let pictureRows = 576

    public static func encode(_ text: String, edit: Bool, qwen: QwenTokenizer) -> [Int32] {
        let pic = edit ? "<image1><|vision_start|><|image_pad|><|vision_end|>" : ""
        let ids = qwen.encode("\(system)<|im_start|>user\n\(pic)\(text)<|im_end|>\n<|im_start|>assistant\n")
        guard edit else { return ids }
        var out: [Int32] = []
        out.reserveCapacity(ids.count + pictureRows)
        for id in ids {
            if id == padId {
                out.append(contentsOf: repeatElement(padId, count: pictureRows))
            } else {
                out.append(id)
            }
        }
        return out
    }
}
