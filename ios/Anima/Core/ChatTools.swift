import Foundation

/// Exact Swift port of `ChatTools.kt` — OpenAI tool schema, argument validation,
/// user-intent extraction, `planDraw`, `settleOffer`, and `drawnChoice`.
public enum ChatTools {
    public static let drawToolJSON = """
    [{"type":"function","function":{"name":"draw_picture","description":"Draw pictures on this phone. They are added to the picture queue and appear in the chat when finished.","parameters":{"type":"object","properties":{"model":{"type":"string","enum":["anima","qwen"],"description":"anima: anime and illustration. qwen: photos, realistic scenes, text in pictures, and every edit."},"prompt":{"type":"string","description":"For anima: comma-separated tags (e.g. '1girl, solo, silver hair, rain, night'). For qwen: one full descriptive sentence or two. For an edit: the change to make, as an instruction."},"size":{"type":"string","enum":["square","portrait","landscape"]},"edit":{"type":"boolean","description":"true to change the newest picture in this chat instead of drawing a new one."},"count":{"type":"integer","minimum":1,"maximum":4}},"required":["model","prompt"]}}}]
    """

    public static let offerLine = "Pick the options on the card above, then tap Draw."

    public struct DrawArgs: Sendable, Equatable {
        public let model: String
        public let prompt: String
        public let size: String
        public let edit: Bool
        public let count: Int
    }

    public enum ToolCheck: Sendable, Equatable {
        case ok(DrawArgs)
        case bad(String)
    }

    public struct Named: Sendable, Equatable {
        public let model: String?
        public let tier: Int?
        public let steps: Int?
    }

    public enum DrawPlan: Sendable, Equatable {
        case queue(model: String, tier: Int, steps: Int)
        case ask(model: String, askModel: Bool, askSize: Bool, askSteps: Bool, tier: Int, steps: Int)
        case bad(String)
    }

    public static func systemPrompt() -> String {
        """
        You are the assistant inside Anima, an app that draws pictures on this phone. Keep replies short and friendly.
        Call draw_picture only when the user asks for a picture or a change to one; for greetings, questions and conversation just answer in words, never drawing one as an example. Choose the model yourself: "anima" for anime, manga and illustration; "qwen" (Qwen-Image) for photos, realistic scenes and text inside pictures. If the user names a model, use that one. Write the prompt in that model's style: tags for anima, full sentences for qwen.
        After the tool answers, tell the user in one sentence that the pictures are on their way. You cannot see pictures; the picture is passed to the editing model as it is.
        """
    }

    public static func checkDraw(argsJson: String, noPictureToEdit: String?, installed: Set<String>) -> ToolCheck {
        guard let data = argsJson.data(using: .utf8),
              let o = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return .bad("The arguments were not valid JSON.")
        }
        let edit = (o["edit"] as? Bool) ?? false
        let rawModel = (o["model"] as? String) ?? ""
        let model = edit ? (installed.contains("klein") ? "klein" : rawModel) : rawModel
        if !["anima", "qwen", "klein"].contains(model) {
            return .bad("model must be \"anima\" or \"qwen\".")
        }
        if !installed.contains(model) {
            return .bad("The \(model) model is not downloaded on this phone. Tell the user to download it in Models.")
        }
        let prompt = ((o["prompt"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if prompt.isEmpty { return .bad("prompt is empty.") }
        if edit, let noPic = noPictureToEdit { return .bad(noPic) }
        let rawSize = (o["size"] as? String) ?? "square"
        let size = ["square", "portrait", "landscape"].contains(rawSize) ? rawSize : "square"
        let count = min(max((o["count"] as? Int) ?? 1, 1), 4)
        return .ok(DrawArgs(model: model, prompt: prompt, size: size, edit: edit, count: count))
    }

    private static func matches(_ pattern: String, in text: String, options: NSRegularExpression.Options = [.caseInsensitive]) -> Bool {
        guard let re = try? NSRegularExpression(pattern: pattern, options: options) else { return false }
        let ns = text as NSString
        return re.firstMatch(in: text, range: NSRange(location: 0, length: ns.length)) != nil
    }

    public static func namedSettings(_ text: String) -> Named {
        let model: String?
        if matches("\\b(qwen|noct\\s?q)\\b", in: text) { model = "qwen" }
        else if matches("\\banima\\b", in: text) { model = "anima" }
        else if matches("\\bklein\\b", in: text) { model = "klein" }
        else { model = nil }

        let tier: Int?
        if matches("\\b768\\b|\\b(large|big|bigger|larger|full|high)[- ]?(size|sized|picture|image|version|res|resolution)\\b|\\bhd\\b", in: text) {
            tier = 1
        } else if matches("\\b512\\b|\\bsmall[- ]?(size|sized|picture|image|version)\\b", in: text) {
            tier = 0
        } else {
            tier = nil
        }

        var steps: Int?
        if let re = try? NSRegularExpression(pattern: "\\b(\\d{1,3})\\s*steps?\\b", options: [.caseInsensitive]) {
            let ns = text as NSString
            if let m = re.firstMatch(in: text, range: NSRange(location: 0, length: ns.length)), m.numberOfRanges >= 2 {
                let raw = ns.substring(with: m.range(at: 1))
                if let n = Int(raw), n > 0 { steps = min(n, 30) }
            }
        }
        return Named(model: model, tier: tier, steps: steps)
    }

    public static func wantsPicture(_ text: String) -> Bool {
        if matches("^\\s*(how|what|why|which|who|where|when|is|are|do|does)\\b", in: text) { return false }
        return matches("^\\s*(please\\s+)?((can|could|would)\\s+you\\s+)?(please\\s+)?(draw|paint|sketch|illustrate)\\b", in: text)
            || matches("\\b(make|create|generate|give me|show me|draw)\\b.{0,40}\\b(picture|image|drawing|illustration|photo|pic|wallpaper)s?\\b", in: text)
            || matches("\\b(picture|image|photo|drawing|illustration)s?\\s+of\\b", in: text)
    }

    public static func pictureWords(_ text: String) -> String {
        var w = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if let re = try? NSRegularExpression(
            pattern: "^\\s*(please\\s+)?((can|could|would)\\s+you\\s+)?(please\\s+)?(draw|paint|sketch|illustrate|make|create|generate|give|show)\\s+(me\\s+)?((a|an|the|some)\\s+)?((picture|image|drawing|illustration|photo|pic)s?\\s+of\\s+)?((a|an|the|some)\\s+)?",
            options: [.caseInsensitive]
        ) {
            let ns = w as NSString
            if let m = re.firstMatch(in: w, range: NSRange(location: 0, length: ns.length)) {
                w = ns.replacingCharacters(in: m.range, with: "")
            }
        }
        if let re = try? NSRegularExpression(pattern: "[\\s,]*(please)?[\\s?.!]*$", options: [.caseInsensitive]) {
            let ns = w as NSString
            if let m = re.firstMatch(in: w, range: NSRange(location: 0, length: ns.length)) {
                w = ns.replacingCharacters(in: m.range, with: "")
            }
        }
        w = w.trimmingCharacters(in: .whitespacesAndNewlines)
        if w.lowercased() == "something" || w.lowercased() == "anything" { return "" }
        return w
    }

    public static func planDraw(suggested: String, edit: Bool, named: Named, installed: Set<String>) -> DrawPlan {
        if edit {
            if installed.contains("klein") { return .queue(model: "klein", tier: 1, steps: 8) }
            return .bad("Edits from chat require FLUX.2 klein 4B, which is not downloaded yet.")
        }
        let have = ["anima", "qwen", "klein"].filter { installed.contains($0) }
        if have.isEmpty {
            return .bad("No picture model is downloaded on this phone. Download Anima or another model in Settings > Model management.")
        }
        if let nm = named.model, !have.contains(nm) {
            return .bad("The \(nm) model is not downloaded on this phone.")
        }
        let model = named.model ?? (have.contains(suggested) ? suggested : have[0])
        let askModel = named.model == nil && have.count > 1
        let askSize = named.tier == nil
        let askSteps = named.steps == nil
        let tier = named.tier ?? 0
        let steps = named.steps ?? 4
        if !askModel && (model != "anima" || (!askSize && !askSteps)) {
            return .queue(model: model, tier: model == "anima" ? tier : 1, steps: model == "anima" ? steps : 8)
        }
        return .ask(model: model, askModel: askModel, askSize: askSize, askSteps: askSteps, tier: tier, steps: steps)
    }

    public static func settleOffer(msgs: [ChatMsg], newId: () -> String) -> [ChatMsg] {
        guard let i = msgs.lastIndex(where: { if case .choice = $0 { return true }; return false }) else { return msgs }
        let tail = msgs[(i + 1)...].filter { if case .assistant = $0 { return false }; return true }
        return Array(msgs[...i]) + tail + [.assistant(id: newId(), text: offerLine, thinking: "")]
    }

    public static func drawnChoice(msgs: [ChatMsg], choiceId: String, pictures: [ChatMsg]) -> [ChatMsg] {
        guard let i = msgs.firstIndex(where: { $0.id == choiceId }) else { return msgs }
        let turnEnd = msgs[(i + 1)...].firstIndex(where: { if case .user = $0 { return true }; return false }) ?? msgs.count
        let offerIdx = ((i + 1)..<turnEnd).first { idx in
            if case .assistant(_, let txt, _) = msgs[idx] { return txt == offerLine }
            return false
        }
        var out: [ChatMsg] = []
        for (k, m) in msgs.enumerated() {
            if k == i { out.append(contentsOf: pictures) }
            else if k == offerIdx { continue }
            else { out.append(m) }
        }
        return out
    }
}
