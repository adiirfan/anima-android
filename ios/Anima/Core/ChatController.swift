import AnimaMetal
import Foundation
import Observation
import UIKit

public struct TurnState: Sendable, Equatable {
    public var convId: String?
    public var phase: String  // idle, waiting, loading, thinking, writing, tool
    public var partialText: String
    public var partialThinking: String

    public static let idle = TurnState(convId: nil, phase: "idle", partialText: "", partialThinking: "")
}

@MainActor
@Observable
public final class ChatController {
    public static let shared = ChatController()

    public let store: ChatStore
    public var turn: TurnState = .idle
    public var changeTick: Int = 0
    public var selectedChatModelId: String {
        didSet {
            UserDefaults.standard.set(selectedChatModelId, forKey: "chatModelId")
            Task.detached(priority: .utility) { AnimaChat.unload() }
        }
    }

    @ObservationIgnored nonisolated(unsafe) private var stopping = false
    @ObservationIgnored private let stopLock = NSLock()
    private var offeredInTurn = false

    private init() {
        let appSup = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        self.store = ChatStore(directory: appSup.appendingPathComponent("Anima/chats", isDirectory: true))
        let saved = UserDefaults.standard.string(forKey: "chatModelId") ?? "smallchat"
        self.selectedChatModelId = (saved == "ling" || saved == "smallchat") ? saved : "smallchat"
    }

    public var isBusy: Bool { turn.phase != "idle" }

    public var activeChatModel: ModelInfo {
        if selectedChatModelId == "ling", ModelDownloader.shared.isInstalled("ling") {
            return ModelCatalog.ling
        }
        if ModelDownloader.shared.isInstalled("smallchat") {
            return ModelCatalog.smallChat
        }
        return selectedChatModelId == "ling" ? ModelCatalog.ling : ModelCatalog.smallChat
    }

    public func modelFileURL(for model: ModelInfo) -> URL {
        let name = model.id == "ling" ? "Ling-3.0-tiny-Q4_0-npu2.gguf" : "Qwen3.5-0.8B-Q8_0.gguf"
        return model.directory.appendingPathComponent(name)
    }

    public func isReady() -> Bool {
        ModelDownloader.shared.isInstalled(activeChatModel.id)
    }

    public func stop() {
        stopLock.lock()
        stopping = true
        stopLock.unlock()
    }

    private nonisolated func isStopping() -> Bool {
        stopLock.lock()
        defer { stopLock.unlock() }
        return stopping
    }

    public func setThinking(convId: String, on: Bool) {
        if var c = store.get(convId) {
            c.thinking = on
            store.save(c)
            changeTick += 1
        }
    }

    @discardableResult
    public func send(convId: String?, text: String, image: UIImage?, thinking: Bool) -> String {
        let id = convId ?? String(UUID().uuidString.prefix(12))
        let msgId = Self.newId()
        var imageFile: String?
        if let image, let data = image.pngData() {
            let name = "\(id)-\(msgId).png"
            try? data.write(to: store.directory.appendingPathComponent(name), options: .atomic)
            imageFile = name
        }
        let prev = store.get(id)
        let firstLine = text.split(separator: "\n", maxSplits: 1).first.map(String.init) ?? ""
        let title = prev?.title ?? (firstLine.isEmpty ? "Picture" : String(firstLine.prefix(40)))
        let updated = Conversation(
            id: id, title: title, updated: Int64(Date().timeIntervalSince1970 * 1000),
            thinking: prev?.thinking ?? thinking,
            msgs: (prev?.msgs ?? []) + [.user(id: msgId, text: text, imageFile: imageFile)]
        )
        store.save(updated)
        changeTick += 1

        stopLock.lock()
        stopping = false
        stopLock.unlock()
        turn = TurnState(convId: id, phase: "waiting", partialText: "", partialThinking: "")

        let modelURL = modelFileURL(for: activeChatModel)
        let useGPU = MetalDrawer.readerUsesGPU()
        Task.detached(priority: .userInitiated) { [weak self] in
            await self?.runTurn(convId: id, modelURL: modelURL, useGPU: useGPU)
        }
        return id
    }

    private func runTurn(convId: String, modelURL: URL, useGPU: Bool) async {
        await ComputeGate.shared.withChat {
            await ForegroundMonitor.shared.waitUntilActive()
            let threads = Int32(min(max(ProcessInfo.processInfo.activeProcessorCount, 2), 6))
            if AnimaChat.loadedPath() != modelURL.path {
                await MainActor.run {
                    self.turn = TurnState(convId: convId, phase: "loading", partialText: "", partialThinking: "")
                }
                do {
                    let useMetalNow = useGPU && MetalDrawer.availableMemoryBytes() >= (modelURL.lastPathComponent.contains("Ling") ? 5_200_000_000 : 1_200_000_000)
                    try AnimaChat.load(ggufPath: modelURL.path, contextSize: 4096, threads: threads, useGPU: useMetalNow)
                } catch {
                    await MainActor.run {
                        self.append(convId, .assistant(id: Self.newId(), text: "Could not start chat model: \(error.localizedDescription)", thinking: ""))
                        self.turn = .idle
                    }
                    return
                }
            }

            await MainActor.run { self.offeredInTurn = false }
            var badInARow = 0
            var queued = false
            var called = false

            for round in 0..<3 {
                guard let conv = store.get(convId) else { break }
                guard let calls = await runRound(convId: convId, conv: conv) else { break }
                if calls.isEmpty { break }
                called = true
                if round == 2 { break }
                let (ok, lastBad) = await MainActor.run { self.handleTools(convId: convId, calls: calls) }
                if ok { queued = true; badInARow = 0 } else { badInARow += 1 }
                if badInARow >= 2 {
                    await MainActor.run {
                        self.append(convId, .assistant(id: Self.newId(), text: "I couldn't queue that picture: \(lastBad)", thinking: ""))
                    }
                    break
                }
                if isStopping() { break }
            }

            if !called && !isStopping() {
                let fallbackQueued = await MainActor.run { self.forgotToDraw(convId: convId) }
                if fallbackQueued { queued = true }
            }
            await MainActor.run {
                if self.offeredInTurn, var c = self.store.get(convId) {
                    c.msgs = ChatTools.settleOffer(msgs: c.msgs, newId: Self.newId)
                    self.store.save(c)
                    self.changeTick += 1
                }
                self.turn = .idle
                if queued { QueueRunner.shared.kick() }
            }
        }
    }

    private func runRound(convId: String, conv: Conversation) async -> [(name: String, argsJson: String)]? {
        let msgsJSON = buildMessagesJSON(conv)
        var text = ""
        var thought = ""
        var calls: [(name: String, argsJson: String)] = []
        await MainActor.run {
            self.turn = TurnState(convId: convId, phase: conv.thinking ? "thinking" : "writing", partialText: "", partialThinking: "")
        }
        do {
            let stream = AnimaChat.complete(
                messagesJSON: msgsJSON,
                toolsJSON: ChatTools.drawToolJSON,
                enableThinking: conv.thinking,
                temperature: 0.2,
                topP: 0.8,
                topK: 20,
                maxTokens: 1024,
                shouldStop: { [weak self] in self?.isStopping() == true }
            )
            for try await ev in stream {
                switch ev {
                case .thinking(let d):
                    thought += d
                    let t = text, th = thought
                    await MainActor.run { self.turn = TurnState(convId: convId, phase: "thinking", partialText: t, partialThinking: th) }
                case .text(let d):
                    text += d
                    let t = text, th = thought
                    await MainActor.run { self.turn = TurnState(convId: convId, phase: "writing", partialText: t, partialThinking: th) }
                case .toolCall(let name, let args):
                    calls.append((name: name, argsJson: args))
                    let t = text, th = thought
                    await MainActor.run { self.turn = TurnState(convId: convId, phase: "tool", partialText: t, partialThinking: th) }
                case .done:
                    break
                }
            }
        } catch {
            let finalText = text.trimmingCharacters(in: .whitespacesAndNewlines)
            await MainActor.run {
                self.append(convId, .assistant(
                    id: Self.newId(),
                    text: finalText.isEmpty ? "Chat stopped answering: \(error.localizedDescription)" : finalText,
                    thinking: thought.trimmingCharacters(in: .whitespacesAndNewlines)
                ))
            }
            return nil
        }
        let cleanText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let cleanThought = thought.trimmingCharacters(in: .whitespacesAndNewlines)
        if !cleanText.isEmpty || !cleanThought.isEmpty {
            await MainActor.run {
                self.append(convId, .assistant(id: Self.newId(), text: cleanText, thinking: cleanThought))
            }
        }
        if isStopping() { return nil }
        return calls
    }

    private func handleTools(convId: String, calls: [(name: String, argsJson: String)]) -> (Bool, String) {
        guard let c = store.get(convId) else { return (false, "") }
        let installed = Set(ModelCatalog.pictureModels.filter { $0.installedVariant() != nil }.map(\.id))
        let lastUser = c.msgs.reversed().compactMap { m -> (String, String?)? in
            if case .user(_, let t, let img) = m { return (t, img) }
            return nil
        }.first
        let named = ChatTools.namedSettings(lastUser?.0 ?? "")
        let target = newestPicture(in: c)
        var anyOK = false
        var lastBad = ""

        for call in calls {
            let callId = "call_" + Self.newId()
            append(convId, .toolCall(id: Self.newId(), callId: callId, name: call.name, argsJson: call.argsJson))
            let resultObj: [String: Any]
            if call.name != "draw_picture" {
                lastBad = "Unknown tool \(call.name); use draw_picture."
                resultObj = ["error": lastBad]
            } else {
                switch ChatTools.checkDraw(argsJson: call.argsJson, noPictureToEdit: target.error, installed: installed) {
                case .ok(let args):
                    switch ChatTools.planDraw(suggested: args.model, edit: args.edit, named: named, installed: installed) {
                    case .queue(let model, let tier, let steps):
                        let jobs = enqueue(convId: convId, args: args, modelOverride: model, sourceFile: args.edit ? target.file : nil, tier: tier, steps: steps)
                        for j in jobs { append(convId, .picture(id: Self.newId(), jobId: j.id)) }
                        anyOK = true
                        resultObj = ["queued": jobs.count, "position": QueueStore.shared.waitingCount()]
                    case .ask(let model, let askM, let askS, let askSt, let tier, let steps):
                        offeredInTurn = true
                        append(convId, .choice(id: Self.newId(), prompt: args.prompt, shape: args.size, count: args.count,
                                               model: model, askModel: askM, askSize: askS, askSteps: askSt, tier: tier, steps: steps))
                        anyOK = true
                        resultObj = ["waiting": "A card under your reply lets the user pick the options and tap Draw."]
                    case .bad(let msg):
                        lastBad = msg
                        resultObj = ["error": msg]
                    }
                case .bad(let msg):
                    lastBad = msg
                    resultObj = ["error": msg]
                }
            }
            let data = (try? JSONSerialization.data(withJSONObject: resultObj)) ?? Data("{}".utf8)
            append(convId, .toolResult(id: Self.newId(), callId: callId, resultJson: String(decoding: data, as: UTF8.self)))
        }
        return (anyOK, lastBad)
    }

    private func newestPicture(in conv: Conversation) -> (file: URL?, error: String?) {
        for m in conv.msgs.reversed() {
            switch m {
            case .user(_, _, let imgFile):
                if let imgFile { return (store.directory.appendingPathComponent(imgFile), nil) }
            case .picture(_, let jobId):
                guard let j = QueueStore.shared.get(jobId) else { continue }
                if j.state == .done, let rf = j.resultFile {
                    return (GalleryStore.directory.appendingPathComponent(rf), nil)
                } else if j.state == .waiting || j.state == .drawing {
                    return (nil, "The newest picture is still drawing; wait until it arrives.")
                }
            default:
                break
            }
        }
        return (nil, "There is no picture in this chat to edit. Ask the user to attach one or draw one first.")
    }

    private func forgotToDraw(convId: String) -> Bool {
        guard let c = store.get(convId),
              let lastUser = c.msgs.reversed().compactMap({ m -> (String, String?)? in
                  if case .user(_, let t, let img) = m { return (t, img) }
                  return nil
              }).first,
              lastUser.1 == nil,
              ChatTools.wantsPicture(lastUser.0) else { return false }
        let words = ChatTools.pictureWords(lastUser.0)
        guard !words.isEmpty else { return false }
        let installed = Set(ModelCatalog.pictureModels.filter { $0.installedVariant() != nil }.map(\.id))
        let lower = lastUser.0.lowercased()
        let shape = (lower.contains("portrait") || lower.contains("tall")) ? "portrait"
            : ((lower.contains("landscape") || lower.contains("wide")) ? "landscape" : "square")
        switch ChatTools.planDraw(suggested: "anima", edit: false, named: ChatTools.namedSettings(lastUser.0), installed: installed) {
        case .queue(let model, let tier, let steps):
            let jobs = enqueue(convId: convId, args: ChatTools.DrawArgs(model: model, prompt: words, size: shape, edit: false, count: 1),
                               modelOverride: model, sourceFile: nil, tier: tier, steps: steps)
            for j in jobs { append(convId, .picture(id: Self.newId(), jobId: j.id)) }
            return true
        case .ask(let model, let askM, let askS, let askSt, let tier, let steps):
            offeredInTurn = true
            append(convId, .choice(id: Self.newId(), prompt: words, shape: shape, count: 1,
                                   model: model, askModel: askM, askSize: askS, askSteps: askSt, tier: tier, steps: steps))
            return false
        case .bad:
            return false
        }
    }

    public func drawChoice(convId: String, msgId: String, model: String, tier: Int, steps: Int) {
        guard var c = store.get(convId),
              let ch = c.msgs.first(where: { $0.id == msgId }),
              case .choice(_, let prompt, let shape, let count, _, _, _, _, _, _) = ch else { return }
        let args = ChatTools.DrawArgs(model: model, prompt: prompt, size: shape, edit: false, count: count)
        let jobs = enqueue(convId: convId, args: args, modelOverride: model, sourceFile: nil, tier: tier, steps: steps)
        let pics = jobs.map { ChatMsg.picture(id: Self.newId(), jobId: $0.id) }
        c.msgs = ChatTools.drawnChoice(msgs: c.msgs, choiceId: msgId, pictures: pics)
        c.updated = Int64(Date().timeIntervalSince1970 * 1000)
        store.save(c)
        changeTick += 1
        QueueRunner.shared.kick()
    }

    private func enqueue(convId: String, args: ChatTools.DrawArgs, modelOverride: String, sourceFile: URL?, tier: Int, steps: Int) -> [Job] {
        let shapeIdx = args.size == "portrait" ? 1 : (args.size == "landscape" ? 2 : 0)
        var out: [Job] = []
        for _ in 0..<args.count {
            let jid = String(UUID().uuidString.prefix(12))
            var copiedSrc: String?
            if let sourceFile {
                let dstName = "\(jid)-src.png"
                let dst = QueueStore.directory.appendingPathComponent(dstName)
                try? FileManager.default.copyItem(at: sourceFile, to: dst)
                copiedSrc = dstName
            }
            let job = Job(
                id: jid, model: modelOverride, prompt: args.prompt,
                seed: Int64.random(in: 0..<1_000_000_000),
                steps: modelOverride == "anima" ? steps : 0,
                tier: modelOverride == "anima" ? tier : 1,
                shape: shapeIdx, sourceFile: copiedSrc, origin: "chat:\(convId)"
            )
            QueueStore.shared.add(job)
            out.append(job)
        }
        return out
    }

    private func buildMessagesJSON(_ conv: Conversation) -> String {
        var arr: [[String: Any]] = [["role": "system", "content": ChatTools.systemPrompt()]]
        for m in conv.msgs {
            switch m {
            case .user(_, let text, let img):
                arr.append(["role": "user", "content": text + (img != nil ? "\n[the user attached a picture]" : "")])
            case .assistant(_, let text, _):
                if !text.isEmpty { arr.append(["role": "assistant", "content": text]) }
            case .toolCall(_, let callId, let name, let args):
                arr.append([
                    "role": "assistant", "content": "",
                    "tool_calls": [["id": callId, "type": "function", "function": ["name": name, "arguments": args]]],
                ])
            case .toolResult(_, let callId, let res):
                arr.append(["role": "tool", "tool_call_id": callId, "content": res])
            case .picture, .choice:
                break
            }
        }
        let data = (try? JSONSerialization.data(withJSONObject: arr)) ?? Data("[]".utf8)
        return String(decoding: data, as: UTF8.self)
    }

    private func append(_ convId: String, _ msg: ChatMsg) {
        guard var c = store.get(convId) else { return }
        c.msgs.append(msg)
        c.updated = Int64(Date().timeIntervalSince1970 * 1000)
        store.save(c)
        changeTick += 1
    }

    private static func newId() -> String {
        String(UUID().uuidString.prefix(8))
    }
}
