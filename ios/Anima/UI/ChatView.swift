import PhotosUI
import SwiftUI
import UIKit

public struct ChatView: View {
    @Environment(\.paper) private var p
    @Environment(\.horizontalSizeClass) private var sizeClass
    let onOpenGallery: () -> Void

    private let chat = ChatController.shared
    private let queue = QueueStore.shared
    private let runner = QueueRunner.shared
    private let gallery = GalleryStore.shared

    @State private var convId: String? = UserDefaults.standard.string(forKey: "lastConvId")
    @State private var showHistorySheet = false
    @State private var inputText = ""
    @State private var newThinking = false
    @State private var attachedImage: UIImage?
    @State private var photoItem: PhotosPickerItem?
    @State private var showRename = false
    @State private var renameText = ""
    @State private var showModels = false
    @State private var detailEntry: GalleryEntry?
    @FocusState private var composerFocused: Bool

    private var conversations: [Conversation] {
        _ = chat.changeTick
        return chat.store.list()
    }
    private var currentConv: Conversation? {
        _ = chat.changeTick
        return convId.flatMap { chat.store.get($0) }
    }

    public var body: some View {
        let wide = sizeClass == .regular
        ZStack {
            GlassCanvasBackground()
            if !chat.isReady() {
                VStack(alignment: .leading, spacing: 14) {
                    PaperCard {
                        VStack(alignment: .leading, spacing: 12) {
                            Text("Chat needs \(chat.activeChatModel.title)")
                                .font(p.appFont(size: 18, weight: .semibold)).foregroundStyle(p.text)
                            Text(chat.activeChatModel.about)
                                .font(p.appFont(size: 14)).foregroundStyle(p.muted)
                            BigButton("Download Chat Model", systemImage: "arrow.down.circle") {
                                showModels = true
                            }
                        }
                    }
                    Spacer()
                }
                .padding(20)
            } else if wide {
                HStack(spacing: 0) {
                    chatListContent
                        .frame(width: 280)
                    Rectangle().fill(p.divider).frame(width: 0.7)
                    conversationPane(wide: true)
                }
            } else {
                conversationPane(wide: false)
            }
        }
        .navigationTitle(currentConv?.title ?? "Chat")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            if chat.isReady() {
                if !wide {
                    ToolbarItem(placement: .topBarLeading) {
                        Button { showHistorySheet = true } label: {
                            Image(systemName: "clock.arrow.circlepath")
                        }
                    }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button { selectConv(nil) } label: {
                        Image(systemName: "square.and.pencil")
                    }
                    .disabled(chat.isBusy)

                    Menu {
                        Button("Rename") {
                            renameText = currentConv?.title ?? ""
                            showRename = true
                        }
                        .disabled(currentConv == nil)
                        Button("Delete chat", role: .destructive) {
                            if let c = currentConv {
                                chat.store.delete(c.id)
                                chat.changeTick += 1
                                selectConv(nil)
                            }
                        }
                        .disabled(currentConv == nil || (chat.isBusy && chat.turn.convId == convId))
                    } label: {
                        Image(systemName: "ellipsis.circle")
                    }
                }
            }
        }
        .sheet(isPresented: $showHistorySheet) {
            NavigationStack {
                ZStack {
                    GlassCanvasBackground()
                    chatListContent
                }
                .navigationTitle("Chats")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .topBarLeading) {
                        Button("Done") { showHistorySheet = false }
                    }
                    ToolbarItem(placement: .topBarTrailing) {
                        Button {
                            selectConv(nil)
                        } label: {
                            Image(systemName: "plus")
                        }
                        .disabled(chat.isBusy)
                    }
                }
            }
            .environment(\.paper, p)
        }
        .navigationDestination(isPresented: $showModels) {
            ModelsView()
        }
        .navigationDestination(item: $detailEntry) { entry in
            PictureDetailView(
                entry: entry,
                onUsePrompt: { _ in onOpenGallery() },
                onDeleted: { detailEntry = nil }
            )
        }
        .onChange(of: photoItem) { _, item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let img = UIImage(data: data) { attachedImage = img }
            }
        }
        .alert("Rename chat", isPresented: $showRename) {
            TextField("Title", text: $renameText)
            Button("Save") {
                if let c = currentConv {
                    chat.store.rename(c.id, title: renameText.isEmpty ? c.title : renameText)
                    chat.changeTick += 1
                }
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    private func selectConv(_ id: String?) {
        convId = id
        UserDefaults.standard.set(id, forKey: "lastConvId")
        showHistorySheet = false
    }

    private var chatListContent: some View {
        Group {
            if conversations.isEmpty {
                VStack(spacing: 8) {
                    Spacer()
                    Image(systemName: "bubble.left.and.bubble.right")
                        .font(.system(size: 32))
                        .foregroundStyle(p.muted)
                    Text("No chats yet.")
                        .font(p.appFont(size: 14))
                        .foregroundStyle(p.muted)
                    Spacer()
                }
            } else {
                ScrollView {
                    LazyVStack(spacing: 6) {
                        ForEach(conversations) { c in
                            HStack {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(c.title)
                                        .font(p.appFont(size: 15, weight: .medium))
                                        .foregroundStyle(p.text)
                                        .lineLimit(1)
                                    Text(Date(timeIntervalSince1970: Double(c.updated) / 1000.0).formatted(date: .abbreviated, time: .shortened))
                                        .font(p.appFont(size: 12))
                                        .foregroundStyle(p.muted)
                                }
                                Spacer()
                                Button {
                                    chat.store.delete(c.id)
                                    chat.changeTick += 1
                                    if c.id == convId { selectConv(nil) }
                                } label: {
                                    Image(systemName: "trash")
                                        .foregroundStyle(p.muted)
                                        .frame(width: 34, height: 34)
                                }
                                .buttonStyle(.plain)
                                .disabled(chat.isBusy && chat.turn.convId == c.id)
                            }
                            .padding(.horizontal, 12)
                            .padding(.vertical, 10)
                            .background(c.id == convId ? p.soft : p.card, in: RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
                            .contentShape(Rectangle())
                            .onTapGesture { selectConv(c.id) }
                        }
                    }
                    .padding(12)
                }
            }
        }
    }

    private func conversationPane(wide: Bool) -> some View {
        let conv = currentConv
        let mine = chat.isBusy && chat.turn.convId == convId
        let thinking = conv?.thinking ?? newThinking
        let status: String = switch chat.turn.phase {
        case "waiting": "Waiting for the current picture…"
        case "loading": "Loading \(chat.activeChatModel.title)…"
        case "thinking": "Thinking…"
        case "tool": "Adding pictures…"
        case "writing": "Writing…"
        default: ""
        }

        return VStack(spacing: 0) {
            let msgs = conv?.msgs ?? []
            if msgs.isEmpty && !mine {
                Spacer()
                VStack(spacing: 10) {
                    Image(systemName: "sparkles")
                        .font(.system(size: 32))
                        .foregroundStyle(p.accent)
                    Text("Ready when you are.")
                        .font(p.appFont(size: 22, weight: .semibold))
                        .foregroundStyle(p.text)
                    Text("Ask for a picture, like \"draw an anime girl in the rain\", or chat normally.")
                        .font(p.appFont(size: 13))
                        .foregroundStyle(p.muted)
                        .multilineTextAlignment(.center)
                }
                .padding(32)
                Spacer()
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 10) {
                            ForEach(msgs) { m in
                                messageRow(m, convId: conv?.id ?? "")
                            }
                            if mine {
                                if !chat.turn.partialText.isEmpty || !chat.turn.partialThinking.isEmpty {
                                    ReplyBubbleView(text: chat.turn.partialText, thinking: chat.turn.partialThinking, showCopy: false)
                                } else {
                                    HStack(spacing: 8) {
                                        ProgressView().controlSize(.small)
                                        Text(status.isEmpty ? "Working…" : status)
                                            .font(p.appFont(size: 13))
                                            .foregroundStyle(p.muted)
                                    }
                                    .padding(.horizontal, 14)
                                    .padding(.vertical, 10)
                                    .background(p.card, in: RoundedRectangle(cornerRadius: p.corner(18), style: .continuous))
                                }
                            }
                            Color.clear.frame(height: 1).id("bottom")
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .onChange(of: msgs.count) { _, _ in
                        withAnimation(.easeOut(duration: 0.15)) { proxy.scrollTo("bottom", anchor: .bottom) }
                    }
                    .onChange(of: chat.turn.partialText.count / 24) { _, _ in
                        proxy.scrollTo("bottom", anchor: .bottom)
                    }
                }
            }

            if let img = attachedImage {
                HStack {
                    ZStack(alignment: .topTrailing) {
                        Image(uiImage: img)
                            .resizable()
                            .scaledToFill()
                            .frame(width: 56, height: 56)
                            .clipShape(RoundedRectangle(cornerRadius: p.corner(12), style: .continuous))
                        Button { attachedImage = nil; photoItem = nil } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.white, .black.opacity(0.65))
                        }
                        .offset(x: 4, y: -4)
                    }
                    Spacer()
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 6)
            }

            composerBar(mine: mine, thinking: thinking, conv: conv)
        }
    }

    private func composerBar(mine: Bool, thinking: Bool, conv: Conversation?) -> some View {
        let shape = RoundedRectangle(cornerRadius: p.corner(24), style: .continuous)
        let inner = VStack(alignment: .leading, spacing: 6) {
            TextField("Message", text: $inputText, axis: .vertical)
                .lineLimit(1...6)
                .focused($composerFocused)
                .font(p.appFont(size: 16))
                .foregroundStyle(p.text)
            HStack(spacing: 6) {
                PhotosPicker(selection: $photoItem, matching: .images) {
                    Image(systemName: "plus")
                        .font(.system(size: 18, weight: .medium))
                        .foregroundStyle(p.muted)
                        .frame(width: 34, height: 34)
                }
                .disabled(chat.isBusy)

                Button {
                    if let conv { chat.setThinking(convId: conv.id, on: !thinking) }
                    else { newThinking.toggle() }
                } label: {
                    Image(systemName: "brain")
                        .font(.system(size: 16))
                        .foregroundStyle(thinking ? p.accent : p.muted)
                        .frame(width: 34, height: 34)
                }
                .disabled(chat.isBusy)

                Menu {
                    Button("Qwen3.5 0.8B (0.8 GB)") { chat.selectedChatModelId = "smallchat" }
                    Button("Ling-3.0-tiny (4.5 GB)") { chat.selectedChatModelId = "ling" }
                } label: {
                    Text(chat.selectedChatModelId == "ling" ? "Ling ▾" : "Qwen3.5 ▾")
                        .font(p.appFont(size: 12, weight: .semibold))
                        .foregroundStyle(p.text)
                        .padding(.horizontal, 10)
                        .frame(height: 28)
                        .background(p.well, in: Capsule())
                }
                Spacer()
                if mine {
                    Button { chat.stop() } label: {
                        Image(systemName: "stop.fill")
                            .font(.system(size: 14))
                            .foregroundStyle(.white)
                            .frame(width: 36, height: 36)
                            .background(p.bad, in: Circle())
                    }
                } else {
                    let canSend = !chat.isBusy && (!inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || attachedImage != nil)
                    Button {
                        composerFocused = false
                        let id = chat.send(
                            convId: convId,
                            text: inputText.trimmingCharacters(in: .whitespacesAndNewlines),
                            image: attachedImage,
                            thinking: thinking
                        )
                        selectConv(id)
                        inputText = ""
                        attachedImage = nil
                        photoItem = nil
                    } label: {
                        Image(systemName: "arrow.up")
                            .font(.system(size: 15, weight: .bold))
                            .foregroundStyle(canSend ? p.onAccent : p.muted)
                            .frame(width: 36, height: 36)
                            .background(canSend ? p.accent : p.line, in: Circle())
                    }
                    .disabled(!canSend)
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)

        return Group {
            if p.isGlass {
                inner.animaGlass(shape)
            } else {
                inner
                    .background(p.card, in: shape)
                    .overlay(shape.stroke(p.line, lineWidth: 1))
            }
        }
        .padding(.horizontal, 12)
        .padding(.bottom, 8)
    }

    @ViewBuilder
    private func messageRow(_ m: ChatMsg, convId: String) -> some View {
        switch m {
        case .user(_, let text, let imgFile):
            HStack {
                Spacer(minLength: 44)
                VStack(alignment: .trailing, spacing: 6) {
                    if let imgFile {
                        AsyncLocalImage(
                            url: chat.store.directory.appendingPathComponent(imgFile),
                            maxPixel: 420,
                            contentMode: .fill
                        )
                        .frame(width: 140, height: 140)
                        .clipShape(RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
                    }
                    if !text.isEmpty {
                        Text(text)
                            .font(p.appFont(size: 15))
                            .foregroundStyle(p.onAccent)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 10)
                            .background(p.accent, in: RoundedRectangle(cornerRadius: p.corner(18), style: .continuous))
                    }
                }
            }
        case .assistant(_, let text, let thinking):
            ReplyBubbleView(text: text, thinking: thinking, showCopy: true)
        case .toolCall(_, _, _, let args):
            HStack(spacing: 6) {
                Image(systemName: "paintbrush.pointed").font(.system(size: 12)).foregroundStyle(p.muted)
                Text(args).font(p.appFont(size: 12)).foregroundStyle(p.muted).lineLimit(2)
            }
        case .toolResult(_, _, let res):
            if let data = res.data(using: .utf8),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let err = obj["error"] as? String, !err.isEmpty {
                Text("Not queued: \(err)").font(p.appFont(size: 12)).foregroundStyle(p.bad)
            }
        case .picture(_, let jobId):
            chatPictureCard(jobId: jobId)
        case .choice(let id, let prompt, _, _, let model, let askM, let askS, let askSt, let tier, let steps):
            ChoiceCardView(convId: convId, msgId: id, prompt: prompt, initialModel: model,
                           askModel: askM, askSize: askS, askSteps: askSt, initialTier: tier, initialSteps: steps)
        }
    }

    @ViewBuilder
    private func chatPictureCard(jobId: String) -> some View {
        let j = queue.get(jobId)
        let entry = j?.resultFile.flatMap { fn in gallery.entries.first { $0.fileName == fn } }
        PaperCard(padding: EdgeInsets(top: 10, leading: 10, bottom: 10, trailing: 10)) {
            if let entry {
                VStack(alignment: .leading, spacing: 8) {
                    AsyncLocalImage(url: entry.fileURL, maxPixel: 640, contentMode: .fit)
                        .frame(maxWidth: .infinity)
                        .clipShape(RoundedRectangle(cornerRadius: p.corner(12), style: .continuous))
                        .onTapGesture { detailEntry = entry }
                    Text(entry.prompt).font(p.appFont(size: 12)).foregroundStyle(p.muted).lineLimit(3)
                    Text("\(j?.modelDisplayName ?? "Picture") · \(entry.width)×\(entry.height)")
                        .font(p.appFont(size: 12, weight: .semibold)).foregroundStyle(p.text)
                }
            } else {
                let msg: String = switch j?.state {
                case .waiting: "Waiting in queue…"
                case .drawing: runner.activeJobId == jobId && !runner.activeProgressText.isEmpty ? runner.activeProgressText : "Drawing…"
                case .failed: "Failed · \(j?.error ?? "")"
                case .cancelled: "Cancelled"
                default: "Loading…"
                }
                HStack(spacing: 8) {
                    if j?.state == .waiting || j?.state == .drawing { ProgressView().controlSize(.small) }
                    Text(msg).font(p.appFont(size: 13)).foregroundStyle(j?.state == .failed ? p.bad : p.muted)
                    Spacer()
                    if let j, j.state == .failed || j.state == .cancelled {
                        Button("Retry") {
                            queue.update(j.id) { var c = $0; c.state = .waiting; c.error = nil; c.tries = 0; return c }
                            runner.kick()
                        }.font(p.appFont(size: 12, weight: .semibold)).foregroundStyle(p.link)
                    }
                }
            }
        }
        .frame(maxWidth: 260, alignment: .leading)
    }
}

private struct ReplyBubbleView: View {
    @Environment(\.paper) private var p
    let text: String
    let thinking: String
    let showCopy: Bool
    @State private var showThought = false

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if !thinking.isEmpty {
                Button { showThought.toggle() } label: {
                    Text(showThought ? "Thought ▾" : "Thought ▸")
                        .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                }.buttonStyle(.plain)
                if showThought {
                    Text(thinking).font(p.appFont(size: 12)).foregroundStyle(p.muted)
                        .padding(.leading, 8)
                }
            }
            if !text.isEmpty {
                let md = (try? AttributedString(markdown: text, options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace))) ?? AttributedString(text)
                Text(md).font(p.appFont(size: 15)).foregroundStyle(p.text)
                    .textSelection(.enabled)
                    .padding(.horizontal, 14).padding(.vertical, 10)
                    .background(p.card, in: RoundedRectangle(cornerRadius: p.corner(18), style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: p.corner(18), style: .continuous).stroke(p.cardLine, lineWidth: 0.7))
                if showCopy {
                    Button { UIPasteboard.general.string = text } label: {
                        Image(systemName: "doc.on.doc").font(.system(size: 13)).foregroundStyle(p.muted)
                            .frame(width: 28, height: 28)
                    }.buttonStyle(.plain)
                }
            }
        }
    }
}

private struct ChoiceCardView: View {
    @Environment(\.paper) private var p
    let convId: String
    let msgId: String
    let prompt: String
    let initialModel: String
    let askModel: Bool
    let askSize: Bool
    let askSteps: Bool
    let initialTier: Int
    let initialSteps: Int

    @State private var model: String = ""
    @State private var tier = 0
    @State private var steps = 4
    @State private var sent = false

    var body: some View {
        let installed = ModelCatalog.pictureModels.filter { ["anima", "qwen", "klein"].contains($0.id) && ModelDownloader.shared.isInstalled($0.id) }
        let stepChoices = [4, 6, 8]
        PaperCard(padding: EdgeInsets(top: 14, leading: 14, bottom: 14, trailing: 14)) {
            VStack(alignment: .leading, spacing: 8) {
                Text("Draw this?").font(p.appFont(size: 15, weight: .semibold)).foregroundStyle(p.text)
                Text(prompt).font(p.appFont(size: 13)).foregroundStyle(p.muted).lineLimit(3)
                if askModel && installed.count > 1 {
                    Text("Model").font(p.appFont(size: 13, weight: .medium)).foregroundStyle(p.text)
                    PillChoices(installed.map(\.title), selected: installed.firstIndex { $0.id == model } ?? 0, enabled: !sent) {
                        model = installed[$0].id
                    }
                }
                if model == "anima" && askSize {
                    Text("Size").font(p.appFont(size: 13, weight: .medium)).foregroundStyle(p.text)
                    PillChoices(DrawSettings.sizeTiers, selected: tier, enabled: !sent) { tier = $0 }
                }
                if model == "anima" && askSteps {
                    Text("Steps").font(p.appFont(size: 13, weight: .medium)).foregroundStyle(p.text)
                    PillChoices(stepChoices.map { "\($0)" }, selected: stepChoices.firstIndex(of: steps) ?? 0, enabled: !sent) {
                        steps = stepChoices[$0]
                    }
                }
                BigButton("Draw", systemImage: "sparkles", enabled: !sent) {
                    sent = true
                    ChatController.shared.drawChoice(convId: convId, msgId: msgId, model: model, tier: tier, steps: steps)
                }
            }
        }
        .frame(maxWidth: 300, alignment: .leading)
        .onAppear {
            model = initialModel
            tier = initialTier
            steps = initialSteps
        }
    }
}
