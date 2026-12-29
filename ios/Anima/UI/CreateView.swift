import AVKit
import PhotosUI
import SwiftUI
import UIKit

@MainActor
@Observable
public final class CreateViewModel {
    public var modelId: String {
        didSet { UserDefaults.standard.set(modelId, forKey: "createModelId") }
    }
    public var prompts: [String: String]
    public var tier: Int {
        didSet { UserDefaults.standard.set(tier, forKey: "createTier") }
    }
    public var shape: Int {
        didSet { UserDefaults.standard.set(shape, forKey: "createShape") }
    }
    public var seed: Int64 = Int64.random(in: 0..<1_000_000_000)
    public var seedLocked = false
    public var stepsAnima = 8
    public var otherSteps: [String: Int] = [:]
    public var sampler = ""
    public var scheduler = ""
    public var advancedOpen = false
    public var sourceImage: UIImage?
    public var lorasFor: [String: [LoraUse]] = [:]
    public var status = ""
    public var shownJobId: String?
    public var resultEntry: GalleryEntry?

    public init() {
        self.modelId = UserDefaults.standard.string(forKey: "createModelId") ?? "anima"
        self.tier = min(max(UserDefaults.standard.integer(forKey: "createTier"), 0), 1)
        self.shape = min(max(UserDefaults.standard.integer(forKey: "createShape"), 0), 2)
        let defaults: [String: String] = [
            "anima": "masterpiece, best quality, safe, 1girl, solo, long hair, smile, cherry blossoms, outdoors",
            "klein": "a cozy coffee shop interior with plants, warm light, people chatting, film photography",
            "krea": "a red fox sitting in fresh snow, morning light, photo",
            "qwen": "A digital painting of a knight in silver armor holding a glowing sword in a dark forest, dramatic lighting.",
            "fibo": "Make the sky stormy and dark",
            "moss": "A lighthouse on a rocky cliff at sunset, waves crashing below, warm golden light.",
            "wan": "She smiles and turns her head slowly toward the camera, her hair moving in a light breeze.",
        ]
        var loaded: [String: String] = [:]
        for (k, v) in defaults {
            loaded[k] = UserDefaults.standard.string(forKey: "prompt_\(k)") ?? v
        }
        self.prompts = loaded
    }

    public var currentPrompt: String {
        get { prompts[modelId] ?? "" }
        set {
            prompts[modelId] = newValue
            UserDefaults.standard.set(newValue, forKey: "prompt_\(modelId)")
        }
    }

    public func loras(for m: String) -> [LoraUse] { lorasFor[m] ?? [] }
    public func setLoRAs(_ list: [LoraUse], for m: String) { lorasFor[m] = list }

    public func stepsNow(modelDir: URL?) -> Int {
        if modelId == "anima" { return stepsAnima }
        return otherSteps[modelId] ?? DrawSettings.usual(model: modelId, modelDir: modelDir).steps
    }

    public func applyGalleryEntry(_ e: GalleryEntry) {
        currentPrompt = e.prompt
        seed = e.seed
        seedLocked = true
        if modelId == "anima" { stepsAnima = min(max(e.steps, 1), Sampling.maxSteps) }
        else if e.steps > 0 { otherSteps[modelId] = min(max(e.steps, 1), Sampling.maxSteps) }
        sampler = e.sampler
        scheduler = e.scheduler
        let mine = Set(LoRAStore.forModel(modelId).map(\.file))
        setLoRAs(Array(e.loras.filter { mine.contains($0.name) }.prefix(DrawSettings.maxLoRAs)), for: modelId)
        if let idx = DrawSettings.sizeIndex(width: e.width, height: e.height) {
            tier = idx.0; shape = idx.1
        }
    }

    public func enqueue() {
        let jid = String(UUID().uuidString.prefix(12))
        var srcName: String?
        if DrawSettings.takesPicture(model: modelId), let img = sourceImage, let data = img.pngData() {
            let name = "\(jid)-src.png"
            try? data.write(to: QueueStore.directory.appendingPathComponent(name), options: .atomic)
            srcName = name
        }
        let jobSteps = modelId == "anima" ? stepsAnima : (otherSteps[modelId] ?? 0)
        let job = Job(
            id: jid, model: modelId, prompt: currentPrompt, seed: seed, steps: jobSteps,
            tier: modelId == "klein" ? 1 : tier, shape: shape, sourceFile: srcName,
            origin: "create", sampler: sampler, scheduler: scheduler, loras: loras(for: modelId)
        )
        QueueStore.shared.add(job)
        QueueRunner.shared.kick()
        if !seedLocked { seed = Int64.random(in: 0..<1_000_000_000) }
        status = "Added to the queue"
    }
}

public struct CreateView: View {
    @Environment(\.paper) private var p
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Bindable var vm: CreateViewModel
    let onOpenQueue: () -> Void
    let onOpenGallery: () -> Void

    private let queue = QueueStore.shared
    private let runner = QueueRunner.shared
    private let gallery = GalleryStore.shared
    private let downloader = ModelDownloader.shared

    @State private var pickedPhotoItem: PhotosPickerItem?
    @State private var availableLoRAs: [StoredLoRA] = []
    @State private var streamPref = MetalDrawer.streamPreference().rawValue
    @State private var seedText = ""
    @State private var saveMsg = ""
    @State private var detailEntry: GalleryEntry?
    @State private var showModels = false
    @State private var showLoRAs = false
    @FocusState private var promptFocused: Bool

    private var modelInfo: ModelInfo { ModelCatalog.byId(vm.modelId) ?? ModelCatalog.anima }
    private var isInstalled: Bool { downloader.isInstalled(modelInfo.id) }
    private var isBig: Bool { DrawSettings.bigModels.contains(vm.modelId) }
    private var takesPic: Bool { DrawSettings.takesPicture(model: vm.modelId) }
    private var needsPic: Bool { DrawSettings.needsPicture.contains(vm.modelId) }

    public var body: some View {
        let wide = sizeClass == .regular
        ZStack {
            GlassCanvasBackground()
            Group {
                if wide {
                    HStack(alignment: .top, spacing: 0) {
                        ScrollView {
                            VStack(spacing: 12) {
                                controlsCard
                                if isInstalled { drawButton }
                            }
                            .padding(16)
                        }
                        .scrollDismissesKeyboard(.interactively)
                        .frame(width: 360)

                        ScrollView {
                            VStack(spacing: 14) {
                                if isInstalled { resultSection }
                                if vm.resultEntry == nil {
                                    Text("Your finished picture appears here.")
                                        .font(p.appFont(size: 13))
                                        .foregroundStyle(p.muted)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                }
                                recentStrip(count: 5)
                            }
                            .padding(16)
                        }
                    }
                } else {
                    ScrollView {
                        VStack(spacing: 14) {
                            controlsCard
                            recentStrip(count: 4)
                            if isInstalled { resultSection }
                            Spacer().frame(height: 12)
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 8)
                    }
                    .scrollDismissesKeyboard(.interactively)
                    .safeAreaInset(edge: .bottom) {
                        if isInstalled && !promptFocused {
                            drawButton
                                .padding(.horizontal, 16)
                                .padding(.top, 6)
                                .padding(.bottom, 8)
                        }
                    }
                }
            }
        }
        .navigationTitle("Create")
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                modelMenuButton
            }
            ToolbarItemGroup(placement: .keyboard) {
                Spacer()
                Button("Done") { promptFocused = false }
                    .fontWeight(.semibold)
            }
        }
        .navigationDestination(item: $detailEntry) { entry in
            PictureDetailView(
                entry: entry,
                onUsePrompt: { e in
                    vm.applyGalleryEntry(e)
                    detailEntry = nil
                },
                onDeleted: { detailEntry = nil }
            )
        }
        .navigationDestination(isPresented: $showModels) {
            ModelsView()
        }
        .navigationDestination(isPresented: $showLoRAs) {
            LoRAsView()
        }
        .task {
            seedText = "\(vm.seed)"
            availableLoRAs = await Task.detached(priority: .utility) { [mid = vm.modelId] in
                LoRAStore.forModel(mid)
            }.value
        }
        .onChange(of: vm.modelId) { _, m in
            Task.detached(priority: .utility) {
                let list = LoRAStore.forModel(m)
                await MainActor.run { availableLoRAs = list }
            }
        }
        .onChange(of: vm.seed) { _, v in
            if seedText != "\(v)" { seedText = "\(v)" }
        }
        .onChange(of: pickedPhotoItem) { _, item in
            guard let item else { return }
            Task {
                if let data = try? await item.loadTransferable(type: Data.self),
                   let img = UIImage(data: data) {
                    vm.sourceImage = img
                }
            }
        }
        .onChange(of: queue.changeTick) { _, _ in
            guard let last = queue.jobs.last(where: { $0.origin == "create" && $0.state == .done && $0.resultFile != nil }),
                  last.id != vm.shownJobId else { return }
            vm.shownJobId = last.id
            if let entry = gallery.entries.first(where: { $0.fileName == last.resultFile }) {
                vm.resultEntry = entry
                vm.status = String(format: "Done in %.1f s · saved to gallery", Double(last.ms) / 1000.0)
            }
        }
    }

    private var pickPhotoLabel: some View {
        Label(vm.sourceImage == nil ? "Choose picture" : "Change", systemImage: "photo")
            .font(p.appFont(size: 13, weight: .medium))
            .foregroundStyle(p.text)
            .padding(.horizontal, 12)
            .frame(minHeight: 36)
            .animaGlass(Capsule(), interactive: true)
    }

    private var modelMenuButton: some View {
        Menu {
            ForEach(ModelCatalog.createModels) { m in
                let have = downloader.isInstalled(m.id)
                Button {
                    vm.modelId = m.id
                } label: {
                    if vm.modelId == m.id {
                        Label(have ? m.title : "\(m.title) · not downloaded", systemImage: "checkmark")
                    } else {
                        Text(have ? m.title : "\(m.title) · not downloaded")
                    }
                }
            }
            Divider()
            Button {
                showModels = true
            } label: {
                Label("Manage Models…", systemImage: "arrow.down.circle")
            }
        } label: {
            HStack(spacing: 4) {
                Text(modelInfo.title)
                    .font(.subheadline.weight(.semibold))
                    .lineLimit(1)
                Image(systemName: "chevron.down")
                    .font(.caption2.weight(.bold))
            }
            .foregroundStyle(p.text)
        }
    }

    @ViewBuilder
    private var controlsCard: some View {
        if !isInstalled {
            PaperCard {
                VStack(alignment: .leading, spacing: 12) {
                    Text("\(modelInfo.title) is not downloaded")
                        .font(p.appFont(size: 17, weight: .semibold))
                        .foregroundStyle(p.text)
                    Text(modelInfo.about)
                        .font(p.appFont(size: 13))
                        .foregroundStyle(p.muted)
                    BigButton("Open Model Management", systemImage: "arrow.down.circle") {
                        showModels = true
                    }
                }
            }
        } else {
            PaperCard {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Prompt")
                        .font(p.appFont(size: 14, weight: .semibold))
                        .foregroundStyle(p.muted)

                    TextField(
                        "Describe what you want to draw…",
                        text: Binding(get: { vm.currentPrompt }, set: { vm.currentPrompt = $0 }),
                        axis: .vertical
                    )
                    .lineLimit(3...8)
                    .focused($promptFocused)
                    .font(p.appFont(size: 15))
                    .foregroundStyle(p.text)
                    .padding(12)
                    .background(p.well, in: RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: p.corner(14), style: .continuous).stroke(p.line, lineWidth: 0.8))

                    if takesPic {
                        Text(vm.modelId == "wan" ? "Picture to animate (becomes the first frame)" :
                                (vm.modelId == "fibo" ? "Picture to edit" : "Picture to edit (optional)"))
                            .font(p.appFont(size: 12))
                            .foregroundStyle(p.muted)
                        HStack(spacing: 10) {
                            if let img = vm.sourceImage {
                                Image(uiImage: img)
                                    .resizable()
                                    .scaledToFill()
                                    .frame(width: 60, height: 60)
                                    .clipShape(RoundedRectangle(cornerRadius: p.corner(12), style: .continuous))
                            }
                            PhotosPicker(selection: $pickedPhotoItem, matching: .images) {
                                pickPhotoLabel
                            }
                            if vm.sourceImage != nil {
                                Button("Remove") { vm.sourceImage = nil; pickedPhotoItem = nil }
                                    .font(p.appFont(size: 13, weight: .medium))
                                    .foregroundStyle(p.muted)
                            }
                        }
                    }

                    // LoRAs (up to 4)
                    if modelInfo.isLoRAReady {
                        let current = vm.loras(for: vm.modelId)
                        ForEach(current.indices, id: \.self) { i in
                            let u = current[i]
                            VStack(spacing: 4) {
                                HStack {
                                    Text(LoRAStore.title(for: u.name))
                                        .font(p.appFont(size: 14, weight: .medium))
                                        .foregroundStyle(p.text)
                                        .lineLimit(1)
                                    Spacer()
                                    Text(String(format: "×%.2f", u.strength))
                                        .font(p.appFont(size: 12))
                                        .foregroundStyle(p.muted)
                                        .monospacedDigit()
                                    Button {
                                        var copy = current
                                        copy.remove(at: i)
                                        vm.setLoRAs(copy, for: vm.modelId)
                                    } label: {
                                        Image(systemName: "xmark.circle.fill")
                                            .font(.system(size: 16))
                                            .foregroundStyle(p.muted)
                                            .frame(width: 28, height: 28)
                                    }
                                    .buttonStyle(.plain)
                                }
                                Slider(value: Binding(
                                    get: { Double(u.strength) },
                                    set: { v in
                                        var copy = vm.loras(for: vm.modelId)
                                        copy[i].strength = Float((v * 20).rounded() / 20)
                                        vm.setLoRAs(copy, for: vm.modelId)
                                    }
                                ), in: 0...2)
                                .tint(p.accent)
                            }
                        }
                        if current.count < DrawSettings.maxLoRAs {
                            Menu {
                                ForEach(availableLoRAs.filter { info in !current.contains { $0.name == info.file } }) { info in
                                    Button(info.title) {
                                        var copy = vm.loras(for: vm.modelId)
                                        copy.append(LoraUse(name: info.file, strength: 0.8))
                                        vm.setLoRAs(copy, for: vm.modelId)
                                    }
                                }
                                Divider()
                                Button("Manage LoRAs…") { showLoRAs = true }
                            } label: {
                                Label(current.isEmpty ? "Add LoRA" : "Add another LoRA", systemImage: "plus")
                                    .font(p.appFont(size: 13, weight: .medium))
                                    .foregroundStyle(p.text)
                                    .padding(.horizontal, 12)
                                    .frame(minHeight: 34)
                                    .background(p.well, in: Capsule())
                                    .overlay(Capsule().stroke(p.line, lineWidth: 0.8))
                            }
                        }
                    }
                }
            }

            // Settings card
            let (pw, ph) = isBig ? (768, 768) : DrawSettings.pictureSize(tier: vm.modelId == "klein" ? 1 : vm.tier, shape: vm.shape)
            let stepsNow = vm.stepsNow(modelDir: modelInfo.directory)
            let usual = DrawSettings.usual(model: vm.modelId, modelDir: modelInfo.directory)
            let isChanged = stepsNow != usual.steps || !vm.sampler.isEmpty || !vm.scheduler.isEmpty

            PaperCard(horizontal: 16, vertical: 0) {
                if !isBig {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Shape").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                        PillChoices(DrawSettings.shapes, selected: vm.shape) { vm.shape = $0 }
                    }.padding(.vertical, 12)
                    Rectangle().fill(p.divider).frame(height: 0.7)
                }
                VStack(alignment: .leading, spacing: 8) {
                    if vm.modelId == "anima" {
                        Text("Size").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                        PillChoices(DrawSettings.sizeTiers, selected: vm.tier) { vm.tier = $0 }
                    }
                    Text("\(pw)×\(ph) · \(stepsNow) steps" + (vm.modelId == "wan" ? " · 49 frames MP4" : ""))
                        .font(p.appFont(size: 12))
                        .foregroundStyle(p.muted)
                }.padding(.vertical, 12)
                Rectangle().fill(p.divider).frame(height: 0.7)

                Button {
                    withAnimation(.snappy(duration: 0.24)) { vm.advancedOpen.toggle() }
                } label: {
                    PaperRow(divider: vm.advancedOpen) {
                        Text("Steps, seed & memory").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                        Spacer()
                        Text("\(stepsNow) steps" + (vm.sampler.isEmpty ? "" : " · \(vm.sampler)") + (vm.scheduler.isEmpty ? "" : " · \(vm.scheduler)"))
                            .font(p.appFont(size: 13))
                            .foregroundStyle(p.muted)
                            .lineLimit(1)
                        Image(systemName: "chevron.right")
                            .font(.system(size: 13, weight: .semibold))
                            .foregroundStyle(p.muted)
                            .rotationEffect(.degrees(vm.advancedOpen ? 90 : 0))
                    }
                }.buttonStyle(.plain)

                if vm.advancedOpen {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack(spacing: 8) {
                            TextField("Seed", text: $seedText)
                                .keyboardType(.numberPad)
                                .font(p.appFont(size: 14).monospacedDigit())
                                .padding(.horizontal, 12).frame(width: 150, height: 38)
                                .background(p.well, in: RoundedRectangle(cornerRadius: p.corner(12)))
                                .overlay(RoundedRectangle(cornerRadius: p.corner(12)).stroke(p.line, lineWidth: 0.8))
                                .onChange(of: seedText) { _, txt in
                                    if let n = Int64(txt) { vm.seed = n; vm.seedLocked = true }
                                }
                            PillButton("New seed") {
                                vm.seed = Int64.random(in: 0..<1_000_000_000)
                                vm.seedLocked = false
                            }
                        }

                        VStack(alignment: .leading, spacing: 4) {
                            Text("Steps: \(stepsNow)").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            Slider(value: Binding(
                                get: { Double(stepsNow) },
                                set: { v in
                                    let n = min(max(Int(v.rounded()), 1), Sampling.maxSteps)
                                    if vm.modelId == "anima" { vm.stepsAnima = n }
                                    else if n == usual.steps { vm.otherSteps.removeValue(forKey: vm.modelId) }
                                    else { vm.otherSteps[vm.modelId] = n }
                                }
                            ), in: 1...Double(Sampling.maxSteps), step: 1).tint(p.accent)
                        }

                        HStack {
                            Text("Sampler").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            Spacer()
                            Menu {
                                Button("\(usual.sampler) (usual)") { vm.sampler = "" }
                                ForEach(Sampling.samplers.filter { $0 != usual.sampler }, id: \.self) { s in
                                    Button(s) { vm.sampler = s }
                                }
                            } label: {
                                Text("\(vm.sampler.isEmpty ? "\(usual.sampler) (usual)" : vm.sampler)  ▾")
                                    .font(p.appFont(size: 13, weight: .medium))
                                    .foregroundStyle(p.link)
                            }
                        }
                        HStack {
                            Text("Schedule").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            Spacer()
                            Menu {
                                Button("usual") { vm.scheduler = "" }
                                ForEach(Sampling.schedulers, id: \.self) { s in
                                    Button(s) { vm.scheduler = s }
                                }
                            } label: {
                                Text("\(vm.scheduler.isEmpty ? "usual" : vm.scheduler)  ▾")
                                    .font(p.appFont(size: 13, weight: .medium))
                                    .foregroundStyle(p.link)
                            }
                        }
                        if isChanged {
                            HStack {
                                Text("Not the model's usual settings.").font(p.appFont(size: 12)).foregroundStyle(p.muted)
                                Spacer()
                                Button("Usual") {
                                    if vm.modelId == "anima" { vm.stepsAnima = usual.steps }
                                    else { vm.otherSteps.removeValue(forKey: vm.modelId) }
                                    vm.sampler = ""; vm.scheduler = ""
                                }.font(p.appFont(size: 13, weight: .semibold)).foregroundStyle(p.link)
                            }
                        }

                        VStack(alignment: .leading, spacing: 6) {
                            Text("Memory mode").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            SegmentedBar(options: ["Auto", "Streamed", "Resident"], selected: streamPref) { idx in
                                streamPref = idx
                                UserDefaults.standard.set(idx, forKey: "streamPreference")
                            }
                        }
                    }
                    .padding(.vertical, 12)
                }
            }
        }
    }

    private var drawButton: some View {
        let disabled = vm.currentPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || (needsPic && vm.sourceImage == nil)
        return BigButton("Draw", systemImage: "sparkles", enabled: !disabled) {
            promptFocused = false
            vm.enqueue()
        }
    }

    @ViewBuilder
    private var resultSection: some View {
        if let activeId = runner.activeJobId, let j = queue.get(activeId) {
            Button { onOpenQueue() } label: {
                Text("Queue: \(queue.waitingCount()) · drawing \"\(j.prompt.prefix(28))\" (\(runner.activeProgressText))")
                    .font(p.appFont(size: 12, weight: .medium))
                    .foregroundStyle(p.link)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }.buttonStyle(.plain)
        } else if !vm.status.isEmpty {
            Text(vm.status)
                .font(p.appFont(size: 12))
                .foregroundStyle(p.muted)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        if let entry = vm.resultEntry {
            PaperCard(padding: EdgeInsets(top: 12, leading: 12, bottom: 12, trailing: 12)) {
                VStack(alignment: .leading, spacing: 10) {
                    if entry.isVideo {
                        LoopingVideoPlayer(url: entry.fileURL)
                            .aspectRatio(CGFloat(entry.width) / max(CGFloat(entry.height), 1), contentMode: .fit)
                            .clipShape(RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
                    } else {
                        AsyncLocalImage(url: entry.fileURL, maxPixel: 1024, contentMode: .fit)
                            .frame(maxWidth: .infinity)
                            .clipShape(RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
                            .onTapGesture { detailEntry = entry }
                    }
                    HStack(spacing: 8) {
                        PillButton("Save to Photos") {
                            Task {
                                do {
                                    try await GalleryStore.saveToPhotosAlbum(url: entry.fileURL, isVideo: entry.isVideo)
                                    saveMsg = "Saved to Photos"
                                } catch { saveMsg = error.localizedDescription }
                            }
                        }
                        ShareLink(item: entry.fileURL) {
                            Text("Share")
                                .font(p.appFont(size: 13, weight: .medium))
                                .foregroundStyle(p.text)
                                .padding(.horizontal, 13).frame(minHeight: 34)
                                .animaGlass(Capsule(), interactive: true)
                        }
                        Spacer()
                        Button("Details") { detailEntry = entry }
                            .font(p.appFont(size: 13, weight: .semibold))
                            .foregroundStyle(p.link)
                    }
                    if !saveMsg.isEmpty {
                        Text(saveMsg).font(p.appFont(size: 12)).foregroundStyle(p.muted)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func recentStrip(count: Int) -> some View {
        let top = Array(gallery.entries.prefix(count))
        if !top.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Recent").font(p.appFont(size: 15, weight: .semibold)).foregroundStyle(p.text)
                    Spacer()
                    Button("See all") { onOpenGallery() }
                        .font(p.appFont(size: 14, weight: .semibold)).foregroundStyle(p.link)
                }
                HStack(spacing: 8) {
                    ForEach(0..<count, id: \.self) { i in
                        if i < top.count {
                            let entry = top[i]
                            RecentThumbView(entry: entry)
                                .onTapGesture { detailEntry = entry }
                        } else {
                            Color.clear.frame(maxWidth: .infinity).aspectRatio(1, contentMode: .fit)
                        }
                    }
                }
            }
        }
    }
}

private struct RecentThumbView: View {
    @Environment(\.paper) private var p
    let entry: GalleryEntry
    @State private var thumb: UIImage?

    var body: some View {
        Group {
            if let thumb {
                Image(uiImage: thumb).resizable().scaledToFill()
            } else {
                p.well
            }
        }
        .frame(maxWidth: .infinity)
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: p.corner(14), style: .continuous)
                .stroke(p.cardLine, lineWidth: 0.6)
        )
        .task(id: entry.id) {
            if let hit = GalleryStore.shared.cachedThumbnail(for: entry, maxPixel: 256) {
                thumb = hit
            } else {
                thumb = await GalleryStore.shared.loadThumbnail(for: entry, maxPixel: 256)
            }
        }
    }
}

public struct LoopingVideoPlayer: UIViewRepresentable {
    public let url: URL

    public init(url: URL) { self.url = url }

    public func makeUIView(context: Context) -> PlayerUIView {
        PlayerUIView(url: url)
    }

    public func updateUIView(_ uiView: PlayerUIView, context: Context) {
        uiView.setURL(url)
    }

    public final class PlayerUIView: UIView {
        private let playerLayer = AVPlayerLayer()
        private var queuePlayer: AVQueuePlayer?
        private var looper: AVPlayerLooper?
        private var currentURL: URL?

        init(url: URL) {
            super.init(frame: .zero)
            playerLayer.videoGravity = .resizeAspect
            layer.addSublayer(playerLayer)
            setURL(url)
        }

        required init?(coder: NSCoder) { fatalError() }

        func setURL(_ url: URL) {
            guard url != currentURL else { return }
            currentURL = url
            let item = AVPlayerItem(url: url)
            let qp = AVQueuePlayer()
            qp.isMuted = true
            looper = AVPlayerLooper(player: qp, templateItem: item)
            queuePlayer = qp
            playerLayer.player = qp
            qp.play()
        }

        public override func layoutSubviews() {
            super.layoutSubviews()
            playerLayer.frame = bounds
        }

        deinit {
            queuePlayer?.pause()
            looper?.disableLooping()
        }
    }
}
