import AnimaMetal
import SwiftUI

public struct SetupView: View {
    @Environment(\.paper) private var p
    let onDone: () -> Void

    private let downloader = ModelDownloader.shared
    @State private var selected: Set<String> = ["anima", "smallchat"]
    @State private var manifests: [String: ModelManifest] = [:]
    @State private var loading = true
    @State private var loadError = ""
    @State private var started = false
    @State private var freeBytes = ModelCatalog.availableStorageBytes()

    public var body: some View {
        let totalBytes = selected.reduce(Int64(0)) { acc, id in
            guard let m = manifests[id], let v = m.variants.first else { return acc }
            return acc + m.bytes(for: v.id)
        }
        let anyInstalled = downloader.hasAnyInstalled

        ZStack {
            GlassCanvasBackground()
            if started {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Downloading models in the background. You can keep using Anima or switch apps briefly; keep it open for fastest completion.")
                            .font(p.appFont(size: 13))
                            .foregroundStyle(p.muted)
                        ForEach(ModelCatalog.all.filter { selected.contains($0.id) }) { m in
                            DownloadCard(model: m)
                        }
                        if anyInstalled && !downloader.isAnyRunning {
                            BigButton("Start using Anima", systemImage: "checkmark") {
                                onDone()
                            }
                        }
                        Spacer().frame(height: 24)
                    }
                    .padding(16)
                }
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("Choose the models to download. Anima runs completely offline on your device's Metal GPU.")
                            .font(p.appFont(size: 14))
                            .foregroundStyle(p.muted)

                        if !loadError.isEmpty {
                            Text(loadError)
                                .font(p.appFont(size: 12))
                                .foregroundStyle(p.bad)
                        }

                        SectionLabel("Picture & video models")
                        PaperCard(horizontal: 16, vertical: 0) {
                            ForEach(Array(ModelCatalog.setupPicture.enumerated()), id: \.element.id) { idx, m in
                                setupRow(m, divider: idx < ModelCatalog.setupPicture.count - 1)
                            }
                        }

                        SectionLabel("Chat models")
                        PaperCard(horizontal: 16, vertical: 0) {
                            ForEach(Array(ModelCatalog.chatModels.enumerated()), id: \.element.id) { idx, m in
                                setupRow(m, divider: idx < ModelCatalog.chatModels.count - 1)
                            }
                        }

                        Text("Selected: \(ModelCatalog.formatGB(totalBytes)) · Device free: \(ModelCatalog.formatGB(freeBytes))")
                            .font(p.appFont(size: 12))
                            .foregroundStyle(totalBytes > freeBytes && totalBytes > 0 ? p.bad : p.muted)
                            .padding(.horizontal, 4)

                        BigButton(
                            loading ? "Checking sizes…" : "Download selected",
                            systemImage: "arrow.down.circle.fill",
                            enabled: !selected.isEmpty && !loading && !selected.compactMap({ manifests[$0] }).isEmpty,
                            busy: loading
                        ) {
                            started = true
                            for id in selected {
                                if let info = ModelCatalog.byId(id), let mf = manifests[id] {
                                    downloader.start(model: info, manifest: mf)
                                }
                            }
                        }
                        Spacer().frame(height: 24)
                    }
                    .padding(16)
                }
            }
        }
        .navigationTitle("Set up Anima")
        .toolbar {
            if anyInstalled && !started {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Skip") { onDone() }
                }
            }
        }
        .task {
            await fetchAllManifests()
        }
    }

    private func setupRow(_ m: ModelInfo, divider: Bool) -> some View {
        let on = selected.contains(m.id)
        let sizeText: String = {
            if let mf = manifests[m.id], let v = mf.variants.first {
                return ModelCatalog.formatGB(mf.bytes(for: v.id))
            }
            return loading ? "…" : "unavailable"
        }()
        return Button {
            if on { selected.remove(m.id) } else { selected.insert(m.id) }
        } label: {
            PaperRow(divider: divider) {
                Image(systemName: on ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 22))
                    .foregroundStyle(on ? p.accent : p.line)
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text(m.title)
                            .font(p.appFont(size: 15, weight: .semibold))
                            .foregroundStyle(p.text)
                        Spacer()
                        Text(sizeText)
                            .font(p.appFont(size: 12, weight: .medium))
                            .foregroundStyle(p.muted)
                    }
                    Text(m.about)
                        .font(p.appFont(size: 12))
                        .foregroundStyle(p.muted)
                        .multilineTextAlignment(.leading)
                }
            }
        }
        .buttonStyle(.plain)
    }

    private func fetchAllManifests() async {
        loading = true
        loadError = ""
        freeBytes = ModelCatalog.availableStorageBytes()
        var found: [String: ModelManifest] = [:]
        var fails = 0
        await withTaskGroup(of: (String, ModelManifest?).self) { group in
            for m in ModelCatalog.all {
                group.addTask {
                    let mf = try? await downloader.fetchManifest(for: m)
                    return (m.id, mf ?? m.cachedManifest())
                }
            }
            for await (id, mf) in group {
                if let mf { found[id] = mf } else { fails += 1 }
            }
        }
        manifests = found
        loading = false
        if found.isEmpty {
            loadError = "Could not reach Hugging Face. Check your connection and try again."
        } else if fails > 0 {
            loadError = "\(fails) model manifest\(fails == 1 ? "" : "s") could not be loaded."
        }
    }
}

public struct ModelsView: View {
    @Environment(\.paper) private var p

    private let downloader = ModelDownloader.shared
    @State private var manifests: [String: ModelManifest] = [:]
    @State private var checking = false
    @State private var checkMsg = ""
    @State private var freeBytes = ModelCatalog.availableStorageBytes()
    @State private var deleteTarget: ModelInfo?

    public init() {}

    public var body: some View {
        ZStack {
            GlassCanvasBackground()
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text("Device free storage: \(ModelCatalog.formatGB(freeBytes))")
                        .font(p.appFont(size: 12, weight: .medium))
                        .foregroundStyle(p.muted)
                        .padding(.horizontal, 4)

                    if !checkMsg.isEmpty {
                        Text(checkMsg)
                            .font(p.appFont(size: 12))
                            .foregroundStyle(p.muted)
                            .padding(.horizontal, 4)
                    }

                    SectionLabel("Picture & video models")
                    ForEach(ModelCatalog.pictureModels) { m in
                        modelCard(m)
                    }

                    SectionLabel("Chat models")
                    ForEach(ModelCatalog.chatModels) { m in
                        modelCard(m)
                    }
                    Spacer().frame(height: 24)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
            }
        }
        .navigationTitle("Models")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button(checking ? "Checking…" : "Check updates") {
                    Task { await checkUpdates() }
                }
                .disabled(checking)
            }
        }
        .task {
            for m in ModelCatalog.all {
                if let cached = m.cachedManifest() {
                    manifests[m.id] = cached
                }
            }
            await checkUpdates()
        }
        .confirmationDialog(
            "Delete \(deleteTarget?.title ?? "")?",
            isPresented: Binding(get: { deleteTarget != nil }, set: { if !$0 { deleteTarget = nil } }),
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive) {
                if let m = deleteTarget {
                    if m.isChat { AnimaChat.unload() } else { AnimaEngine.reset() }
                    m.deleteFiles()
                    downloader.refreshInstalled()
                    freeBytes = ModelCatalog.availableStorageBytes()
                }
                deleteTarget = nil
            }
            Button("Cancel", role: .cancel) { deleteTarget = nil }
        }
    }

    @ViewBuilder
    private func modelCard(_ m: ModelInfo) -> some View {
        let installed = downloader.isInstalled(m.id)
        let mf = manifests[m.id]
        let outdated = (installed && mf != nil) ? m.outdatedFiles(against: mf!) : []
        let taskState = downloader.tasks[m.id]
        let sizeText = mf.flatMap { manifest in manifest.variants.first.map { v in ModelCatalog.formatGB(manifest.bytes(for: v.id)) } } ?? ""

        PaperCard {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .top) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(m.title)
                            .font(p.appFont(size: 16, weight: .semibold))
                            .foregroundStyle(p.text)
                        Text(installed
                             ? (outdated.isEmpty ? "Installed · v\(m.installedVersion())" : "Update available (\(outdated.count) file\(outdated.count == 1 ? "" : "s"))")
                             : (sizeText.isEmpty ? "Not downloaded" : "Not downloaded · \(sizeText)"))
                            .font(p.appFont(size: 12, weight: .medium))
                            .foregroundStyle(installed && outdated.isEmpty ? p.link : p.muted)
                    }
                    Spacer()
                    if let pageURL = m.pageURL {
                        Link(destination: pageURL) {
                            Image(systemName: "arrow.up.right.square")
                                .font(.system(size: 16))
                                .foregroundStyle(p.muted)
                                .frame(width: 32, height: 32)
                        }
                    }
                }
                Text(m.about)
                    .font(p.appFont(size: 12))
                    .foregroundStyle(p.muted)

                if let taskState, taskState.running {
                    ProgressView(value: min(max(taskState.fraction, 0), 1))
                        .tint(p.accent)
                    HStack {
                        Text(taskState.status)
                            .font(p.appFont(size: 12))
                            .foregroundStyle(p.muted)
                            .lineLimit(2)
                        Spacer()
                        PillButton("Cancel") { downloader.cancel(m.id) }
                    }
                } else {
                    if let taskState, taskState.failed {
                        Text(taskState.status)
                            .font(p.appFont(size: 12))
                            .foregroundStyle(p.bad)
                    }
                    FlowLayout(spacing: 6) {
                        if !installed {
                            PillButton("Download", selected: true) {
                                startDownload(m)
                            }
                        } else {
                            if !outdated.isEmpty {
                                PillButton("Update", selected: true) {
                                    startDownload(m)
                                }
                            }
                            PillButton("Redownload") {
                                startDownload(m)
                            }
                            PillButton("Delete") {
                                deleteTarget = m
                            }
                        }
                    }
                }
            }
        }
    }

    private func startDownload(_ m: ModelInfo) {
        if let mf = manifests[m.id] {
            downloader.start(model: m, manifest: mf) {
                if m.isChat { AnimaChat.unload() } else { AnimaEngine.reset() }
            }
        } else {
            Task {
                if let mf = try? await downloader.fetchManifest(for: m) {
                    manifests[m.id] = mf
                    downloader.start(model: m, manifest: mf) {
                        if m.isChat { AnimaChat.unload() } else { AnimaEngine.reset() }
                    }
                } else {
                    checkMsg = "Could not load manifest for \(m.title)."
                }
            }
        }
    }

    private func checkUpdates() async {
        checking = true
        checkMsg = ""
        freeBytes = ModelCatalog.availableStorageBytes()
        var updates = 0
        var fails = 0
        await withTaskGroup(of: (String, ModelManifest?).self) { group in
            for m in ModelCatalog.all {
                group.addTask {
                    (m.id, try? await downloader.fetchManifest(for: m))
                }
            }
            for await (id, mf) in group {
                if let mf {
                    manifests[id] = mf
                    if let m = ModelCatalog.byId(id), !m.outdatedFiles(against: mf).isEmpty {
                        updates += 1
                    }
                } else {
                    fails += 1
                }
            }
        }
        checking = false
        if updates > 0 {
            checkMsg = "\(updates) update\(updates == 1 ? "" : "s") available."
        } else if fails > 0 {
            checkMsg = "Checked (\(fails) unreachable)."
        } else {
            checkMsg = "All manifests are up to date."
        }
    }
}

public struct DownloadCard: View {
    @Environment(\.paper) private var p
    let model: ModelInfo
    private let downloader = ModelDownloader.shared

    public var body: some View {
        let task = downloader.tasks[model.id]
        PaperCard {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text(model.title)
                        .font(p.appFont(size: 15, weight: .semibold))
                        .foregroundStyle(p.text)
                    Spacer()
                    if let task, task.running {
                        PillButton("Cancel") { downloader.cancel(model.id) }
                    }
                }
                ProgressView(value: min(max(task?.fraction ?? 0, 0), 1))
                    .tint(p.accent)
                Text(task?.status ?? "Waiting…")
                    .font(p.appFont(size: 12))
                    .foregroundStyle(task?.failed == true ? p.bad : p.muted)
            }
        }
    }
}
