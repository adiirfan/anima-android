import SwiftUI
import UniformTypeIdentifiers

public struct LoRAsView: View {
    @Environment(\.paper) private var p

    @State private var items: [StoredLoRA] = []
    @State private var busy = false
    @State private var statusMsg = ""
    @State private var showImporter = false
    @State private var renameTarget: StoredLoRA?
    @State private var renameText = ""
    @State private var deleteTarget: StoredLoRA?

    public init() {}

    public var body: some View {
        let grouped = Dictionary(grouping: items, by: \.model)
        let modelOrder = ModelCatalog.pictureModels.map(\.id) + grouped.keys.filter { k in !ModelCatalog.pictureModels.contains { $0.id == k } }.sorted()

        ZStack {
            GlassCanvasBackground()
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    BigButton("Add a LoRA file", systemImage: "plus.circle.fill", enabled: !busy, busy: busy) {
                        showImporter = true
                    }
                    Text("Import .safetensors LoRA files for Anima, FLUX.2 klein, Krea, Qwen-Image, Fibo, MOSS, or Wan. Up to 4 can be stacked per picture.")
                        .font(p.appFont(size: 12))
                        .foregroundStyle(p.muted)
                        .padding(.horizontal, 4)

                    if !statusMsg.isEmpty {
                        Text(statusMsg)
                            .font(p.appFont(size: 13))
                            .foregroundStyle(statusMsg.hasPrefix("Added") ? p.link : p.bad)
                            .padding(.horizontal, 4)
                    }

                    if items.isEmpty && !busy {
                        PaperCard {
                            Text("No LoRAs added yet.")
                                .font(p.appFont(size: 14))
                                .foregroundStyle(p.muted)
                        }
                    } else {
                        ForEach(modelOrder, id: \.self) { mid in
                            if let group = grouped[mid], !group.isEmpty {
                                let title = ModelCatalog.byId(mid)?.title ?? mid.capitalized
                                SectionLabel(title)
                                PaperCard(horizontal: 16, vertical: 0) {
                                    ForEach(Array(group.enumerated()), id: \.element.id) { idx, lora in
                                        PaperRow(divider: idx < group.count - 1) {
                                            VStack(alignment: .leading, spacing: 2) {
                                                Text(lora.title)
                                                    .font(p.appFont(size: 15, weight: .medium))
                                                    .foregroundStyle(p.text)
                                                    .lineLimit(1)
                                                Text(lora.detailText)
                                                    .font(p.appFont(size: 12))
                                                    .foregroundStyle(p.muted)
                                                    .lineLimit(2)
                                            }
                                            Spacer()
                                            Menu {
                                                Button("Rename") {
                                                    renameTarget = lora
                                                    renameText = lora.title
                                                }
                                                Button("Delete", role: .destructive) {
                                                    deleteTarget = lora
                                                }
                                            } label: {
                                                Image(systemName: "ellipsis")
                                                    .foregroundStyle(p.muted)
                                                    .frame(width: 36, height: 36)
                                                    .contentShape(Rectangle())
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Spacer().frame(height: 24)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
            }
        }
        .navigationTitle("LoRAs")
        .navigationBarTitleDisplayMode(.inline)
        .task {
            await reload()
        }
        .fileImporter(isPresented: $showImporter, allowedContentTypes: [.data], allowsMultipleSelection: false) { result in
            switch result {
            case .success(let urls):
                guard let url = urls.first else { return }
                importLoRA(url)
            case .failure(let err):
                statusMsg = err.localizedDescription
            }
        }
        .alert("Rename LoRA", isPresented: Binding(get: { renameTarget != nil }, set: { if !$0 { renameTarget = nil } })) {
            TextField("Name", text: $renameText)
            Button("Save") {
                if let target = renameTarget {
                    LoRAStore.rename(file: target.file, newTitle: renameText)
                    Task { await reload() }
                }
                renameTarget = nil
            }
            Button("Cancel", role: .cancel) { renameTarget = nil }
        }
        .confirmationDialog(
            "Delete \"\(deleteTarget?.title ?? "")\"?",
            isPresented: Binding(get: { deleteTarget != nil }, set: { if !$0 { deleteTarget = nil } }),
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive) {
                if let target = deleteTarget {
                    LoRAStore.remove(file: target.file)
                    statusMsg = ""
                    Task { await reload() }
                }
                deleteTarget = nil
            }
            Button("Cancel", role: .cancel) { deleteTarget = nil }
        }
    }

    private func reload() async {
        let loaded = await Task.detached(priority: .utility) {
            LoRAStore.infos()
        }.value
        items = loaded
    }

    private func importLoRA(_ url: URL) {
        busy = true
        statusMsg = ""
        Task.detached(priority: .utility) {
            do {
                let added = try LoRAStore.add(from: url)
                let all = LoRAStore.infos()
                await MainActor.run {
                    items = all
                    busy = false
                    statusMsg = "Added \"\(added.title)\" for \(ModelCatalog.byId(added.model)?.title ?? added.model)."
                }
            } catch {
                await MainActor.run {
                    busy = false
                    statusMsg = error.localizedDescription
                }
            }
        }
    }
}
