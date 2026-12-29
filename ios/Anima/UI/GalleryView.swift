import SwiftUI
import UIKit

public struct GalleryView: View {
    @Environment(\.paper) private var p
    @Environment(\.horizontalSizeClass) private var sizeClass
    let onUsePrompt: (GalleryEntry) -> Void

    private let gallery = GalleryStore.shared
    @State private var selecting = false
    @State private var selectedIds: Set<String> = []
    @State private var confirmDelete = false
    @State private var detailEntry: GalleryEntry?

    private var filtered: [GalleryEntry] {
        gallery.entries.filter { gallery.filter.matches(kind: $0.kind, isClip: $0.isVideo) }
    }

    public var body: some View {
        let wide = sizeClass == .regular
        let cols = Array(repeating: GridItem(.flexible(), spacing: 6), count: wide ? 4 : 3)
        let nowMs = Int64(Date().timeIntervalSince1970 * 1000)
        let groups = GalleryGroups.groupByDay(items: filtered, savedAtMs: \.savedAt, nowMs: nowMs)

        ZStack {
            GlassCanvasBackground()
            VStack(spacing: 0) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(GalleryFilter.allCases, id: \.self) { f in
                            PillButton(f.rawValue, selected: gallery.filter == f, isChoice: true) {
                                gallery.filter = f
                                if selecting { selectedIds.removeAll() }
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 8)
                }

                if filtered.isEmpty {
                    Spacer()
                    VStack(spacing: 8) {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.system(size: 36))
                            .foregroundStyle(p.muted)
                        Text(gallery.entries.isEmpty ? "No pictures yet." : "Nothing in \(gallery.filter.rawValue).")
                            .font(p.appFont(size: 16, weight: .medium))
                            .foregroundStyle(p.text)
                        Text("Pictures and clips you draw are saved here.")
                            .font(p.appFont(size: 13))
                            .foregroundStyle(p.muted)
                    }
                    .padding(32)
                    Spacer()
                } else {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 14) {
                            ForEach(groups, id: \.0) { label, items in
                                VStack(alignment: .leading, spacing: 8) {
                                    SectionLabel(label)
                                    LazyVGrid(columns: cols, spacing: 6) {
                                        ForEach(items) { entry in
                                            GalleryThumbCell(
                                                entry: entry,
                                                selecting: selecting,
                                                selected: selectedIds.contains(entry.id)
                                            )
                                            .onTapGesture {
                                                if selecting {
                                                    if selectedIds.contains(entry.id) {
                                                        selectedIds.remove(entry.id)
                                                    } else {
                                                        selectedIds.insert(entry.id)
                                                    }
                                                } else {
                                                    detailEntry = entry
                                                }
                                            }
                                            .onLongPressGesture {
                                                if !selecting {
                                                    selecting = true
                                                    selectedIds = [entry.id]
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            Spacer().frame(height: 24)
                        }
                        .padding(.horizontal, 16)
                        .padding(.vertical, 4)
                    }
                }
            }
        }
        .navigationTitle(selecting ? "\(selectedIds.count) Selected" : "Gallery")
        .toolbar {
            if selecting {
                ToolbarItem(placement: .topBarLeading) {
                    Button("Cancel") {
                        selecting = false
                        selectedIds.removeAll()
                    }
                }
                ToolbarItemGroup(placement: .topBarTrailing) {
                    Button(selectedIds.count == filtered.count && !filtered.isEmpty ? "None" : "All") {
                        if selectedIds.count == filtered.count {
                            selectedIds.removeAll()
                        } else {
                            selectedIds = Set(filtered.map(\.id))
                        }
                    }
                    Button(role: .destructive) {
                        if !selectedIds.isEmpty { confirmDelete = true }
                    } label: {
                        Image(systemName: "trash")
                    }
                    .disabled(selectedIds.isEmpty)
                }
            } else if !filtered.isEmpty {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Select") {
                        selecting = true
                        selectedIds.removeAll()
                    }
                }
            }
        }
        .navigationDestination(item: $detailEntry) { entry in
            PictureDetailView(
                entry: entry,
                onUsePrompt: { e in
                    detailEntry = nil
                    onUsePrompt(e)
                },
                onDeleted: { detailEntry = nil }
            )
        }
        .confirmationDialog(
            "Delete \(selectedIds.count) item\(selectedIds.count == 1 ? "" : "s")?",
            isPresented: $confirmDelete,
            titleVisibility: .visible
        ) {
            Button("Delete", role: .destructive) {
                let victims = gallery.entries.filter { selectedIds.contains($0.id) }
                gallery.deleteMany(victims)
                selectedIds.removeAll()
                selecting = false
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("This removes them from Anima. Items already saved to Photos stay there.")
        }
    }
}

private struct GalleryThumbCell: View {
    @Environment(\.paper) private var p
    let entry: GalleryEntry
    let selecting: Bool
    let selected: Bool
    @State private var thumb: UIImage?

    var body: some View {
        ZStack(alignment: .bottomLeading) {
            Group {
                if let thumb {
                    Image(uiImage: thumb)
                        .resizable()
                        .scaledToFill()
                } else {
                    p.well
                }
            }
            .frame(maxWidth: .infinity)
            .aspectRatio(1, contentMode: .fit)
            .clipped()

            if entry.isVideo {
                HStack(spacing: 3) {
                    Image(systemName: "play.fill").font(.system(size: 9))
                    Text("Clip").font(p.appFont(size: 10, weight: .bold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .background(Color.black.opacity(0.65), in: Capsule())
                .padding(6)
            }

            if selecting {
                Color.black.opacity(selected ? 0.25 : 0.05)
                VStack {
                    HStack {
                        Spacer()
                        Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                            .font(.system(size: 22))
                            .foregroundStyle(selected ? p.accent : .white)
                            .padding(6)
                    }
                    Spacer()
                }
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: p.corner(12), style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: p.corner(12), style: .continuous)
                .stroke(selected ? p.accent : p.cardLine, lineWidth: selected ? 2.5 : 0.7)
        )
        .task(id: entry.id) {
            if let hit = GalleryStore.shared.cachedThumbnail(for: entry, maxPixel: 384) {
                thumb = hit
            } else {
                thumb = await GalleryStore.shared.loadThumbnail(for: entry, maxPixel: 384)
            }
        }
    }
}

public struct PictureDetailView: View {
    @Environment(\.paper) private var p
    let entry: GalleryEntry
    let onUsePrompt: (GalleryEntry) -> Void
    let onDeleted: () -> Void

    @State private var saveMessage = ""
    @State private var confirmDelete = false

    public var body: some View {
        ZStack {
            GlassCanvasBackground()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    PaperCard(padding: EdgeInsets(top: 10, leading: 10, bottom: 10, trailing: 10)) {
                        if entry.isVideo {
                            LoopingVideoPlayer(url: entry.fileURL)
                                .aspectRatio(CGFloat(entry.width) / max(CGFloat(entry.height), 1), contentMode: .fit)
                                .clipShape(RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
                        } else {
                            AsyncLocalImage(url: entry.fileURL, maxPixel: 0, contentMode: .fit)
                                .frame(maxWidth: .infinity)
                                .clipShape(RoundedRectangle(cornerRadius: p.corner(14), style: .continuous))
                        }
                    }

                    BigButton("Use this prompt", systemImage: "arrow.uturn.backward") {
                        onUsePrompt(entry)
                    }

                    HStack(spacing: 8) {
                        PillButton("Save to Photos") {
                            Task {
                                do {
                                    try await GalleryStore.saveToPhotosAlbum(url: entry.fileURL, isVideo: entry.isVideo)
                                    saveMessage = "Saved to Photos"
                                } catch {
                                    saveMessage = error.localizedDescription
                                }
                            }
                        }
                        PillButton("Copy prompt") {
                            UIPasteboard.general.string = entry.prompt
                            saveMessage = "Prompt copied"
                        }
                    }

                    if !saveMessage.isEmpty {
                        Text(saveMessage)
                            .font(p.appFont(size: 12))
                            .foregroundStyle(p.muted)
                    }

                    PaperCard {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Prompt")
                                .font(p.appFont(size: 13, weight: .semibold))
                                .foregroundStyle(p.muted)
                            Text(entry.prompt)
                                .font(p.appFont(size: 14))
                                .foregroundStyle(p.text)
                                .textSelection(.enabled)

                            Rectangle().fill(p.divider).frame(height: 0.7).padding(.vertical, 4)

                            detailRow("Size", "\(entry.width)×\(entry.height)")
                            detailRow("Seed", "\(entry.seed)")
                            detailRow("Steps", "\(entry.steps)")
                            if entry.ms > 0 {
                                detailRow("Time", String(format: "%.1f s", Double(entry.ms) / 1000.0))
                            }
                            if !entry.sampler.isEmpty {
                                detailRow("Sampler", entry.sampler)
                            }
                            if !entry.scheduler.isEmpty {
                                detailRow("Schedule", entry.scheduler)
                            }
                            if !entry.loras.isEmpty {
                                let loraText = entry.loras
                                    .map { "\(LoRAStore.title(for: $0.name)) ×\(String(format: "%.2f", $0.strength))" }
                                    .joined(separator: ", ")
                                detailRow("LoRAs", loraText)
                            }
                            detailRow("Saved", Date(timeIntervalSince1970: Double(entry.savedAt) / 1000.0)
                                .formatted(date: .abbreviated, time: .shortened))
                        }
                    }
                    Spacer().frame(height: 24)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
            }
        }
        .navigationTitle(entry.isVideo ? "Clip" : "Picture")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                ShareLink(item: entry.fileURL) {
                    Image(systemName: "square.and.arrow.up")
                }
                Button(role: .destructive) {
                    confirmDelete = true
                } label: {
                    Image(systemName: "trash")
                }
            }
        }
        .confirmationDialog("Delete this \(entry.isVideo ? "clip" : "picture")?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) {
                GalleryStore.shared.delete(entry)
                onDeleted()
            }
            Button("Cancel", role: .cancel) {}
        }
    }

    private func detailRow(_ label: String, _ value: String) -> some View {
        HStack(alignment: .top) {
            Text(label)
                .font(p.appFont(size: 13))
                .foregroundStyle(p.muted)
                .frame(width: 82, alignment: .leading)
            Text(value)
                .font(p.appFont(size: 13, weight: .medium))
                .foregroundStyle(p.text)
                .textSelection(.enabled)
            Spacer()
        }
    }
}
