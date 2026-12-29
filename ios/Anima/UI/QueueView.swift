import SwiftUI

public struct QueueView: View {
    @Environment(\.paper) private var p
    let onUsePrompt: (GalleryEntry) -> Void

    private let queue = QueueStore.shared
    private let runner = QueueRunner.shared
    private let gallery = GalleryStore.shared

    @State private var finishedLimit = 30
    @State private var detailEntry: GalleryEntry?

    public var body: some View {
        let drawing = queue.jobs.filter { $0.state == .drawing }
        let waiting = queue.jobs.filter { $0.state == .waiting }
        let finishedAll = queue.jobs.filter { $0.state == .done || $0.state == .failed || $0.state == .cancelled }
            .sorted { $0.created > $1.created }
        let finished = Array(finishedAll.prefix(finishedLimit))

        ZStack {
            GlassCanvasBackground()
            if drawing.isEmpty && waiting.isEmpty && finishedAll.isEmpty {
                VStack(spacing: 8) {
                    Image(systemName: "tray")
                        .font(.system(size: 36))
                        .foregroundStyle(p.muted)
                    Text("Queue is empty.")
                        .font(p.appFont(size: 16, weight: .medium))
                        .foregroundStyle(p.text)
                    Text("Pictures you queue in Create or Chat appear here.")
                        .font(p.appFont(size: 13))
                        .foregroundStyle(p.muted)
                        .multilineTextAlignment(.center)
                }
                .padding(32)
            } else {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        if !drawing.isEmpty {
                            SectionLabel("Drawing now")
                            ForEach(drawing) { job in
                                PaperCard {
                                    VStack(alignment: .leading, spacing: 8) {
                                        HStack {
                                            Text(job.modelDisplayName)
                                                .font(p.appFont(size: 14, weight: .semibold))
                                                .foregroundStyle(p.text)
                                            Spacer()
                                            Text(runner.activeJobId == job.id ? runner.activeProgressText : "Drawing…")
                                                .font(p.appFont(size: 12, weight: .medium))
                                                .foregroundStyle(p.link)
                                        }
                                        Text(job.prompt)
                                            .font(p.appFont(size: 13))
                                            .foregroundStyle(p.muted)
                                            .lineLimit(2)
                                        ProgressView(value: runner.activeJobId == job.id ? min(max(runner.activeFraction, 0), 1) : 0)
                                            .tint(p.accent)
                                        HStack {
                                            Spacer()
                                            PillButton("Cancel") { runner.cancelJob(job.id) }
                                        }
                                    }
                                }
                            }
                        }

                        if !waiting.isEmpty {
                            SectionLabel("Waiting (\(waiting.count))")
                            PaperCard(horizontal: 16, vertical: 0) {
                                ForEach(Array(waiting.enumerated()), id: \.element.id) { idx, job in
                                    PaperRow(divider: idx < waiting.count - 1) {
                                        VStack(alignment: .leading, spacing: 2) {
                                            Text(job.modelDisplayName)
                                                .font(p.appFont(size: 14, weight: .semibold))
                                                .foregroundStyle(p.text)
                                            Text(job.prompt)
                                                .font(p.appFont(size: 12))
                                                .foregroundStyle(p.muted)
                                                .lineLimit(2)
                                        }
                                        Spacer()
                                        PillButton("Cancel") { runner.cancelJob(job.id) }
                                    }
                                }
                            }
                        }

                        if !finished.isEmpty {
                            SectionLabel("Finished (\(finishedAll.count))")
                            PaperCard(horizontal: 16, vertical: 0) {
                                ForEach(Array(finished.enumerated()), id: \.element.id) { idx, job in
                                    PaperRow(divider: idx < finished.count - 1) {
                                        VStack(alignment: .leading, spacing: 2) {
                                            HStack(spacing: 6) {
                                                Text(job.modelDisplayName)
                                                    .font(p.appFont(size: 14, weight: .semibold))
                                                    .foregroundStyle(p.text)
                                                Text(stateLabel(job))
                                                    .font(p.appFont(size: 11, weight: .semibold))
                                                    .foregroundStyle(job.state == .done ? p.link : (job.state == .failed ? p.bad : p.muted))
                                            }
                                            Text(job.prompt)
                                                .font(p.appFont(size: 12))
                                                .foregroundStyle(p.muted)
                                                .lineLimit(2)
                                            if let err = job.error, !err.isEmpty {
                                                Text(err)
                                                    .font(p.appFont(size: 11))
                                                    .foregroundStyle(p.bad)
                                                    .lineLimit(3)
                                            }
                                        }
                                        Spacer()
                                        if job.state == .done,
                                           let rf = job.resultFile,
                                           let entry = gallery.entries.first(where: { $0.fileName == rf }) {
                                            PillButton("Open") { detailEntry = entry }
                                        } else if job.state == .failed || job.state == .cancelled {
                                            PillButton("Retry") {
                                                queue.update(job.id) { j in
                                                    var c = j; c.state = .waiting; c.error = nil; c.tries = 0; return c
                                                }
                                                runner.kick()
                                            }
                                        }
                                    }
                                }
                            }
                            if finishedAll.count > finished.count {
                                HStack {
                                    Spacer()
                                    PillButton("Show more (\(finishedAll.count - finished.count))") {
                                        finishedLimit += 30
                                    }
                                    Spacer()
                                }
                            }
                        }
                        Spacer().frame(height: 24)
                    }
                    .padding(.horizontal, 16)
                    .padding(.vertical, 8)
                }
            }
        }
        .navigationTitle("Queue")
        .toolbar {
            if !finishedAll.isEmpty {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Clear finished") {
                        queue.remove(ids: Set(finishedAll.map(\.id)))
                        finishedLimit = 30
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
    }

    private func stateLabel(_ job: Job) -> String {
        switch job.state {
        case .done:
            return job.ms > 0 ? String(format: "Done · %.1f s", Double(job.ms) / 1000.0) : "Done"
        case .failed: return "Failed"
        case .cancelled: return "Cancelled"
        case .waiting: return "Waiting"
        case .drawing: return "Drawing"
        }
    }
}
