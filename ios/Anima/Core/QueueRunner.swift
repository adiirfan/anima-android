import AnimaMetal
import Foundation
import Observation
import UIKit
import UserNotifications

@MainActor
@Observable
public final class QueueRunner {
    public static let shared = QueueRunner()

    public var isRunning: Bool = false
    public var activeJobId: String?
    public var activeProgressText: String = ""
    public var activeFraction: Double = 0

    private var workerTask: Task<Void, Never>?
    private var currentCancel: CancelToken?

    private init() {
        ForegroundMonitor.shared.onBecomeActive { [weak self] in
            Task { @MainActor in
                self?.kick()
            }
        }
    }

    public func kick() {
        guard !isRunning else { return }
        guard QueueStore.shared.nextWaiting() != nil else { return }
        isRunning = true
        workerTask = Task.detached(priority: .userInitiated) { [weak self] in
            await self?.runLoop()
        }
    }

    public func cancelJob(_ id: String) {
        if activeJobId == id {
            currentCancel?.cancel()
        } else {
            QueueStore.shared.update(id) { j in
                var c = j
                c.state = .cancelled
                return c
            }
        }
    }

    private func runLoop() async {
        defer {
            Task { @MainActor in
                UIApplication.shared.isIdleTimerDisabled = false
                self.isRunning = false
                self.activeJobId = nil
                self.activeProgressText = ""
                self.activeFraction = 0
                self.currentCancel = nil
                self.workerTask = nil
            }
        }

        while true {
            if ForegroundMonitor.shared.isBackgrounded { return }
            let next = await MainActor.run { QueueStore.shared.nextWaiting() }
            guard let job = next else { return }

            let token = CancelToken()
            await MainActor.run {
                self.currentCancel = token
                self.activeJobId = job.id
                self.activeProgressText = "Starting…"
                self.activeFraction = 0
                UIApplication.shared.isIdleTimerDisabled = true
                QueueStore.shared.update(job.id) { j in
                    var c = j; c.state = .drawing; c.error = nil; return c
                }
            }

            do {
                let autoPhotos = UserDefaults.standard.bool(forKey: "autoSavePhotos")
                let result = try await ComputeGate.shared.withDrawing {
                    try await MetalDrawer.draw(job: job, cancel: token) { step, total, label in
                        let frac = total > 0 ? Double(step) / Double(total) : 0
                        Task { @MainActor in
                            self.activeFraction = frac
                            self.activeProgressText = label
                        }
                    }
                }
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    let kind = (job.sourceFile != nil && ["klein", "fibo"].contains(job.model)) ? "edit" : "picture"
                    let entry: GalleryEntry?
                    if result.isVideo, let videoURL = result.videoURL {
                        entry = GalleryStore.shared.registerVideo(
                            fileURL: videoURL, width: result.width, height: result.height,
                            prompt: job.prompt, seed: job.seed, steps: job.steps, ms: result.ms,
                            sampler: job.sampler, scheduler: job.scheduler, loras: job.loras,
                            autoSaveToPhotos: autoPhotos
                        )
                    } else if let cg = result.image {
                        entry = try? GalleryStore.shared.savePNG(
                            cgImage: cg, prompt: job.prompt, seed: job.seed, steps: job.steps,
                            ms: result.ms, kind: kind, sampler: job.sampler, scheduler: job.scheduler,
                            loras: job.loras, autoSaveToPhotos: autoPhotos
                        )
                    } else {
                        entry = nil
                    }
                    QueueStore.shared.update(job.id) { j in
                        var c = j
                        c.state = .done
                        c.resultFile = entry?.fileName
                        c.resultIsVideo = result.isVideo
                        c.width = result.width
                        c.height = result.height
                        c.ms = result.ms
                        c.error = nil
                        return c
                    }
                    if let entry {
                        Self.notifyReady(entry: entry, modelName: job.modelDisplayName)
                    }
                }
            } catch {
                let mtlErr = error as? AnimaMetalError
                let wasBg = token.wasBackgroundCancelled || (mtlErr?.isBackgroundDenied == true)
                let wasCancel = mtlErr?.isCancelled == true || token.isCancelled
                await MainActor.run {
                    UIApplication.shared.isIdleTimerDisabled = false
                    QueueStore.shared.update(job.id) { j in
                        var c = j
                        if wasBg {
                            // Paused by iOS backgrounding: requeue cleanly without incrementing tries
                            c.state = .waiting
                            c.error = nil
                        } else if wasCancel {
                            c.state = .cancelled
                            c.error = nil
                        } else {
                            c.state = .failed
                            c.error = error.localizedDescription
                        }
                        return c
                    }
                }
                if wasBg { return }
            }
        }
    }

    private static func notifyReady(entry: GalleryEntry, modelName: String) {
        let content = UNMutableNotificationContent()
        content.title = entry.isVideo ? "Clip ready" : "Picture ready"
        content.body = "\(modelName): \(entry.prompt.prefix(80))"
        content.sound = .default
        content.userInfo = ["entryId": entry.id]
        let req = UNNotificationRequest(identifier: "anima-ready-\(entry.id)", content: content, trigger: nil)
        UNUserNotificationCenter.current().add(req)
    }
}
