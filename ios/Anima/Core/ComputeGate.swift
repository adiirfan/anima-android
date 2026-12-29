import AnimaMetal
import Foundation
import UIKit

/// Serializes Chat and Queue drawing (mirroring `NpuGate.kt`), giving chat priority between jobs
/// and releasing Metal / chat memory cleanly on switch or memory pressure.
public actor ComputeGate {
    public static let shared = ComputeGate()

    private var busy = false
    private var chatWaiters: [CheckedContinuation<Void, Never>] = []
    private var drawWaiters: [CheckedContinuation<Void, Never>] = []

    private init() {
        NotificationCenter.default.addObserver(
            forName: UIApplication.didReceiveMemoryWarningNotification,
            object: nil, queue: .main
        ) { _ in
            Task.detached(priority: .utility) {
                await ComputeGate.shared.handleMemoryWarning()
            }
        }
    }

    private func handleMemoryWarning() {
        if !busy {
            AnimaChat.unload()
            AnimaEngine.reset()
        }
    }

    private func acquire(chat: Bool) async {
        if !busy && (chat || chatWaiters.isEmpty) {
            busy = true
            return
        }
        await withCheckedContinuation { cont in
            if chat { chatWaiters.append(cont) }
            else { drawWaiters.append(cont) }
        }
    }

    private func release() {
        if !chatWaiters.isEmpty {
            let next = chatWaiters.removeFirst()
            next.resume()
        } else if !drawWaiters.isEmpty {
            let next = drawWaiters.removeFirst()
            next.resume()
        } else {
            busy = false
        }
    }

    public func withChat<T: Sendable>(_ body: @Sendable () async throws -> T) async rethrows -> T {
        await acquire(chat: true)
        defer { release() }
        AnimaEngine.reset()
        return try await body()
    }

    public func withDrawing<T: Sendable>(_ body: @Sendable () async throws -> T) async rethrows -> T {
        await acquire(chat: false)
        defer {
            AnimaEngine.reset()
            release()
        }
        AnimaChat.unload()
        return try await body()
    }
}
