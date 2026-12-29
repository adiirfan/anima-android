import Foundation
import UIKit

/// Tracks app foreground state to prevent iOS 27 cold-launch `inactive` silent-zero Metal runs
/// and cleanly cancel in-flight GPU work when backgrounded (`ANIMA_MTL_ERR_CANCELLED` instead of `BG_DENIED`).
public final class ForegroundMonitor: @unchecked Sendable {
    public static let shared = ForegroundMonitor()

    private let lock = NSLock()
    private var backgrounded: Bool = false
    private var active: Bool = true
    private var waiters: [CheckedContinuation<Void, Never>] = []
    private var onBecameActiveCallbacks: [() -> Void] = []

    private init() {
        let nc = NotificationCenter.default
        nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: .main) { [weak self] _ in
            guard let self else { return }
            self.lock.lock()
            self.backgrounded = true
            self.active = false
            self.lock.unlock()
        }
        nc.addObserver(forName: UIApplication.willResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
            guard let self else { return }
            self.lock.lock()
            self.active = false
            self.lock.unlock()
        }
        nc.addObserver(forName: UIApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            guard let self else { return }
            self.lock.lock()
            self.backgrounded = false
            self.active = true
            let pending = self.waiters
            self.waiters.removeAll()
            let cbs = self.onBecameActiveCallbacks
            self.lock.unlock()
            pending.forEach { $0.resume() }
            cbs.forEach { $0() }
        }
    }

    @MainActor
    public func syncInitialState() {
        let st = UIApplication.shared.applicationState
        lock.lock()
        active = (st == .active)
        backgrounded = (st == .background)
        let pending = active ? waiters : []
        if active { waiters.removeAll() }
        lock.unlock()
        pending.forEach { $0.resume() }
    }

    public var isBackgrounded: Bool {
        lock.lock()
        defer { lock.unlock() }
        return backgrounded
    }

    public var isActive: Bool {
        lock.lock()
        defer { lock.unlock() }
        return active
    }

    public func onBecomeActive(_ cb: @escaping () -> Void) {
        lock.lock()
        onBecameActiveCallbacks.append(cb)
        lock.unlock()
    }

    private func enqueueWaiter(_ cont: CheckedContinuation<Void, Never>) -> Bool {
        lock.lock()
        if active {
            lock.unlock()
            return false
        }
        waiters.append(cont)
        lock.unlock()
        return true
    }

    private func drainWaiters() -> [CheckedContinuation<Void, Never>] {
        lock.lock()
        let pending = waiters
        waiters.removeAll()
        lock.unlock()
        return pending
    }

    /// Waits until the scene is `.active` (up to `timeoutSeconds` as safety guard).
    public func waitUntilActive(timeoutSeconds: Double = 5.0) async {
        await MainActor.run { self.syncInitialState() }
        if isActive { return }
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            if !enqueueWaiter(cont) {
                cont.resume()
                return
            }
            Task.detached { [weak self] in
                try? await Task.sleep(for: .seconds(timeoutSeconds))
                guard let self else { return }
                self.drainWaiters().forEach { $0.resume() }
            }
        }
    }
}

/// Thread-safe cancellation flag shared across Metal callbacks and UI cancel actions.
public final class CancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var backgroundCancelled = false

    public init() {}

    public func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    public func cancelForBackground() {
        lock.lock()
        cancelled = true
        backgroundCancelled = true
        lock.unlock()
    }

    public var isCancelled: Bool {
        if ForegroundMonitor.shared.isBackgrounded {
            cancelForBackground()
        }
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    public var wasBackgroundCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return backgroundCancelled
    }
}
