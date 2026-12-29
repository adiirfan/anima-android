import Darwin
import os
import SwiftUI
import UIKit

public enum DeviceStats {
    public static func footprintMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        return Int(info.phys_footprint / (1024 * 1024))
    }

    public static func availableMB() -> Int {
        Int(os_proc_available_memory() / (1024 * 1024))
    }

    public static func physicalMB() -> Int {
        Int(ProcessInfo.processInfo.physicalMemory / (1024 * 1024))
    }

    public static func thermalName(_ state: ProcessInfo.ThermalState = ProcessInfo.processInfo.thermalState) -> String {
        switch state {
        case .nominal: return "Nominal"
        case .fair: return "Fair"
        case .serious: return "Serious"
        case .critical: return "Critical"
        @unknown default: return "Unknown"
        }
    }

    /// Total thread CPU time (user + system) in seconds for this process — used for live idle CPU audit.
    public static func processCPUTimeSeconds() -> Double {
        var threadList: thread_act_array_t?
        var threadCount: mach_msg_type_number_t = 0
        guard task_threads(mach_task_self_, &threadList, &threadCount) == KERN_SUCCESS, let list = threadList else {
            return 0
        }
        defer {
            let size = vm_size_t(Int(threadCount) * MemoryLayout<thread_t>.size)
            vm_deallocate(mach_task_self_, vm_address_t(bitPattern: list), size)
        }
        var total = 0.0
        for i in 0..<Int(threadCount) {
            var info = thread_basic_info()
            var count = mach_msg_type_number_t(THREAD_INFO_MAX)
            let kr = withUnsafeMutablePointer(to: &info) {
                $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                    thread_info(list[i], thread_flavor_t(THREAD_BASIC_INFO), $0, &count)
                }
            }
            if kr == KERN_SUCCESS && (info.flags & TH_FLAGS_IDLE) == 0 {
                total += Double(info.user_time.seconds) + Double(info.user_time.microseconds) / 1e6
                total += Double(info.system_time.seconds) + Double(info.system_time.microseconds) / 1e6
            }
        }
        return total
    }
}

/// Collapsible usage bar. Strictly cancels its 1 Hz sampling task when hidden or backgrounded
/// (`0.0%` idle CPU, zero background wakeups).
public struct UsageMonitorView: View {
    @Environment(\.paper) private var p
    @Environment(\.scenePhase) private var scenePhase
    private let look = LookStore.shared

    @State private var open = true
    @State private var fpMB = 0
    @State private var availMB = 0
    @State private var cpuPct = 0.0
    @State private var thermal = "Nominal"
    @State private var batteryPct = 0
    @State private var charging = false

    public var body: some View {
        if look.statsShown {
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    if open {
                        Text(String(format: "RAM app %d MB · avail %d MB · CPU %.1f%%", fpMB, availMB, cpuPct))
                            .font(p.appFont(size: 11)).foregroundStyle(p.muted).lineLimit(1)
                        Text("Thermal \(thermal) · battery \(batteryPct)%\(charging ? " charging" : "") ▴")
                            .font(p.appFont(size: 11)).foregroundStyle(p.muted).lineLimit(1)
                    } else {
                        Text("RAM \(fpMB) MB · \(thermal) · \(batteryPct)% ▾")
                            .font(p.appFont(size: 11)).foregroundStyle(p.muted).lineLimit(1)
                    }
                }
                .contentShape(Rectangle())
                .onTapGesture { open.toggle() }
                Spacer()
                Button("Hide") { look.statsShown = false }
                    .font(p.appFont(size: 11, weight: .semibold))
                    .foregroundStyle(p.link)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 4)
            .task(id: scenePhase) {
                guard scenePhase == .active else { return }
                UIDevice.current.isBatteryMonitoringEnabled = true
                var lastCPU = DeviceStats.processCPUTimeSeconds()
                var lastWall = DispatchTime.now().uptimeNanoseconds
                while !Task.isCancelled {
                    let nowWall = DispatchTime.now().uptimeNanoseconds
                    let nowCPU = DeviceStats.processCPUTimeSeconds()
                    let dt = max(Double(nowWall - lastWall) / 1e9, 0.001)
                    let cores = Double(max(ProcessInfo.processInfo.activeProcessorCount, 1))
                    cpuPct = min(max((nowCPU - lastCPU) / dt / cores * 100.0, 0), 100)
                    lastCPU = nowCPU
                    lastWall = nowWall
                    fpMB = DeviceStats.footprintMB()
                    availMB = DeviceStats.availableMB()
                    thermal = DeviceStats.thermalName()
                    let bl = UIDevice.current.batteryLevel
                    batteryPct = bl >= 0 ? Int((bl * 100).rounded()) : 0
                    charging = UIDevice.current.batteryState == .charging || UIDevice.current.batteryState == .full
                    try? await Task.sleep(for: .seconds(1))
                }
            }
        }
    }
}
