import AnimaMetal
import SwiftUI
import UIKit

public struct SettingsView: View {
    @Environment(\.paper) private var p

    private let look = LookStore.shared
    private let chat = ChatController.shared
    private let downloader = ModelDownloader.shared
    @State private var readerUseGPU = MetalDrawer.readerUsesGPU()
    @State private var streamPref = MetalDrawer.streamPreference().rawValue
    @State private var gpuName = "Apple Metal GPU"
    @State private var workingSetMB = 0
    @State private var showLicences = false
    @State private var oflText = ""

    public init() {}

    public var body: some View {
        let availMB = DeviceStats.availableMB()
        let physMB = DeviceStats.physicalMB()

        ZStack {
            GlassCanvasBackground()
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    SectionLabel("Models & compute")
                    PaperCard(horizontal: 16, vertical: 0) {
                        NavigationLink {
                            ModelsView()
                        } label: {
                            PaperRow {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("Model management")
                                        .font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                                    Text("\(downloader.installedCount) of \(ModelCatalog.all.count) installed")
                                        .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                                }
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 13, weight: .semibold)).foregroundStyle(p.muted)
                            }
                        }
                        .buttonStyle(.plain)

                        NavigationLink {
                            LoRAsView()
                        } label: {
                            PaperRow {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text("LoRAs")
                                        .font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                                    Text("Import and manage style add-ons")
                                        .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                                }
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 13, weight: .semibold)).foregroundStyle(p.muted)
                            }
                        }
                        .buttonStyle(.plain)

                        VStack(alignment: .leading, spacing: 8) {
                            Text("Chat model")
                                .font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            SegmentedBar(
                                options: ["Qwen3.5 0.8B", "Ling-3.0-tiny"],
                                selected: chat.selectedChatModelId == "ling" ? 1 : 0
                            ) { idx in
                                chat.selectedChatModelId = idx == 1 ? "ling" : "smallchat"
                            }
                        }.padding(.vertical, 12)
                        Rectangle().fill(p.divider).frame(height: 0.7)

                        PaperRow {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Prompt reader on GPU")
                                    .font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                                Text("Uses Metal for prompt encoding and chat")
                                    .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                            }
                            Spacer()
                            Toggle("", isOn: $readerUseGPU)
                                .labelsHidden()
                                .tint(p.accent)
                                .onChange(of: readerUseGPU) { _, v in
                                    UserDefaults.standard.set(v, forKey: "readerUseGPU")
                                    Task.detached(priority: .utility) { AnimaChat.unload() }
                                }
                        }

                        VStack(alignment: .leading, spacing: 8) {
                            Text("Memory streaming")
                                .font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            SegmentedBar(options: ["Auto", "Streamed", "Resident"], selected: streamPref) { idx in
                                streamPref = idx
                                UserDefaults.standard.set(idx, forKey: "streamPreference")
                            }
                            Text("Auto streams larger models from storage to stay safely inside iOS memory limits.")
                                .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                        }.padding(.vertical, 12)
                    }

                    SectionLabel("Appearance")
                    PaperCard(horizontal: 16, vertical: 0) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Style").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            SegmentedBar(
                                options: AppStyle.allCases.map(\.label),
                                selected: AppStyle.allCases.firstIndex(of: look.style) ?? 0
                            ) { idx in
                                look.style = AppStyle.allCases[idx]
                            }
                        }.padding(.vertical, 12)
                        Rectangle().fill(p.divider).frame(height: 0.7)

                        VStack(alignment: .leading, spacing: 8) {
                            Text("Theme").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            SegmentedBar(
                                options: ["Phone", "Light", "Black"],
                                selected: ThemeMode.allCases.firstIndex(of: look.mode) ?? 0
                            ) { idx in
                                look.mode = ThemeMode.allCases[idx]
                            }
                        }.padding(.vertical, 12)
                        Rectangle().fill(p.divider).frame(height: 0.7)

                        VStack(alignment: .leading, spacing: 8) {
                            Text("App icon").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            HStack(spacing: 10) {
                                ForEach(AppIconOption.allCases) { opt in
                                    Button {
                                        look.applyIcon(opt)
                                    } label: {
                                        VStack(spacing: 4) {
                                            Group {
                                                if let ui = UIImage(named: "Preview\(opt.rawValue)") {
                                                    Image(uiImage: ui).resizable().scaledToFill()
                                                } else {
                                                    p.well
                                                }
                                            }
                                            .frame(width: 56, height: 56)
                                            .clipShape(RoundedRectangle(cornerRadius: p.corner(13), style: .continuous))
                                            .overlay(
                                                RoundedRectangle(cornerRadius: p.corner(13), style: .continuous)
                                                    .stroke(look.icon == opt ? p.accent : p.line, lineWidth: look.icon == opt ? 2.5 : 0.8)
                                            )
                                            Text(opt.label)
                                                .font(p.appFont(size: 11, weight: look.icon == opt ? .semibold : .regular))
                                                .foregroundStyle(look.icon == opt ? p.link : p.muted)
                                        }
                                    }
                                    .buttonStyle(.plain)
                                    .frame(maxWidth: .infinity)
                                }
                            }
                        }.padding(.vertical, 12)
                    }

                    SectionLabel("Preferences")
                    PaperCard(horizontal: 16, vertical: 0) {
                        PaperRow {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Auto-save to Photos")
                                    .font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                                Text("Also add finished pictures & clips to your photo library")
                                    .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                            }
                            Spacer()
                            Toggle("", isOn: Binding(get: { look.autoSavePhotos }, set: { look.autoSavePhotos = $0 }))
                                .labelsHidden().tint(p.accent)
                        }
                        PaperRow(divider: false) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Show usage bar")
                                    .font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                                Text("RAM, CPU, thermal and battery strip at top")
                                    .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                            }
                            Spacer()
                            Toggle("", isOn: Binding(get: { look.statsShown }, set: { look.statsShown = $0 }))
                                .labelsHidden().tint(p.accent)
                        }
                    }

                    SectionLabel("About")
                    PaperCard(horizontal: 16, vertical: 0) {
                        PaperRow {
                            Text("Version").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            Spacer()
                            Text(Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "1.0")
                                .font(p.appFont(size: 13)).foregroundStyle(p.muted)
                        }
                        PaperRow {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("GPU").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                                Text(gpuName).font(p.appFont(size: 12)).foregroundStyle(p.muted)
                            }
                            Spacer()
                            Text(workingSetMB > 0 ? "\(workingSetMB) MB max" : "Metal 3")
                                .font(p.appFont(size: 12, weight: .semibold)).foregroundStyle(p.link)
                        }
                        PaperRow {
                            Text("Memory").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                            Spacer()
                            Text("\(availMB) MB free / \(physMB) MB RAM")
                                .font(p.appFont(size: 12)).foregroundStyle(p.muted)
                        }
                        Button { showLicences = true } label: {
                            PaperRow(divider: false) {
                                Text("Licences").font(p.appFont(size: 15, weight: .medium)).foregroundStyle(p.text)
                                Spacer()
                                Image(systemName: "chevron.right")
                                    .font(.system(size: 13, weight: .semibold)).foregroundStyle(p.muted)
                            }
                        }.buttonStyle(.plain)
                    }
                    Spacer().frame(height: 24)
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 8)
            }
        }
        .navigationTitle("Settings")
        .task {
            if let info = try? AnimaEngine.probe() {
                gpuName = info.name
                workingSetMB = Int(info.recommendedWorkingSetBytes / (1024 * 1024))
            }
            if let u = Bundle.main.url(forResource: "PlusJakartaSans-OFL", withExtension: "txt"),
               let txt = try? String(contentsOf: u, encoding: .utf8) {
                oflText = txt
            }
        }
        .sheet(isPresented: $showLicences) {
            NavigationStack {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        Text("Model licences").font(.headline)
                        ForEach(ModelCatalog.all) { m in
                            VStack(alignment: .leading, spacing: 2) {
                                Text(m.title).font(.subheadline.weight(.semibold))
                                Text(m.licence).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        if !oflText.isEmpty {
                            Divider()
                            Text("Plus Jakarta Sans (OFL)").font(.headline)
                            Text(oflText).font(.system(.caption2, design: .monospaced))
                        }
                    }
                    .padding(16)
                }
                .navigationTitle("Licences")
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Done") { showLicences = false }
                    }
                }
            }
        }
    }
}
