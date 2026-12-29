import SwiftUI

public enum AppTab: Hashable, Identifiable {
    case create
    case chat
    case gallery
    case queue
    case settings

    public var id: Self { self }
}

public struct AppRootView: View {
    @Environment(\.paper) private var p
    @Environment(\.scenePhase) private var scenePhase

    private let queue = QueueStore.shared
    private let runner = QueueRunner.shared
    private let gallery = GalleryStore.shared
    private let downloader = ModelDownloader.shared
    private let look = LookStore.shared

    @State private var selectedTab: AppTab = .create
    @State private var createVM = CreateViewModel()
    @State private var notifEntry: GalleryEntry?
    @State private var showSetupSheet = false

    public init() {}

    public var body: some View {
        let waiting = queue.waitingCount()
        let tabs = TabView(selection: $selectedTab) {
            Tab("Create", systemImage: "paintbrush.pointed.fill", value: AppTab.create) {
                NavigationStack {
                    CreateView(
                        vm: createVM,
                        onOpenQueue: { selectedTab = .queue },
                        onOpenGallery: { selectedTab = .gallery }
                    )
                }
            }

            Tab("Chat", systemImage: "bubble.left.and.text.bubble.right.fill", value: AppTab.chat) {
                NavigationStack {
                    ChatView(onOpenGallery: { selectedTab = .gallery })
                }
            }

            Tab("Gallery", systemImage: "photo.on.rectangle.angled", value: AppTab.gallery) {
                NavigationStack {
                    GalleryView(onUsePrompt: { e in
                        createVM.applyGalleryEntry(e)
                        selectedTab = .create
                    })
                }
            }

            Tab("Queue", systemImage: "list.bullet.rectangle.portrait", value: AppTab.queue) {
                NavigationStack {
                    QueueView(onUsePrompt: { e in
                        createVM.applyGalleryEntry(e)
                        selectedTab = .create
                    })
                }
            }
            .badge(waiting)

            Tab("Settings", systemImage: "gearshape.fill", value: AppTab.settings) {
                NavigationStack {
                    SettingsView()
                }
            }
        }
        .tabViewStyle(.sidebarAdaptable)
        .tint(p.accent)

        ZStack(alignment: .top) {
            Group {
                if #available(iOS 26.1, *) {
                    tabs
                        .tabBarMinimizeBehavior(.onScrollDown)
                        .tabViewBottomAccessory(isEnabled: runner.isRunning) {
                            ActiveDrawAccessory(
                                label: runner.activeProgressText.isEmpty ? "Drawing…" : runner.activeProgressText,
                                fraction: runner.activeFraction
                            ) {
                                selectedTab = .queue
                            }
                        }
                } else if #available(iOS 26.0, *) {
                    tabs
                        .tabBarMinimizeBehavior(.onScrollDown)
                } else {
                    tabs
                }
            }
            if look.statsShown {
                UsageMonitorView()
                    .background(.ultraThinMaterial, in: Capsule())
                    .padding(.horizontal, 12)
                    .padding(.top, 2)
                    .allowsHitTesting(true)
            }
        }
        .fullScreenCover(isPresented: $showSetupSheet) {
            NavigationStack {
                SetupView {
                    showSetupSheet = false
                    if ModelCatalog.pictureModels.contains(where: { downloader.isInstalled($0.id) }) {
                        selectedTab = .create
                    } else if ModelCatalog.chatModels.contains(where: { downloader.isInstalled($0.id) }) {
                        selectedTab = .chat
                    }
                }
            }
            .environment(\.paper, p)
        }
        .sheet(item: $notifEntry) { entry in
            NavigationStack {
                PictureDetailView(
                    entry: entry,
                    onUsePrompt: { e in
                        createVM.applyGalleryEntry(e)
                        notifEntry = nil
                        selectedTab = .create
                    },
                    onDeleted: { notifEntry = nil }
                )
            }
            .environment(\.paper, p)
        }
        .onAppear {
            if !downloader.hasAnyInstalled {
                showSetupSheet = true
            }
        }
        .onChange(of: downloader.hasAnyInstalled) { _, hasAny in
            if !hasAny {
                showSetupSheet = true
            }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active {
                downloader.refreshInstalled()
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: .animaOpenGalleryEntry)) { note in
            if let entryId = note.object as? String,
               let entry = gallery.entries.first(where: { $0.id == entryId }) {
                showSetupSheet = false
                notifEntry = entry
            }
        }
    }
}

private struct ActiveDrawAccessory: View {
    @Environment(\.paper) private var p
    let label: String
    let fraction: Double
    let onTap: () -> Void

    var body: some View {
        Button(action: onTap) {
            HStack(spacing: 10) {
                ProgressView()
                    .controlSize(.small)
                Text(label)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(p.text)
                    .lineLimit(1)
                Spacer()
                if fraction > 0 {
                    Text("\(Int((min(max(fraction, 0), 1) * 100).rounded()))%")
                        .font(.caption2.weight(.bold).monospacedDigit())
                        .foregroundStyle(p.link)
                }
                Image(systemName: "chevron.right")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(p.muted)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 6)
        }
        .buttonStyle(.plain)
    }
}

public extension Notification.Name {
    static let animaOpenGalleryEntry = Notification.Name("animaOpenGalleryEntry")
}
