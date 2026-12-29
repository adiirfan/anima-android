import SwiftUI
import UIKit

/// Subtle adaptive ambient backdrop so iOS 26/27 Liquid Glass surfaces refract cleanly without hurting readability or power.
public struct GlassCanvasBackground: View {
    @Environment(\.paper) private var p
    @Environment(\.colorScheme) private var scheme

    public init() {}

    public var body: some View {
        if p.isGlass {
            let dark = LookStore.shared.isDark(systemScheme: scheme)
            ZStack {
                p.background
                LinearGradient(
                    colors: dark
                        ? [Color(hex: 0x162140, alpha: 0.45), Color.clear, Color(hex: 0x241538, alpha: 0.30)]
                        : [Color(hex: 0xDCE6FF, alpha: 0.55), Color(hex: 0xF5F6FA, alpha: 0.15), Color(hex: 0xF1E4F8, alpha: 0.38)],
                    startPoint: .topLeading,
                    endPoint: .bottomTrailing
                )
            }
            .ignoresSafeArea()
        } else {
            p.background.ignoresSafeArea()
        }
    }
}

public extension View {
    /// Applies native iOS 26+ Liquid Glass (`glassEffect`) with an `.ultraThinMaterial` fallback on iOS 18–25.
    @ViewBuilder
    nonisolated func animaGlass<S: Shape>(_ shape: S, tint: Color? = nil, interactive: Bool = false) -> some View {
        if #available(iOS 26.0, *) {
            let base: Glass = {
                var g = Glass.regular
                if let tint { g = g.tint(tint) }
                if interactive { g = g.interactive() }
                return g
            }()
            self.glassEffect(base, in: shape)
        } else {
            self
                .background {
                    if let tint {
                        shape.fill(tint.opacity(0.22))
                            .background(.ultraThinMaterial, in: shape)
                    } else {
                        shape.fill(.ultraThinMaterial)
                    }
                }
                .overlay(shape.stroke(Color.primary.opacity(0.12), lineWidth: 0.6))
        }
    }
}

/// Off-main-thread cached local image loader (`GalleryStore` bounded 48 MB `NSCache`).
public struct AsyncLocalImage: View {
    let url: URL
    var maxPixel: Int = 1024
    var contentMode: ContentMode = .fill

    @State private var image: UIImage?

    public init(url: URL, maxPixel: Int = 1024, contentMode: ContentMode = .fill) {
        self.url = url
        self.maxPixel = maxPixel
        self.contentMode = contentMode
    }

    public var body: some View {
        Group {
            if let image {
                Image(uiImage: image)
                    .resizable()
                    .aspectRatio(contentMode: contentMode)
            } else {
                Color.secondary.opacity(0.12)
            }
        }
        .task(id: url) {
            if let hit = GalleryStore.shared.cachedLocalImage(url: url, maxPixel: maxPixel) {
                image = hit
            } else {
                image = await GalleryStore.shared.loadLocalImage(url: url, maxPixel: maxPixel)
            }
        }
    }
}

public struct PaperCard<Content: View>: View {
    @Environment(\.paper) private var p
    private let padding: EdgeInsets
    private let content: () -> Content

    public init(padding: EdgeInsets = EdgeInsets(top: 16, leading: 16, bottom: 16, trailing: 16), @ViewBuilder content: @escaping () -> Content) {
        self.padding = padding
        self.content = content
    }

    public init(horizontal: CGFloat, vertical: CGFloat = 0, @ViewBuilder content: @escaping () -> Content) {
        self.padding = EdgeInsets(top: vertical, leading: horizontal, bottom: vertical, trailing: horizontal)
        self.content = content
    }

    public var body: some View {
        let shape = RoundedRectangle(cornerRadius: p.corner(20), style: .continuous)
        VStack(alignment: .leading, spacing: 0) {
            content()
        }
        .padding(padding)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background {
            if p.isGlass {
                shape.fill(p.card)
            } else {
                shape.fill(p.card)
            }
        }
        .overlay(shape.stroke(p.cardLine, lineWidth: p.isGlass ? 0.8 : 1))
        .shadow(color: p.cardShadow ? Color(hex: 0x15171C, alpha: 0.06) : .clear, radius: 3, x: 0, y: 1)
    }
}

public struct SectionLabel: View {
    @Environment(\.paper) private var p
    let text: String
    var trailing: AnyView? = nil

    public init(_ text: String, trailing: AnyView? = nil) {
        self.text = text
        self.trailing = trailing
    }

    public var body: some View {
        if p.holo {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(text.uppercased())
                        .font(p.appFont(size: 13, weight: .bold))
                        .tracking(0.5)
                        .foregroundStyle(p.link)
                    Spacer()
                    if let trailing { trailing }
                }
                Rectangle().fill(p.glow.opacity(0.6)).frame(height: 1)
            }
            .padding(.horizontal, 4)
            .padding(.top, 8)
        } else {
            HStack {
                Text(text)
                    .font(p.appFont(size: 13, weight: .semibold))
                    .foregroundStyle(p.muted)
                Spacer()
                if let trailing { trailing }
            }
            .padding(.horizontal, 4)
            .padding(.top, 4)
        }
    }
}

public struct PillButton: View {
    @Environment(\.paper) private var p
    let text: String
    var selected: Bool = false
    var isChoice: Bool = false
    var enabled: Bool = true
    let action: () -> Void

    public init(_ text: String, selected: Bool = false, isChoice: Bool = false, enabled: Bool = true, action: @escaping () -> Void) {
        self.text = text
        self.selected = selected
        self.isChoice = isChoice
        self.enabled = enabled
        self.action = action
    }

    public var body: some View {
        Button(action: action) {
            if p.holo {
                VStack(spacing: 5) {
                    Text(text)
                        .font(p.appFont(size: 14, weight: selected ? .semibold : .regular))
                        .lineLimit(1)
                        .foregroundStyle(enabled ? p.text : p.muted)
                    if isChoice || selected {
                        RoundedRectangle(cornerRadius: 1)
                            .fill(selected ? p.glow : p.switchOff)
                            .frame(height: 3)
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .frame(minHeight: 40)
                .background(p.button, in: RoundedRectangle(cornerRadius: 2))
                .overlay(RoundedRectangle(cornerRadius: 2).stroke(p.buttonEdge, lineWidth: 1))
            } else if p.isGlass {
                Text(text)
                    .font(p.appFont(size: 13, weight: selected ? .semibold : .medium))
                    .lineLimit(1)
                    .foregroundStyle(enabled ? (selected ? p.onSelected : p.text) : p.muted)
                    .padding(.horizontal, 13)
                    .frame(minHeight: 34)
                    .animaGlass(Capsule(), tint: selected ? p.accent : nil, interactive: enabled)
            } else {
                Text(text)
                    .font(p.appFont(size: 13, weight: selected ? .semibold : .medium))
                    .lineLimit(1)
                    .foregroundStyle(enabled ? (selected ? p.onSelected : p.text) : p.muted)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 32)
                    .background(selected ? p.selected : p.card, in: Capsule())
                    .overlay(Capsule().stroke(selected ? .clear : p.line, lineWidth: 1))
            }
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
    }
}

public struct BigButton: View {
    @Environment(\.paper) private var p
    let text: String
    var systemImage: String? = nil
    var enabled: Bool = true
    var busy: Bool = false
    let action: () -> Void

    @State private var tapTick = 0

    public init(_ text: String, systemImage: String? = nil, enabled: Bool = true, busy: Bool = false, action: @escaping () -> Void) {
        self.text = text
        self.systemImage = systemImage
        self.enabled = enabled
        self.busy = busy
        self.action = action
    }

    public var body: some View {
        let label = HStack(spacing: 8) {
            if busy {
                ProgressView()
                    .tint(p.holo ? (enabled ? p.buttonText : p.muted) : p.onAccent)
                    .scaleEffect(0.85)
            } else if let systemImage {
                Image(systemName: systemImage)
                    .font(.system(size: 17, weight: .semibold))
            }
            Text(text)
                .font(p.appFont(size: p.holo ? 16 : 17, weight: .bold))
        }
        .frame(maxWidth: .infinity)
        .frame(height: 52)

        if p.isGlass {
            if #available(iOS 26.0, *) {
                Button {
                    tapTick += 1
                    action()
                } label: {
                    label
                        .foregroundStyle(enabled ? p.onAccent : p.muted)
                }
                .buttonStyle(.glassProminent)
                .buttonBorderShape(.capsule)
                .tint(enabled ? p.accent : p.line)
                .disabled(!enabled)
                .sensoryFeedback(.impact(flexibility: .soft), trigger: tapTick)
            } else {
                Button {
                    tapTick += 1
                    action()
                } label: {
                    label
                        .foregroundStyle(enabled ? p.onAccent : p.muted)
                        .background(enabled ? p.accent : p.line, in: Capsule())
                }
                .buttonStyle(.plain)
                .disabled(!enabled)
                .sensoryFeedback(.impact(flexibility: .soft), trigger: tapTick)
            }
        } else {
            Button(action: action) {
                label
                    .foregroundStyle(p.holo ? (enabled ? p.buttonText : p.muted) : (enabled ? p.onAccent : p.muted))
                    .background {
                        if p.holo {
                            RoundedRectangle(cornerRadius: 2).fill(p.button)
                        } else {
                            Capsule().fill(enabled ? p.accent : p.line)
                        }
                    }
                    .overlay {
                        if p.holo {
                            RoundedRectangle(cornerRadius: 2).stroke(p.buttonEdge, lineWidth: 1)
                                .overlay(alignment: .bottom) {
                                    if enabled { Rectangle().fill(p.glow).frame(height: 2) }
                                }
                        }
                    }
            }
            .buttonStyle(.plain)
            .disabled(!enabled)
        }
    }
}

public struct SegmentedBar: View {
    @Environment(\.paper) private var p
    let options: [String]
    let selected: Int
    let onSelect: (Int) -> Void

    public var body: some View {
        if p.isGlass {
            Picker("", selection: Binding(get: { selected }, set: { onSelect($0) })) {
                ForEach(options.indices, id: \.self) { i in
                    Text(options[i]).tag(i)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
        } else if p.holo {
            HStack(spacing: 6) {
                ForEach(options.indices, id: \.self) { i in
                    PillButton(options[i], selected: i == selected, isChoice: true) { onSelect(i) }
                        .frame(maxWidth: .infinity)
                }
            }
        } else {
            HStack(spacing: 4) {
                ForEach(options.indices, id: \.self) { i in
                    let on = i == selected
                    Button { onSelect(i) } label: {
                        Text(options[i])
                            .font(p.appFont(size: 13, weight: on ? .semibold : .medium))
                            .foregroundStyle(on ? p.text : p.muted)
                            .frame(maxWidth: .infinity)
                            .frame(height: 38)
                            .background(on ? p.segmentOn : .clear, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(4)
            .background(p.well, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous).stroke(p.cardLine, lineWidth: 1))
        }
    }
}

public struct FlowLayout: Layout {
    var spacing: CGFloat = 6

    public func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxW = proposal.width ?? .infinity
        var x: CGFloat = 0, y: CGFloat = 0, rowH: CGFloat = 0, widthUsed: CGFloat = 0
        for sv in subviews {
            let sz = sv.sizeThatFits(.unspecified)
            if x + sz.width > maxW && x > 0 {
                x = 0
                y += rowH + spacing
                rowH = 0
            }
            x += sz.width + spacing
            widthUsed = max(widthUsed, x - spacing)
            rowH = max(rowH, sz.height)
        }
        return CGSize(width: proposal.width ?? widthUsed, height: y + rowH)
    }

    public func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, rowH: CGFloat = 0
        for sv in subviews {
            let sz = sv.sizeThatFits(.unspecified)
            if x + sz.width > bounds.maxX && x > bounds.minX {
                x = bounds.minX
                y += rowH + spacing
                rowH = 0
            }
            sv.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(sz))
            x += sz.width + spacing
            rowH = max(rowH, sz.height)
        }
    }
}

public struct PillChoices: View {
    let options: [String]
    let selected: Int
    var enabled: Bool = true
    var enabledAt: ((Int) -> Bool)? = nil
    let onSelect: (Int) -> Void

    public init(_ options: [String], selected: Int, enabled: Bool = true, enabledAt: ((Int) -> Bool)? = nil, onSelect: @escaping (Int) -> Void) {
        self.options = options
        self.selected = selected
        self.enabled = enabled
        self.enabledAt = enabledAt
        self.onSelect = onSelect
    }

    public var body: some View {
        FlowLayout(spacing: 6) {
            ForEach(options.indices, id: \.self) { i in
                PillButton(options[i], selected: i == selected, isChoice: true, enabled: enabled && (enabledAt?(i) ?? true)) {
                    onSelect(i)
                }
            }
        }
    }
}

public struct DashedButton: View {
    @Environment(\.paper) private var p
    let text: String
    var systemImage: String? = nil
    var enabled: Bool = true
    let action: () -> Void

    public var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                if let systemImage {
                    Image(systemName: systemImage).font(.system(size: 14, weight: .medium))
                }
                Text(text).font(p.appFont(size: 13, weight: .medium))
            }
            .foregroundStyle(enabled ? (p.isGlass ? p.text : p.muted) : p.line)
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .frame(minHeight: p.holo ? 40 : 36)
            .background {
                if p.holo {
                    RoundedRectangle(cornerRadius: 2).fill(p.button)
                } else if p.isGlass {
                    Capsule().fill(p.well)
                } else {
                    RoundedRectangle(cornerRadius: 10, style: .continuous).fill(p.well)
                }
            }
            .overlay {
                if p.holo {
                    RoundedRectangle(cornerRadius: 2).stroke(p.buttonEdge, lineWidth: 1)
                } else if p.isGlass {
                    Capsule().stroke(p.line, lineWidth: 1)
                } else {
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(p.dash, style: StrokeStyle(lineWidth: 1, dash: [6, 4]))
                }
            }
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
    }
}

public struct QueueChip: View {
    @Environment(\.paper) private var p
    let waiting: Int
    let action: () -> Void

    public var body: some View {
        Button(action: action) {
            HStack(spacing: 6) {
                Text("Queue").font(p.appFont(size: 14, weight: .semibold))
                if waiting > 0 {
                    Text("\(waiting)")
                        .font(p.appFont(size: 12, weight: .bold))
                        .foregroundStyle(p.holo ? Color(hex: 0x101010) : .white)
                        .frame(minWidth: 20, minHeight: 20)
                        .padding(.horizontal, 5)
                        .background(p.holo ? p.glow : p.badge, in: p.holo ? AnyShape(RoundedRectangle(cornerRadius: 2)) : AnyShape(Capsule()))
                }
            }
            .foregroundStyle(p.holo ? p.onBar : p.softText)
            .padding(.horizontal, 14)
            .frame(height: 36)
            .background {
                if p.isGlass {
                    Color.clear
                } else {
                    (p.holo ? Color(hex: 0x3A3A3A) : p.soft)
                }
            }
            .clipShape(p.holo ? AnyShape(RoundedRectangle(cornerRadius: 2)) : AnyShape(Capsule()))
            .modifier(OptionalGlassCapsule(enabled: p.isGlass))
            .overlay {
                if p.holo { RoundedRectangle(cornerRadius: 2).stroke(Color(hex: 0x4A4A4A), lineWidth: 1) }
            }
        }
        .buttonStyle(.plain)
    }
}

private struct OptionalGlassCapsule: ViewModifier {
    let enabled: Bool
    func body(content: Content) -> some View {
        if enabled {
            content.animaGlass(Capsule(), interactive: true)
        } else {
            content
        }
    }
}

public struct PaperRow<Content: View>: View {
    @Environment(\.paper) private var p
    var divider: Bool = true
    let content: () -> Content

    public init(divider: Bool = true, @ViewBuilder content: @escaping () -> Content) {
        self.divider = divider
        self.content = content
    }

    public var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) { content() }
                .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
                .padding(.vertical, 4)
            if divider {
                Rectangle().fill(p.divider).frame(height: 0.7)
            }
        }
    }
}

/// Optional standalone header kept for non-NavigationStack contexts.
public struct TopBar<Actions: View>: View {
    @Environment(\.paper) private var p
    let title: String
    var subtitle: String = ""
    var showBack: Bool = false
    var onLeading: (() -> Void)? = nil
    var actions: () -> Actions

    public init(
        title: String, subtitle: String = "", showBack: Bool = false,
        onLeading: (() -> Void)? = nil,
        @ViewBuilder actions: @escaping () -> Actions = { EmptyView() }
    ) {
        self.title = title
        self.subtitle = subtitle
        self.showBack = showBack
        self.onLeading = onLeading
        self.actions = actions
    }

    public var body: some View {
        HStack(spacing: 6) {
            if let onLeading {
                Button(action: onLeading) {
                    Image(systemName: showBack ? "chevron.left" : "line.3.horizontal")
                        .font(.system(size: 18, weight: .semibold))
                        .foregroundStyle(p.holo ? p.onBar : p.text)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            } else {
                Spacer().frame(width: 12)
            }
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(p.appFont(size: p.holo ? 20 : 26, weight: p.holo ? .regular : .bold))
                    .foregroundStyle(p.holo ? p.onBar : p.text)
                    .lineLimit(1)
                if !subtitle.isEmpty {
                    Text(subtitle)
                        .font(p.appFont(size: 12))
                        .foregroundStyle(p.holo ? p.onBar.opacity(0.7) : p.muted)
                        .lineLimit(1)
                }
            }
            Spacer()
            actions()
        }
        .padding(.trailing, 12)
        .frame(height: p.holo ? 56 : 64)
        .background(p.holo ? p.bar : .clear)
        .overlay(alignment: .bottom) {
            if p.holo { Rectangle().fill(p.glow).frame(height: 2) }
        }
    }
}
