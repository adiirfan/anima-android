import Observation
import SwiftUI
import UIKit

public enum ThemeMode: String, CaseIterable, Sendable {
    case phone, light, black
}

public enum AppStyle: String, CaseIterable, Sendable {
    case glass, paper, holo

    public var label: String {
        switch self {
        case .glass: return "Glass"
        case .paper: return "Paper"
        case .holo: return "Holo"
        }
    }
}

public enum AppIconOption: String, CaseIterable, Identifiable, Sendable {
    case silver = "IconSilver"
    case pink = "IconPink"
    case black = "IconBlack"
    case blonde = "IconBlonde"

    public var id: String { rawValue }
    public var label: String {
        switch self {
        case .silver: return "Silver"
        case .pink: return "Pink"
        case .black: return "Black"
        case .blonde: return "Blonde"
        }
    }
    public var alternateName: String? {
        self == .silver ? nil : rawValue
    }
}

public struct PaperColors: Sendable {
    public let background: Color
    public let card: Color
    public let cardLine: Color
    public let cardShadow: Bool
    public let text: Color
    public let muted: Color
    public let line: Color
    public let divider: Color
    public let accent: Color
    public let onAccent: Color
    public let link: Color
    public let soft: Color
    public let softText: Color
    public let badge: Color
    public let selected: Color
    public let onSelected: Color
    public let well: Color
    public let segmentOn: Color
    public let switchOff: Color
    public let knobOff: Color
    public let bad: Color
    public let badSoft: Color
    public let dash: Color
    public let holo: Bool
    public let isGlass: Bool
    public let bar: Color
    public let onBar: Color
    public let button: Color
    public let buttonEdge: Color
    public let glow: Color
    public let buttonText: Color

    public static let glassLight = PaperColors(
        background: Color(hex: 0xF2F4F8),
        card: Color.white.opacity(0.76),
        cardLine: Color.white.opacity(0.85),
        cardShadow: false,
        text: Color(hex: 0x111318),
        muted: Color(hex: 0x5A6170),
        line: Color.black.opacity(0.10),
        divider: Color.black.opacity(0.07),
        accent: Color(hex: 0x3B5BDB),
        onAccent: .white,
        link: Color(hex: 0x3151D3),
        soft: Color(hex: 0x3B5BDB, alpha: 0.12),
        softText: Color(hex: 0x2B46B8),
        badge: Color(hex: 0x3B5BDB),
        selected: Color(hex: 0x3B5BDB),
        onSelected: .white,
        well: Color.black.opacity(0.045),
        segmentOn: Color.white,
        switchOff: Color.black.opacity(0.16),
        knobOff: .white,
        bad: Color(hex: 0xC92A2A),
        badSoft: Color(hex: 0xC92A2A, alpha: 0.12),
        dash: Color.black.opacity(0.18),
        holo: false,
        isGlass: true,
        bar: .clear, onBar: .clear, button: .clear, buttonEdge: .clear, glow: .clear, buttonText: .clear
    )

    public static let glassDark = PaperColors(
        background: Color(hex: 0x07090F),
        card: Color(hex: 0x181B24, alpha: 0.68),
        cardLine: Color.white.opacity(0.11),
        cardShadow: false,
        text: Color(hex: 0xF4F6FB),
        muted: Color(hex: 0x9BA3B4),
        line: Color.white.opacity(0.12),
        divider: Color.white.opacity(0.08),
        accent: Color(hex: 0x6C8CFF),
        onAccent: .white,
        link: Color(hex: 0x96AEFF),
        soft: Color(hex: 0x6C8CFF, alpha: 0.18),
        softText: Color(hex: 0xBDCBFF),
        badge: Color(hex: 0x6C8CFF),
        selected: Color(hex: 0x6C8CFF),
        onSelected: .white,
        well: Color.white.opacity(0.06),
        segmentOn: Color.white.opacity(0.14),
        switchOff: Color.white.opacity(0.22),
        knobOff: Color(hex: 0xD0D5E0),
        bad: Color(hex: 0xFF7B7B),
        badSoft: Color(hex: 0xFF7B7B, alpha: 0.15),
        dash: Color.white.opacity(0.22),
        holo: false,
        isGlass: true,
        bar: .clear, onBar: .clear, button: .clear, buttonEdge: .clear, glow: .clear, buttonText: .clear
    )

    public static let lightPaper = PaperColors(
        background: Color(hex: 0xF4F5F7), card: Color(hex: 0xFFFFFF), cardLine: .clear, cardShadow: true,
        text: Color(hex: 0x15171C), muted: Color(hex: 0x5B616E), line: Color(hex: 0xDDE1E8), divider: Color(hex: 0xEEF0F3),
        accent: Color(hex: 0x3B5BDB), onAccent: .white, link: Color(hex: 0x3B5BDB), soft: Color(hex: 0xE4E8F6),
        softText: Color(hex: 0x2F4AB8), badge: Color(hex: 0x3B5BDB), selected: Color(hex: 0x15171C), onSelected: .white,
        well: Color(hex: 0xF4F5F7), segmentOn: Color(hex: 0xFFFFFF), switchOff: Color(hex: 0xC5CAD4), knobOff: .white,
        bad: Color(hex: 0xB42318), badSoft: Color(hex: 0xFBEAEA), dash: Color(hex: 0xC5CAD4),
        holo: false, isGlass: false, bar: .clear, onBar: .clear, button: .clear, buttonEdge: .clear, glow: .clear, buttonText: .clear
    )

    public static let blackPaper = PaperColors(
        background: Color(hex: 0x000000), card: Color(hex: 0x111214), cardLine: Color(hex: 0x1F2125), cardShadow: false,
        text: Color(hex: 0xF2F3F5), muted: Color(hex: 0x9BA1AD), line: Color(hex: 0x2C2F35), divider: Color(hex: 0x1F2125),
        accent: Color(hex: 0x3B5BDB), onAccent: .white, link: Color(hex: 0x9DB0FF), soft: Color(hex: 0x161B33),
        softText: Color(hex: 0xB7C4FF), badge: Color(hex: 0x5B78F0), selected: Color(hex: 0xF2F3F5), onSelected: .black,
        well: Color(hex: 0x0A0A0B), segmentOn: Color(hex: 0x1F2125), switchOff: Color(hex: 0x3A3E46), knobOff: Color(hex: 0xC5CAD4),
        bad: Color(hex: 0xFF8A80), badSoft: Color(hex: 0x2A1212), dash: Color(hex: 0x3A3E46),
        holo: false, isGlass: false, bar: .clear, onBar: .clear, button: .clear, buttonEdge: .clear, glow: .clear, buttonText: .clear
    )

    public static let holoDark = PaperColors(
        background: Color(hex: 0x101010), card: Color(hex: 0x1A1A1A), cardLine: Color(hex: 0x2E2E2E), cardShadow: false,
        text: Color(hex: 0xF3F3F3), muted: Color(hex: 0x9E9E9E), line: Color(hex: 0x4A4A4A), divider: Color(hex: 0x2E2E2E),
        accent: Color(hex: 0x33B5E5), onAccent: Color(hex: 0x101010), link: Color(hex: 0x33B5E5), soft: Color(hex: 0x3A3A3A),
        softText: Color(hex: 0x33B5E5), badge: Color(hex: 0x33B5E5), selected: Color(hex: 0x3A3A3A), onSelected: Color(hex: 0xF3F3F3),
        well: Color(hex: 0x101010), segmentOn: Color(hex: 0x3A3A3A), switchOff: Color(hex: 0x5A5A5A), knobOff: Color(hex: 0xBEBEBE),
        bad: Color(hex: 0xFF6B6B), badSoft: Color(hex: 0x2A1212), dash: Color(hex: 0x4A4A4A),
        holo: true, isGlass: false, bar: Color(hex: 0x222222), onBar: Color(hex: 0xF3F3F3), button: Color(hex: 0x3A3A3A),
        buttonEdge: Color(hex: 0x4A4A4A), glow: Color(hex: 0x33B5E5), buttonText: Color(hex: 0x33B5E5)
    )

    public static let holoLight = PaperColors(
        background: Color(hex: 0xF3F3F3), card: Color(hex: 0xFFFFFF), cardLine: Color(hex: 0xD6D6D6), cardShadow: false,
        text: Color(hex: 0x222222), muted: Color(hex: 0x6B6B6B), line: Color(hex: 0xC6C6C6), divider: Color(hex: 0xE2E2E2),
        accent: Color(hex: 0x0079A8), onAccent: .white, link: Color(hex: 0x00658C), soft: Color(hex: 0xE2E2E2),
        softText: Color(hex: 0x00658C), badge: Color(hex: 0x33B5E5), selected: Color(hex: 0xE2E2E2), onSelected: Color(hex: 0x222222),
        well: Color(hex: 0xF3F3F3), segmentOn: Color(hex: 0xE2E2E2), switchOff: Color(hex: 0xBDBDBD), knobOff: Color(hex: 0xF3F3F3),
        bad: Color(hex: 0xCC0000), badSoft: Color(hex: 0xFBEAEA), dash: Color(hex: 0xC6C6C6),
        holo: true, isGlass: false, bar: Color(hex: 0x222222), onBar: Color(hex: 0xF3F3F3), button: Color(hex: 0xE2E2E2),
        buttonEdge: Color(hex: 0xC6C6C6), glow: Color(hex: 0x33B5E5), buttonText: Color(hex: 0x00658C)
    )

    public static func palette(style: AppStyle, dark: Bool) -> PaperColors {
        switch style {
        case .glass: return dark ? .glassDark : .glassLight
        case .holo: return dark ? .holoDark : .holoLight
        case .paper: return dark ? .blackPaper : .lightPaper
        }
    }

    public func appFont(size: CGFloat, weight: Font.Weight = .regular) -> Font {
        if isGlass {
            return .system(size: size, weight: weight, design: size >= 20 ? .rounded : .default)
        }
        if holo { return .system(size: size, weight: weight) }
        return .custom("PlusJakartaSans-Regular", size: size).weight(weight)
    }

    public func corner(_ radius: CGFloat) -> CGFloat {
        if holo { return min(radius, 2) }
        return isGlass ? max(radius, radius + 2) : radius
    }
}

public extension Color {
    init(hex: UInt32, alpha: Double = 1.0) {
        self.init(
            red: Double((hex >> 16) & 0xFF) / 255.0,
            green: Double((hex >> 8) & 0xFF) / 255.0,
            blue: Double(hex & 0xFF) / 255.0,
            opacity: alpha
        )
    }
}

private struct PaperColorsKey: EnvironmentKey {
    static let defaultValue = PaperColors.glassLight
}

public extension EnvironmentValues {
    var paper: PaperColors {
        get { self[PaperColorsKey.self] }
        set { self[PaperColorsKey.self] = newValue }
    }
}

@MainActor
@Observable
public final class LookStore {
    public static let shared = LookStore()

    public var mode: ThemeMode {
        didSet { UserDefaults.standard.set(mode.rawValue, forKey: "themeMode") }
    }
    public var style: AppStyle {
        didSet { UserDefaults.standard.set(style.rawValue, forKey: "appStyleV2") }
    }
    public var icon: AppIconOption {
        didSet { UserDefaults.standard.set(icon.rawValue, forKey: "appIcon") }
    }
    public var statsShown: Bool {
        didSet { UserDefaults.standard.set(statsShown, forKey: "statsShown") }
    }
    public var autoSavePhotos: Bool {
        didSet { UserDefaults.standard.set(autoSavePhotos, forKey: "autoSavePhotos") }
    }

    private init() {
        self.mode = ThemeMode(rawValue: UserDefaults.standard.string(forKey: "themeMode") ?? "") ?? .phone
        self.style = AppStyle(rawValue: UserDefaults.standard.string(forKey: "appStyleV2") ?? "") ?? .glass
        self.icon = AppIconOption(rawValue: UserDefaults.standard.string(forKey: "appIcon") ?? "") ?? .silver
        self.statsShown = UserDefaults.standard.object(forKey: "statsShown") == nil ? false : UserDefaults.standard.bool(forKey: "statsShown")
        self.autoSavePhotos = UserDefaults.standard.bool(forKey: "autoSavePhotos")
    }

    public func isDark(systemScheme: ColorScheme) -> Bool {
        switch mode {
        case .phone: return systemScheme == .dark
        case .light: return false
        case .black: return true
        }
    }

    public var preferredColorScheme: ColorScheme? {
        switch mode {
        case .phone: return nil
        case .light: return .light
        case .black: return .dark
        }
    }

    public func applyIcon(_ opt: AppIconOption) {
        icon = opt
        if UIApplication.shared.supportsAlternateIcons {
            UIApplication.shared.setAlternateIconName(opt.alternateName) { _ in }
        }
    }
}
