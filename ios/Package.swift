// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AnimaMetal",
    platforms: [
        .iOS(.v18),
        .macOS(.v14),
    ],
    products: [
        .library(name: "AnimaMetal", targets: ["AnimaMetal"]),
    ],
    targets: [
        .binaryTarget(
            name: "AnimaMetalC",
            path: "Frameworks/AnimaMetal.xcframework"
        ),
        .binaryTarget(
            name: "AnimaReadersC",
            path: "Frameworks/AnimaReaders.xcframework"
        ),
        .target(
            name: "AnimaMetal",
            dependencies: ["AnimaMetalC", "AnimaReadersC"],
            path: "Packages/AnimaMetal/Sources/AnimaMetal",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("MetalKit"),
                .linkedFramework("Foundation"),
                .linkedFramework("Accelerate"),
                .linkedLibrary("c++"),
            ]
        ),
    ]
)
