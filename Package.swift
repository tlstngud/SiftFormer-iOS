// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "SiftFormer",
    platforms: [
        .iOS(.v16),
        .macOS(.v13),
    ],
    products: [
        .library(name: "SiftFormer", targets: ["SiftFormer"]),
    ],
    targets: [
        .target(
            name: "SiftFormer",
            resources: [
                .copy("Resources/siftformer.bnw"),
                .copy("Resources/siftformer_kernels.txt"),
            ]
        ),
        .testTarget(
            name: "SiftFormerTests",
            dependencies: ["SiftFormer"]
        ),
    ]
)
