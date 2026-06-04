// ============================================================================
// Benchmark — measure on-device accuracy & latency over your own labeled videos.
//
//   let items = SiftFormer.labeledVideos(inDirectory: testSetURL)
//   let result = await classifier.benchmark(videos: items) { done, total in
//       print("\(done)/\(total)")
//   }
//   print(result.report)        // per-class + overall accuracy + confusion matrix
// ============================================================================

import Foundation

extension SiftFormer {

    /// Result of a labeled-video accuracy benchmark.
    public struct BenchmarkResult: Sendable {
        /// Total videos evaluated (decoded successfully).
        public let total: Int
        /// Number predicted correctly.
        public let correct: Int
        /// Correct count per class (index = ``SiftFormer/DriverState/rawValue``).
        public let perClassCorrect: [Int]
        /// Total count per class.
        public let perClassTotal: [Int]
        /// Confusion matrix: `confusion[trueClass][predictedClass]`.
        public let confusion: [[Int]]
        /// Wall-clock time for the whole run.
        public let elapsed: TimeInterval

        /// Overall accuracy in `0...1`.
        public var accuracy: Double { total > 0 ? Double(correct) / Double(total) : 0 }

        /// Accuracy for a single class in `0...1`.
        public func accuracy(for state: DriverState) -> Double {
            let t = perClassTotal[state.rawValue]
            return t > 0 ? Double(perClassCorrect[state.rawValue]) / Double(t) : 0
        }

        /// A formatted multi-line summary.
        public var report: String {
            var lines = [String(format: "SiftFormer benchmark — %d videos · %.2f%% (%d/%d) · %.0fs",
                                total, accuracy * 100, correct, total, elapsed)]
            for s in DriverState.allCases {
                lines.append(String(format: "  %-11@ %5.1f%% (%d/%d)",
                                    s.label as NSString, accuracy(for: s) * 100,
                                    perClassCorrect[s.rawValue], perClassTotal[s.rawValue]))
            }
            lines.append("  confusion (row = truth → N/Dr/Di/V):")
            for s in DriverState.allCases {
                let row = confusion[s.rawValue].map { String(format: "%4d", $0) }.joined()
                lines.append("    \(s.label.padding(toLength: 11, withPad: " ", startingAt: 0))\(row)")
            }
            return lines.joined(separator: "\n")
        }
    }

    /// Run an accuracy benchmark over labeled videos (each decoded + classified on-device).
    ///
    /// - Parameters:
    ///   - videos: `(url, label)` pairs — local video files and their ground-truth state.
    ///   - progress: optional `(completed, total)` callback, invoked on the calling task.
    /// - Returns: per-class / overall accuracy, a confusion matrix, and elapsed time.
    ///
    /// Videos that fail to decode are skipped (excluded from `total`).
    public func benchmark(videos: [(url: URL, label: DriverState)],
                          progress: ((Int, Int) -> Void)? = nil) async -> BenchmarkResult {
        var correct = 0
        var pcCorrect = [0, 0, 0, 0]
        var pcTotal = [0, 0, 0, 0]
        var confusion = [[Int]](repeating: [0, 0, 0, 0], count: 4)
        let start = Date()

        for (i, item) in videos.enumerated() {
            defer { progress?(i + 1, videos.count) }
            guard let pred = try? await predict(videoURL: item.url) else { continue }
            let t = item.label.rawValue, p = pred.state.rawValue
            pcTotal[t] += 1
            confusion[t][p] += 1
            if t == p { correct += 1; pcCorrect[t] += 1 }
        }

        return BenchmarkResult(
            total: pcTotal.reduce(0, +), correct: correct,
            perClassCorrect: pcCorrect, perClassTotal: pcTotal,
            confusion: confusion, elapsed: Date().timeIntervalSince(start))
    }

    /// Build labeled `(url, label)` pairs from a directory laid out as one
    /// subfolder per class. Subfolder names are matched (case-insensitively) to
    /// either the English (`normal`, `drowsy`, `distracted`, `violence`) or Korean
    /// (`정상`, `졸음운전`, `주의분산`, `폭행`) class label.
    ///
    /// ```
    /// testSet/
    ///   normal/   *.mp4
    ///   drowsy/   *.mp4
    ///   ...
    /// ```
    public static func labeledVideos(
        inDirectory dir: URL,
        extensions: Set<String> = ["mp4", "mov", "m4v"]
    ) -> [(url: URL, label: DriverState)] {
        let fm = FileManager.default
        var out: [(url: URL, label: DriverState)] = []
        guard let subdirs = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey]) else {
            return out
        }
        for sub in subdirs {
            guard (try? sub.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true,
                  let state = DriverState(label: sub.lastPathComponent) else { continue }
            let files = (try? fm.contentsOfDirectory(at: sub, includingPropertiesForKeys: nil)) ?? []
            for f in files where extensions.contains(f.pathExtension.lowercased()) {
                out.append((f, state))
            }
        }
        return out
    }

    /// Measure inference latency on a synthetic input (no video decode).
    /// Run on a real device for representative numbers.
    /// - Returns: average / median ms per inference and the implied FPS.
    public func measureLatency(iterations: Int = 30, warmup: Int = 5) -> (avgMs: Double, p50Ms: Double, fps: Double) {
        let n = SiftFormer.frameCount, size = SiftFormer.inputSize
        let frame = [Float](repeating: 0, count: 3 * size * size)
        let frames = [[Float]](repeating: frame, count: n)
        for _ in 0..<max(0, warmup) { _ = try? predict(normalizedFrames: frames) }
        var times: [Double] = []
        for _ in 0..<max(1, iterations) {
            let t0 = Date()
            _ = try? predict(normalizedFrames: frames)
            times.append(Date().timeIntervalSince(t0) * 1000)
        }
        let avg = times.reduce(0, +) / Double(times.count)
        let p50 = times.sorted()[times.count / 2]
        return (avg, p50, avg > 0 ? 1000 / avg : 0)
    }
}

extension SiftFormer.DriverState {
    /// Map an English or Korean class label (case-insensitive) to a state.
    public init?(label: String) {
        switch label.lowercased() {
        case "normal", "정상": self = .normal
        case "drowsy", "졸음운전", "졸음": self = .drowsy
        case "distracted", "주의분산": self = .distracted
        case "violence", "폭행": self = .violence
        default: return nil
        }
    }
}
