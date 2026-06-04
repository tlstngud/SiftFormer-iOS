import XCTest
@testable import SiftFormer

final class SiftFormerTests: XCTestCase {

    // Metadata tests are pure-Swift and run anywhere (no GPU needed).
    func testMetadata() {
        XCTAssertEqual(SiftFormer.frameCount, 30)
        XCTAssertEqual(SiftFormer.inputSize, 224)
        XCTAssertEqual(SiftFormer.DriverState.allCases.count, 4)
        XCTAssertEqual(SiftFormer.DriverState.normal.labelKO, "정상")
        XCTAssertEqual(SiftFormer.DriverState.drowsy.labelKO, "졸음운전")
        XCTAssertEqual(SiftFormer.DriverState.distracted.labelKO, "주의분산")
        XCTAssertEqual(SiftFormer.DriverState.violence.labelKO, "폭행")
        XCTAssertEqual(SiftFormer.DriverState(rawValue: 2), .distracted)
    }

    func testUniformSampleExact() {
        XCTAssertEqual(SiftFormer.uniformSample(Array(0..<30), count: 30).count, 30)
    }

    func testUniformSampleDownsample() {
        let s = SiftFormer.uniformSample(Array(0..<450), count: 30)
        XCTAssertEqual(s.count, 30)
        XCTAssertEqual(s.first, 0)
        XCTAssertEqual(s.last, 449)
    }

    func testUniformSamplePadsWhenShort() {
        let s = SiftFormer.uniformSample([10, 20], count: 30)
        XCTAssertEqual(s.count, 30)
        XCTAssertEqual(s.last, 20)
    }

    func testDriverStateFromLabel() {
        XCTAssertEqual(SiftFormer.DriverState(label: "주의분산"), .distracted)
        XCTAssertEqual(SiftFormer.DriverState(label: "Drowsy"), .drowsy)
        XCTAssertEqual(SiftFormer.DriverState(label: "정상"), .normal)
        XCTAssertNil(SiftFormer.DriverState(label: "xyz"))
    }

    func testBenchmarkResultReport() {
        let r = SiftFormer.BenchmarkResult(
            total: 4, correct: 3,
            perClassCorrect: [1, 1, 1, 0], perClassTotal: [1, 1, 1, 1],
            confusion: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]],
            elapsed: 2.0)
        XCTAssertEqual(r.total, 4)
        XCTAssertEqual(r.accuracy, 0.75, accuracy: 0.001)
        XCTAssertEqual(r.accuracy(for: .violence), 0.0, accuracy: 0.001)
        XCTAssertEqual(r.accuracy(for: .normal), 1.0, accuracy: 0.001)
        let report = r.report
        XCTAssertFalse(report.isEmpty)
        XCTAssertTrue(report.contains("75.00%"))
        XCTAssertTrue(report.contains("Distracted"))
    }

    // NOTE: full inference is GPU-only and is verified on-device (iOS).
    // See README → "Verification". `swift test` on a macOS host intentionally
    // avoids running the Metal pipeline.
}
