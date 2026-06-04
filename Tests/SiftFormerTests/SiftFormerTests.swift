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

    // NOTE: full inference is GPU-only and is verified on-device (iOS).
    // See README → "Verification". `swift test` on a macOS host intentionally
    // avoids running the Metal pipeline.
}
