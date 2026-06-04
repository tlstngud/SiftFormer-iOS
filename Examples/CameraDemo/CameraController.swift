// CameraController — collects ~15 s of front-camera frames (32BGRA) and returns
// them for SiftFormer. Frames are thinned to ~30 and deep-copied so the capture
// pool is never starved.
//
// Concurrency: `frames`/`collecting`/`frameIndex` are confined to `queue` (the
// only places that touch them are the delegate callback and the `queue.sync`
// blocks below). UI (`@Published`) is updated on the main actor.

import AVFoundation
import CoreVideo

final class CameraController: NSObject, ObservableObject {

    let session = AVCaptureSession()

    @Published private(set) var status = "준비됨"
    @Published private(set) var isCollecting = false

    private let output = AVCaptureVideoDataOutput()
    private let queue = DispatchQueue(label: "SiftFormerDemo.camera")

    // queue-confined state:
    private var frames: [CVPixelBuffer] = []
    private var collecting = false
    private var frameIndex = 0
    private let keepEvery = 15          // ~30 fps capture → keep ~2 fps
    private let maxFrames = 45          // SiftFormer samples 30 from whatever we pass
    private var configured = false

    func start() {
        queue.async { [self] in
            configureIfNeeded()
            if !session.isRunning { session.startRunning() }
        }
    }

    private func configureIfNeeded() {
        guard !configured else { return }
        configured = true
        session.beginConfiguration()
        session.sessionPreset = .vga640x480
        if let cam = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
           let input = try? AVCaptureDeviceInput(device: cam), session.canAddInput(input) {
            session.addInput(input)
        }
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        if session.canAddOutput(output) { session.addOutput(output) }
        session.commitConfiguration()
    }

    /// Collect frames for `seconds`, then return the deep-copied buffers.
    func collect(seconds: Double = 15) async -> [CVPixelBuffer] {
        await setUI(collecting: true, status: "수집 중… \(Int(seconds))초간 카메라를 보세요")
        queue.sync { frames = []; frameIndex = 0; collecting = true }
        try? await Task.sleep(nanoseconds: UInt64(seconds * 1_000_000_000))
        let captured: [CVPixelBuffer] = queue.sync {
            collecting = false
            defer { frames = [] }
            return frames
        }
        await setUI(collecting: false, status: "\(captured.count) 프레임 수집됨 → 분석 중…")
        return captured
    }

    @MainActor private func setUI(collecting: Bool, status: String) {
        self.isCollecting = collecting
        self.status = status
    }

    func setStatus(_ s: String) { Task { @MainActor in self.status = s } }

    private static func deepCopy(_ src: CVPixelBuffer) -> CVPixelBuffer? {
        CVPixelBufferLockBaseAddress(src, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
        let w = CVPixelBufferGetWidth(src), h = CVPixelBufferGetHeight(src)
        let fmt = CVPixelBufferGetPixelFormatType(src)
        var dst: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary
        guard CVPixelBufferCreate(nil, w, h, fmt, attrs, &dst) == kCVReturnSuccess,
              let d = dst else { return nil }
        CVPixelBufferLockBaseAddress(d, [])
        defer { CVPixelBufferUnlockBaseAddress(d, []) }
        if let s = CVPixelBufferGetBaseAddress(src), let dd = CVPixelBufferGetBaseAddress(d) {
            memcpy(dd, s, CVPixelBufferGetDataSize(src))
        }
        return d
    }
}

extension CameraController: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        // Runs on `queue`; touch queue-confined state directly.
        guard collecting, frames.count < maxFrames,
              let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        defer { frameIndex += 1 }
        guard frameIndex % keepEvery == 0 else { return }
        if let copy = Self.deepCopy(pb) { frames.append(copy) }
    }
}
