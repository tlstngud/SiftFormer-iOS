import SwiftUI
import AVFoundation
import SiftFormer

struct ContentView: View {
    @StateObject private var camera = CameraController()
    @State private var classifier: SiftFormer?
    @State private var prediction: SiftFormerPrediction?
    @State private var busy = false
    @State private var message: String?

    var body: some View {
        ZStack {
            CameraPreview(session: camera.session)
                .ignoresSafeArea()

            VStack(spacing: 12) {
                Text(camera.status)
                    .font(.caption)
                    .padding(.horizontal, 12).padding(.vertical, 6)
                    .background(.black.opacity(0.55))
                    .foregroundStyle(.white)
                    .clipShape(Capsule())

                Spacer()

                if let p = prediction { resultCard(p) }
                if let message { Text(message).foregroundStyle(.yellow).font(.footnote) }

                Button {
                    Task { await analyze() }
                } label: {
                    Label(busy ? "분석 중…" : "15초 분석 시작",
                          systemImage: busy ? "hourglass" : "play.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(busy || classifier == nil)
            }
            .padding()
        }
        .preferredColorScheme(.dark)
        .task {
            if classifier == nil {
                do { classifier = try SiftFormer() }
                catch { message = "모델 로드 실패: \(error)" }
            }
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            if granted { camera.start() } else { message = "카메라 권한이 필요합니다." }
        }
    }

    private func analyze() async {
        guard let classifier else { return }
        busy = true; message = nil
        let buffers = await camera.collect(seconds: 15)
        guard !buffers.isEmpty else { message = "프레임을 수집하지 못했습니다."; busy = false; return }
        do {
            // Inference is ~milliseconds; running it inline is fine for a demo.
            prediction = try classifier.predict(pixelBuffers: buffers)
            camera.setStatus("완료: \(prediction?.labelKO ?? "")")
        } catch {
            message = "추론 실패: \(error)"
        }
        busy = false
    }

    @ViewBuilder
    private func resultCard(_ p: SiftFormerPrediction) -> some View {
        VStack(spacing: 10) {
            Text(p.labelKO).font(.largeTitle.bold())
            Text(String(format: "확신도 %.1f%%", p.confidence * 100))
                .font(.subheadline).foregroundStyle(.secondary)
            ForEach(0..<4, id: \.self) { i in
                HStack(spacing: 8) {
                    Text(SiftFormer.DriverState(rawValue: i)!.labelKO)
                        .font(.caption).frame(width: 64, alignment: .leading)
                    ProgressView(value: Double(p.probabilities[i]))
                    Text(String(format: "%2.0f%%", p.probabilities[i] * 100))
                        .font(.caption.monospacedDigit()).frame(width: 38, alignment: .trailing)
                }
            }
        }
        .padding()
        .background(.ultraThinMaterial)
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }
}

/// Live camera preview.
struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspectFill
        return v
    }
    func updateUIView(_ uiView: PreviewView, context: Context) {}

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
}
