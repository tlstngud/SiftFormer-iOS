# SiftFormer

On-device **driver-behavior classification** for iOS & macOS, in one line of code.

Feed it camera frames (or a video file) and it tells you whether the driver is
**Normal / Drowsy / Distracted / Violent** — running entirely on the Apple GPU,
no network, no server, no setup.

- 🧠 4.9M-param **Mamba2 + Transformer** hybrid, ~**99.35%** validation accuracy
- ⚡ Runs on the Apple GPU via **Metal** (≈7 ms/inference on A18 Pro)
- 📦 Model weights + Metal kernels are **bundled** — add the package and go
- 🔒 100% **on-device**, offline, private

---

## Install

Swift Package Manager. In Xcode: **File → Add Package Dependencies…** and paste
the repo URL, or add to `Package.swift`:

```swift
.package(url: "https://github.com/tlstngud/SiftFormer-iOS.git", from: "1.5.0")
```

then add `"SiftFormer"` to your target's dependencies.

> **Requirements:** iOS 16+ / macOS 13+, an Apple-silicon GPU.
> Building with Xcode 26+ requires the Metal toolchain component once:
> `xcodebuild -downloadComponent MetalToolchain`.

### Usage notes

- **Create once, reuse.** `init()` loads the model and compiles kernels — keep a
  single instance alive.
- **Not thread-safe.** Run `predict(...)` calls serially (e.g. on one queue).
- **Pixel format:** `predict(pixelBuffers:)` accepts any standard camera buffer
  (BGRA or YUV) — it resizes with CoreImage/CoreGraphics (bilinear), matching the
  training-time preprocessing.
- `init()` throws `SiftFormerError.metalUnavailable` where there is no GPU.

---

## Quick start

The model wants **30 frames sampled over ~15 seconds** at 224×224. You don't
have to do any of that — just hand over whatever you captured and SiftFormer
samples, resizes, and normalizes for you.

### 1. From camera / collected frames

```swift
import SiftFormer

let classifier = try SiftFormer()          // create once, reuse

// `frames` = the CVPixelBuffers you collected (e.g. ~15 s at 30 fps).
// Any count, any size — they're uniformly sampled to 30 and resized to 224².
let result = try classifier.predict(pixelBuffers: frames)

print(result.labelKO, result.confidence)   // e.g. "졸음운전" 0.98
print(result.probabilities)                 // [normal, drowsy, distracted, violence]
```

### 2. From a video file

```swift
let result = try await classifier.predict(videoURL: url)   // extracts 30 frames
print(result.state)                                        // .drowsy
```

### 3. From raw, already-normalized frames

```swift
// 30 frames, each a flat [3*224*224] Float in CHW order, ImageNet-normalized.
let result = try classifier.predict(normalizedFrames: frames)
```

---

## Example app

A runnable SwiftUI camera demo (live camera → 15 s → classify) is in
[`Examples/CameraDemo`](Examples/CameraDemo) — copy three files into a new iOS
app target and run.

## Result

```swift
public struct SiftFormerPrediction {
    let state: SiftFormer.DriverState     // .normal / .drowsy / .distracted / .violence
    let confidence: Float                 // 0...1
    let probabilities: [Float]            // [normal, drowsy, distracted, violence], sums to 1
    var label: String                     // "Drowsy"
    var labelKO: String                   // "졸음운전"
}
```

| index | `DriverState` | English | 한국어 |
|------:|---------------|---------|--------|
| 0 | `.normal`     | Normal      | 정상 |
| 1 | `.drowsy`     | Drowsy      | 졸음운전 |
| 2 | `.distracted` | Distracted  | 주의분산 |
| 3 | `.violence`   | Violence    | 폭행 |

---

## How it works

| Stage | What | Where |
|------|------|-------|
| 0 | PatchEmbed (im2col + linear) | GPU (Metal) |
| 1 | Spatial Mamba filter | GPU (Metal) |
| 2 | Transformer | GPU (Metal) |
| 3a/3b | Temporal + spatial Mamba | GPU (Metal) |
| 4 | Transformer + classifier | GPU (Metal) |

Input contract (handled for you): `[1, 30, 3, 224, 224]`, RGB, ImageNet
normalized (mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`).

`SiftFormer.frameCount` = 30, `SiftFormer.inputSize` = 224.

---

## Verification

The bundled model is **SiftFormer 1.5** (a retraining of BaramNuri V2, same
architecture). On-device output is bit-for-bit consistent with the PyTorch
reference — verified on iPhone 16 Pro Max:

```
input A → 주의분산   device [0.00, 0.00, 1.00, 0.00] == PyTorch [0.00, 0.00, 1.00, 0.00] ✅
input B → 졸음운전   device [0.00, 1.00, 0.00, 0.00] == PyTorch [0.00, 1.00, 0.00, 0.00] ✅
```

Full validation set (2000 videos): **99.35%** (정상 99.2 / 졸음 99.0 / 주의분산 99.2 / 폭행 100.0).

> Note: `swift test` on a macOS host runs only metadata tests — full inference is
> GPU/Metal and is validated on iOS devices. (A macOS *host* `swift build`'s
> runtime Metal compiler can produce wrong numerics; build for an iOS target.)

---

## Benchmarking

Measure on-device accuracy on **your own labeled videos** — the same pipeline the
model was validated with (decode → preprocess → classify, all on the GPU).

Lay out a folder with one subfolder per class (English **or** Korean names):

```
testset/
  normal/      *.mp4
  drowsy/      *.mp4
  distracted/  *.mp4
  violence/    *.mp4
```

```swift
let classifier = try SiftFormer()
let items = SiftFormer.labeledVideos(inDirectory: testSetURL)

let result = await classifier.benchmark(videos: items) { done, total in
    print("\(done)/\(total)")
}

print(result.report)
// SiftFormer benchmark — 400 videos · 98.75% (395/400) · 286s
//   Normal       97.0% (97/100)
//   Drowsy       99.0% (99/100)
//   Distracted   99.0% (99/100)
//   Violence    100.0% (100/100)
//   confusion (row = truth → N/Dr/Di/V): ...

result.accuracy                  // 0.9875
result.accuracy(for: .drowsy)    // 0.99
result.confusion                 // [[97,1,2,0], [0,99,1,0], ...]
```

Or pass `(url, label)` pairs directly:

```swift
let items: [(url: URL, label: SiftFormer.DriverState)] = [(clipA, .normal), (clipB, .drowsy)]
let result = await classifier.benchmark(videos: items)
```

Inference latency:

```swift
let (avgMs, p50Ms, fps) = classifier.measureLatency()   // run on a real device
```

### Included sample test set

This repo ships a **1,000-clip sample test set** in [`BenchmarkData/`](BenchmarkData)
(250 per class, driver-facing in-vehicle footage) so you can run the benchmark
out of the box:

```swift
let items = SiftFormer.labeledVideos(inDirectory: URL(fileURLWithPath: "BenchmarkData"))
let result = await (try SiftFormer()).benchmark(videos: items)
print(result.report)
```

### Reference accuracy

Held-out test set of driver-facing in-vehicle footage:

| Where | Set | Accuracy |
|---|---|---|
| **iPhone 16 Pro Max** — on-device (this SDK) | 1000 videos | **99.10%** |
| PyTorch reference | 2000 videos | 99.35% |

Per class (on-device): Normal 98.4% · Drowsy 99.2% · Distracted 99.2% · Violence 99.6%.

The on-device resize reproduces OpenCV `cv2.resize(INTER_LINEAR)` **exactly** (the
training-time resize) — so the on-device pipeline matches PyTorch to within FP16
precision (~0.25%).

> ⚠️ The model is trained on **driver-facing, in-vehicle** footage. A desk/selfie
> front-camera view is out-of-distribution and won't give meaningful predictions —
> point the camera at a driver (or benchmark real clips).

## Model card

- **Weights:** [koreashin/siftformer-1.5](https://huggingface.co/koreashin/siftformer-1.5) (Apache-2.0)
- **Params:** 4.9M · **Classes:** 4 · **Input:** 30×224×224 RGB
- **Architecture:** Mamba2 SSD + Transformer hybrid (custom Metal kernels)

## License

Apache 2.0 — see [LICENSE](LICENSE).
