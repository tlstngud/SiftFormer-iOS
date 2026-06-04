# CameraDemo

A minimal SwiftUI iOS app showing SiftFormer end-to-end: live front camera →
collect 15 s → classify driver behavior → show the result.

<img width="280" alt="demo" src="https://via.placeholder.com/280x600?text=SiftFormer+CameraDemo" />

> These are **source files to drop into your own app target** (an iOS app needs
> an Xcode app project, which SPM can't provide). Setup takes ~2 minutes.

## Run it

1. **New project** → iOS → **App** (SwiftUI), e.g. name `CameraDemo`.
2. **Add the package**: File → *Add Package Dependencies…* →
   `https://github.com/tlstngud/SiftFormer-iOS.git` → Up to Next Major `1.5.0`.
3. **Camera permission**: in the target's **Info** tab add
   `Privacy - Camera Usage Description` (`NSCameraUsageDescription`), e.g.
   "운전자 행동 분석을 위해 카메라를 사용합니다."
4. **Replace / add files**: copy the three files from this folder into your app
   target, replacing the generated `App` and `ContentView`:
   - `CameraDemoApp.swift`
   - `ContentView.swift`
   - `CameraController.swift`
5. **Run on a device** (the camera needs real hardware; the simulator has no camera).

## What it does

```swift
let classifier = try SiftFormer()                 // once
let frames = await camera.collect(seconds: 15)     // [CVPixelBuffer], 32BGRA
let result = try classifier.predict(pixelBuffers: frames)
// result.labelKO → "졸음운전",  result.confidence → 0.98
```

SiftFormer samples the collected frames to 30, resizes to 224×224, and
ImageNet-normalizes internally — you just hand over what the camera gave you.

## No camera? Classify a video file instead

```swift
let result = try await classifier.predict(videoURL: localVideoURL)
```

Requires iOS 16+ and an Apple-silicon device.
