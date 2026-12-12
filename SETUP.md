# Blind Navigator — Version 1 Setup

This is a phone-only, browser-based visual assistance prototype with **manual scanning**. The user starts the camera and taps **Scan Scene** to request a single scene description. It does not use hand-gesture detection.

## Requirements

- Node.js 18 or newer
- A modern browser with camera access and Web Speech API support
- HTTPS or localhost for camera permission
- A compatible YOLOv8n COCO ONNX model file (not bundled in this ZIP)
- Internet access on initial launch for the runtime library loaded from CDN

## Install and run

```bash
npm install
npm run dev
```

Open the Vite local URL, select the ONNX model, press **Start camera**, grant permission, then press **Scan Scene**. Use **Stop** to close the camera stream.

## Model expectations

The current decoder is written for a YOLOv8-style COCO detection output with 80 classes and a 640 × 640 RGB float input. The expected output is commonly shaped 84 × 8400 or 8400 × 84, with box values followed by class scores. Different exports, model versions, preprocessing requirements, or output layouts may not work without adapting and validating the decoder. The model is selected by the user at runtime; model weights are not bundled.

## What happens during a scan

1. The app captures the current camera frame.
2. It resizes/pads the frame to 640 × 640 and prepares RGB float input.
3. The selected ONNX model runs in the browser through ONNX Runtime Web.
4. Detection boxes are decoded, filtered by confidence, and duplicate same-class boxes are suppressed with a simple IoU threshold.
5. Detected objects are grouped by image position into left, centre, and right zones.
6. A concise text summary is displayed and, when the speech cooldown permits, spoken through browser speech synthesis.

## Hosting

Build with `npm run build`. The generated `dist/` directory can be deployed as a static site to Netlify or another static hosting service. Use HTTPS so mobile browsers can grant camera access. Do not upload API keys or private credentials; this app currently does not require a backend API key.

## Known limitations

- Image-position zones are not physical directions in all camera orientations.
- No distance, depth, collision, stairs, drop-off, or safe-route estimation is implemented.
- Detection depends on model quality, lighting, camera view, and runtime/browser support.
- Browser speech availability and voice selection vary by device.
- The included unit tests do not validate camera behavior, model accuracy, or real-device accessibility.
- This is not a certified mobility aid and must not be relied on as the sole means of safe navigation.
