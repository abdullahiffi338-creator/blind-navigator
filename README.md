# Blind Navigator — Version 1.1 (Gesture Scan)

Phone-only browser prototype for on-demand visual scene description. Version 1.1 adds a deliberate two-open-palm gesture as a scan trigger, while preserving the manual Scan Scene button as a fallback.

## Features
- Phone camera access through browser `getUserMedia`; no external sensors or hardware.
- MediaPipe Hand Landmarker detects up to two hands in the browser.
- Gesture heuristic: both hands detected and each appears open; held for 900 ms before one scan is requested.
- 4-second trigger cooldown to reduce repeat scans.
- Manual Scan Scene button remains available.
- YOLO-style ONNX object detection, confidence filtering and basic same-class NMS.
- Left/centre/right image-zone summary and browser speech synthesis.
- Static Vite app suitable for Netlify deployment.

## Important caveat
The hand-open test is a simple landmark heuristic, not a trained gesture classifier. It can false-trigger or miss gestures under varied hand poses, lighting, occlusion and camera framing. This is a scan-control gesture only, not a navigation or obstacle-avoidance signal.

## Setup
See `SETUP.md`. Model weights are not bundled; user selects a compatible ONNX file at runtime. Camera requires HTTPS or localhost. The app loads MediaPipe assets and ONNX Runtime from CDNs on first use.

## Commands
```bash
npm install
npm test
npm run build
npm run dev
npm run preview
```

Deploy the generated `dist/` folder to Netlify or any static host with HTTPS.

## Safety / limitations
This is an experimental scene-description prototype, not a certified mobility aid. It does not estimate real-world distance, detect all hazards, measure depth, identify stairs/drop-offs, predict collisions, or determine a safe path. Object detection can miss or mislabel things. Do not rely on it as the sole means of mobility; use established mobility tools and safety practices. The tests are unit tests and do not replace real-device testing, model compatibility checks, accessibility review, or user testing.
