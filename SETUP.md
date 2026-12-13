# Blind Navigator v1.1 — Build, run and deploy

## Requirements
- Node.js 18+ (20 LTS recommended)
- npm
- Modern mobile browser with camera access, WebGL/WASM and speech synthesis
- HTTPS for hosted camera access; localhost is allowed for local development
- Compatible YOLO ONNX model selected at runtime (not included)

## Local run (Windows CMD)
1. Extract the ZIP.
2. Open CMD in the extracted `blind-navigator-v1.1-hand-gesture` folder.
3. Run:
   ```cmd
   npm install
   npm test
   npm run dev
   ```
4. Open the Vite URL shown in the terminal.
5. Select a compatible YOLO ONNX model, then press Start camera and grant permission.
6. Hold two open palms in view for about 0.9 seconds to trigger a scan. Use Scan Scene button as fallback.
7. Press Stop to release the camera and hand detector.

## Model compatibility
The preprocessing currently expects a 640×640 RGB float input, normalized 0–1, letterboxed with grey fill. Decoder expects 80 COCO class scores and output shapes such as `[1,84,8400]` or `[1,8400,84]`, with `cx,cy,w,h` followed by class scores. It does not support every YOLO export. If model output has objectness, different dimensions, dynamic input, or different preprocessing, decoder adaptation and validation are needed.

## Gesture implementation
MediaPipe Hand Landmarker runs in VIDEO mode and detects up to two hands. An open palm is estimated from fingertip-to-wrist distances versus PIP-to-wrist distances plus a thumb extension check. Two estimated open palms must remain detected for 900 ms. A 4-second cooldown follows a trigger. This is a pragmatic prototype heuristic, not robustly validated production gesture recognition.

## Build / deploy
```cmd
npm run build
npm run preview
```
Upload the contents of `dist/` to Netlify (or configure Netlify to build the repo with `npm run build` and publish `dist`). The deployed page must use HTTPS to access the camera.

## QA checklist before demo
- `npm test` passes.
- `npm run build` succeeds.
- Test camera permission allow/deny and camera stop/restart on target Android phone.
- Test one hand, closed hands, both open hands, hands leaving frame, fast motion, low light, and cooldown behavior.
- Test model loading failure, correct model load, no detections, multiple detections, repeated scans, voice unavailable, and browser background/foreground.
- Confirm gesture only invokes one scan per hold and manual button remains functional.
- Do not test while walking near traffic, stairs, curbs, or other hazards. Prototype must not be used as sole mobility support.
