# Blind Navigator — Version 1 (Manual Scan)

A phone-only visual assistance prototype. The user starts the phone camera and presses **Scan Scene** to request an on-demand description of the current view. The app uses a locally selected YOLOv8n/COCO ONNX object-detection model in the browser, groups recognised objects into left, centre and right image zones, displays detections, and reads a short scene summary using browser speech synthesis.

## Features
- Smartphone camera input; no external hardware or sensors.
- Manual **Scan Scene** button; no hand-gesture detection or gesture-triggered scan.
- YOLO ONNX object detection in the browser.
- Left / centre / right image-position grouping.
- Detection list, confidence scores, and visual bounding boxes.
- On-demand spoken scene summary and voice test.
- Camera processing and inference are intended to run in the browser; the app does not intentionally upload camera frames.

## Run locally

1. Install Node.js (18+ recommended).
2. In this project folder run `npm install`.
3. Run `npm run dev` and open the local URL printed by Vite.
4. Choose a compatible YOLOv8n COCO ONNX model using **Choose ONNX model**.
5. Start the camera, grant camera permission, and press **Scan Scene**.

Camera access generally requires HTTPS or localhost. Model weights are not included in this repository; see `SETUP.md` for model expectations and deployment notes.

## Limitations and safety

This is an experimental scene-description prototype, not a certified mobility aid. It does not measure distance, detect all hazards, predict collisions, identify a safe route, or guarantee that any direction is clear. Object detection can miss objects or misclassify the scene. Do not rely on it as a replacement for a cane, guide dog, established mobility skills, or other safety practices.

## Development

- `npm test` — run the included unit tests.
- `npm run build` — create the production build in `dist/`.
- `npm run preview` — preview the production build locally.
