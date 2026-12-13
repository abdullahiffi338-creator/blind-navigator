
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import * as ort from 'onnxruntime-web';
import {
  COCO_LABELS,
  summarizeDetections,
  isTwoOpenPalms,
  gestureReady,
  shouldTriggerGesture
} from './navigation.js';
import './style.css';

const $ = id => document.getElementById(id);
const video = $('camera');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');

const state = {
  stream: null,
  session: null,
  modelInput: null,
  running: false,
  scans: 0,
  inferBusy: false,
  handLandmarker: null,
  gestureStart: null,
  lastGestureAt: -Infinity,
  lastHands: []
};

const MODEL_SIZE = 640;
const CONFIDENCE = 0.35;
const GESTURE_HOLD_MS = 900;
const GESTURE_COOLDOWN_MS = 4000;

// ONNX Runtime WASM configuration
ort.env.wasm.wasmPaths =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

// Use one thread to reduce runtime resource requirements.
ort.env.wasm.numThreads = 1;

// Disable SIMD for broader compatibility.
// This does not guarantee a smaller WASM download.
ort.env.wasm.simd = false;

let animationFrame = 0;

function message(t) {
  $('runtimeMessage').textContent = t;
}

function gestureMessage(t) {
  $('gestureStatus').textContent = t;
}

function modelStatus(t, good = false) {
  $('modelStatus').textContent = t;
  $('modelStatus').classList.toggle('good', good);
}

function speak(text) {
  if (!('speechSynthesis' in window)) {
    message('Speech synthesis is unavailable in this browser.');
    return;
  }

  speechSynthesis.cancel();

  const u = new SpeechSynthesisUtterance(text);
  u.rate = 0.95;
  u.volume = 1;

  const v = speechSynthesis.getVoices()
    .find(x => /^en(-|_)/i.test(x.lang));

  if (v) u.voice = v;

  speechSynthesis.speak(u);
}

function readableError(error) {
  if (error instanceof Error && error.message) {
    return error.message;
  }

  if (error && typeof error === 'object' &&
      'message' in error && error.message) {
    return String(error.message);
  }

  if (error && typeof error === 'object' && error.type) {
    return `Browser event: ${error.type} (check MediaPipe model/WASM network requests in DevTools)`;
  }

  if (typeof error === 'string' && error.trim()) {
    return error;
  }

  try {
    const text = JSON.stringify(error);
    if (text && text !== '{}') return text;
  } catch {}

  return 'Unknown initialization error (check network, browser compatibility, and model/CDN access)';
}

async function fetchAsset(url, label) {
  let response;

  try {
    response = await fetch(url, { cache: 'no-cache' });
  } catch (e) {
    throw new Error(
      `${label} download failed (${new URL(url).hostname}): ` +
      `${e?.message || 'network/CORS error'}. ` +
      'Check internet, browser console and whether this host is blocked.'
    );
  }

  if (!response.ok) {
    throw new Error(
      `${label} download returned HTTP ${response.status} ` +
      `from ${new URL(url).hostname}.`
    );
  }

  const bytes = await response.arrayBuffer();

  if (!bytes.byteLength) {
    throw new Error(`${label} download was empty.`);
  }

  return bytes;
}

async function initHands() {
  gestureMessage('Loading MediaPipe WASM…');

  const wasm =
    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm';

  const model =
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

  let vision;

  try {
    vision = await FilesetResolver.forVisionTasks(wasm);
  } catch (e) {
    throw new Error(
      `MediaPipe WASM initialization failed from jsDelivr. ` +
      `${e?.message || 'Check CDN access and WASM requests in DevTools.'}`
    );
  }

  gestureMessage('Downloading Hand Landmarker model…');

  const modelBytes = await fetchAsset(model, 'MediaPipe hand model');

  const common = {
    modelAssetBuffer: new Uint8Array(modelBytes)
  };

  const options = {
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.55,
    minHandPresenceConfidence: 0.55,
    minTrackingConfidence: 0.55
  };

  try {
    state.handLandmarker =
      await HandLandmarker.createFromOptions(vision, {
        ...options,
        baseOptions: {
          ...common,
          delegate: 'GPU'
        }
      });
  } catch (gpuError) {
    gestureMessage('GPU hand detection unavailable; retrying on CPU…');

    try {
      state.handLandmarker =
        await HandLandmarker.createFromOptions(vision, {
          ...options,
          baseOptions: common
        });
    } catch (cpuError) {
      throw new Error(
        `MediaPipe model loaded, but hand detector setup failed on GPU and CPU. ` +
        `${cpuError?.message || gpuError?.message || 'Unsupported browser/runtime.'}`
      );
    }
  }

  gestureMessage(
    'Gesture ready: hold two open palms in view for 0.9 seconds.'
  );
}

function palmOpen(landmarks) {
  const wrist = landmarks[0];
  const tips = [8, 12, 16, 20];
  const pips = [6, 10, 14, 18];

  let extended = 0;

  for (let i = 0; i < 4; i++) {
    const dist = p =>
      Math.hypot(
        landmarks[p].x - wrist.x,
        landmarks[p].y - wrist.y
      );

    if (dist(tips[i]) > dist(pips[i]) * 1.12) {
      extended++;
    }
  }

  const thumb =
    Math.hypot(
      landmarks[4].x - landmarks[2].x,
      landmarks[4].y - landmarks[2].y
    ) > 0.045;

  return extended >= 3 && thumb;
}

function drawHands(results) {
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const hands = results.landmarks || [];

  ctx.strokeStyle = '#72e5bd';
  ctx.fillStyle = '#72e5bd';
  ctx.lineWidth = 3;

  for (const lm of hands) {
    for (const p of lm) {
      ctx.beginPath();
      ctx.arc(
        p.x * canvas.width,
        p.y * canvas.height,
        4,
        0,
        Math.PI * 2
      );
      ctx.fill();
    }
  }
}

function handLoop() {
  if (!state.running || !state.handLandmarker) return;

  if (video.readyState >= 2) {
    const results =
      state.handLandmarker.detectForVideo(video, performance.now());

    drawHands(results);

    const hands = (results.landmarks || []).map(openPalm => ({
      openPalm: palmOpen(openPalm)
    }));

    state.lastHands = hands;

    const valid = isTwoOpenPalms(hands);
    const now = performance.now();

    if (valid) {
      if (state.gestureStart === null) {
        state.gestureStart = now;
      }

      const progress = Math.min(
        100,
        (now - state.gestureStart) / GESTURE_HOLD_MS * 100
      );

      $('gestureProgress').style.width = `${progress}%`;
      $('gestureIndicator').classList.add('active');
      $('gestureStateText').textContent = 'Two open palms detected';

      if (
        gestureReady(now, state.gestureStart, GESTURE_HOLD_MS) &&
        shouldTriggerGesture(
          now,
          state.lastGestureAt,
          GESTURE_COOLDOWN_MS
        )
      ) {
        state.lastGestureAt = now;
        state.gestureStart = null;
        $('gestureProgress').style.width = '0%';

        gestureMessage(
          'Gesture accepted. Starting one scene scan.'
        );

        scanScene('gesture');
      } else {
        gestureMessage('Hold both open palms steady…');
      }
    } else {
      state.gestureStart = null;
      $('gestureProgress').style.width = '0%';
      $('gestureIndicator').classList.remove('active');

      $('gestureStateText').textContent =
        hands.length ? 'Hand(s) detected' : 'Waiting for hands';

      gestureMessage('Show both open palms to trigger a scan.');
    }
  }

  animationFrame = requestAnimationFrame(handLoop);
}

async function loadYolo(file) {
  modelStatus('Loading model…');

  try {
    const bytes = await file.arrayBuffer();

    state.session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all'
    });

    state.modelInput = state.session.inputNames[0];

    modelStatus(`Loaded: ${file.name}`, true);

    message(
      'Model loaded with WebAssembly CPU backend. ' +
      'Start camera; gesture trigger and manual scan are available.'
    );
  } catch (e) {
    state.session = null;
    modelStatus('Model load failed');
    message(`Model error: ${e.message}`);
  }
}

function prepareInput() {
  const sw = video.videoWidth;
  const sh = video.videoHeight;

  const scale = Math.min(
    MODEL_SIZE / sw,
    MODEL_SIZE / sh
  );

  const dw = Math.round(sw * scale);
  const dh = Math.round(sh * scale);

  const px = Math.floor((MODEL_SIZE - dw) / 2);
  const py = Math.floor((MODEL_SIZE - dh) / 2);

  const c = document.createElement('canvas');
  c.width = c.height = MODEL_SIZE;

  const cc = c.getContext('2d', {
    willReadFrequently: true
  });

  cc.fillStyle = '#808080';
  cc.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
  cc.drawImage(video, px, py, dw, dh);

  const rgba =
    cc.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;

  const area = MODEL_SIZE * MODEL_SIZE;
  const chw = new Float32Array(area * 3);

  for (let i = 0; i < area; i++) {
    chw[i] = rgba[i * 4] / 255;
    chw[area + i] = rgba[i * 4 + 1] / 255;
    chw[area * 2 + i] = rgba[i * 4 + 2] / 255;
  }

  return {
    tensor: new ort.Tensor(
      'float32',
      chw,
      [1, 3, MODEL_SIZE, MODEL_SIZE]
    ),
    scale,
    px,
    py,
    sw,
    sh
  };
}

function decode(output, p) {
  const d = output.dims;
  const data = output.data;

  const cf = d.length === 3 && d[1] < d[2];
  const channels = cf ? d[1] : d[2];
  const count = cf ? d[2] : d[1];

  if (channels < 84) {
    throw new Error(
      `Unsupported YOLO output shape ${d.join('×')}; ` +
      'expected 84×8400 or 8400×84.'
    );
  }

  const at = (r, c) =>
    cf ? data[c * count + r] : data[r * channels + c];

  const items = [];

  for (let i = 0; i < count; i++) {
    let cls = -1;
    let score = 0;

    for (let c = 0; c < 80; c++) {
      const s = at(i, c + 4);

      if (s > score) {
        score = s;
        cls = c;
      }
    }

    if (score < CONFIDENCE) continue;

    const cx = at(i, 0);
    const cy = at(i, 1);
    const w = at(i, 2);
    const h = at(i, 3);

    const x = Math.max(
      0,
      (cx - w / 2 - p.px) / p.scale
    );

    const y = Math.max(
      0,
      (cy - h / 2 - p.py) / p.scale
    );

    const x2 = Math.min(
      p.sw,
      (cx + w / 2 - p.px) / p.scale
    );

    const y2 = Math.min(
      p.sh,
      (cy + h / 2 - p.py) / p.scale
    );

    if (x2 > x && y2 > y) {
      items.push({
        label: COCO_LABELS[cls],
        classId: cls,
        score,
        box: [x, y, x2 - x, y2 - y]
      });
    }
  }

  items.sort((a, b) => b.score - a.score);

  const kept = [];

  for (const a of items) {
    const [x, y, w, h] = a.box;

    const overlap = kept.some(b => {
      if (a.classId !== b.classId) return false;

      const [bx, by, bw, bh] = b.box;

      const iw = Math.max(
        0,
        Math.min(x + w, bx + bw) - Math.max(x, bx)
      );

      const ih = Math.max(
        0,
        Math.min(y + h, by + bh) - Math.max(y, by)
      );

      const inter = iw * ih;

      return inter / (w * h + bw * bh - inter) > 0.45;
    });

    if (!overlap) kept.push(a);
    if (kept.length >= 35) break;
  }

  return kept;
}

function render(dets) {
  $('detectionList').replaceChildren();

  if (!dets.length) {
    const p = document.createElement('p');
    p.className = 'muted small';
    p.textContent = 'No objects passed the confidence threshold.';
    $('detectionList').append(p);
    return;
  }

  dets.slice(0, 15).forEach(d => {
    const item = document.createElement('div');
    item.className = 'detection-item';

    const name = document.createElement('strong');
    name.textContent = d.label;

    const meta = document.createElement('span');

    const [x, , w] = d.box;

    meta.textContent =
      `${Math.round(d.score * 100)}% · ` +
      `${x + w / 2 < video.videoWidth / 3
        ? 'left'
        : x + w / 2 > video.videoWidth * 2 / 3
          ? 'right'
          : 'centre'}`;

    item.append(name, meta);
    $('detectionList').append(item);
  });
}

function drawBoxes(dets) {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  ctx.strokeStyle = '#5ee0b5';
  ctx.lineWidth = Math.max(2, canvas.width / 320);
  ctx.font = `bold ${Math.max(14, canvas.width / 36)}px system-ui`;

  for (const d of dets) {
    const [x, y, w, h] = d.box;

    ctx.strokeRect(x, y, w, h);

    const label =
      `${d.label} ${Math.round(d.score * 100)}%`;

    ctx.fillStyle = '#5ee0b5';

    ctx.fillRect(
      x,
      Math.max(0, y - 24),
      ctx.measureText(label).width + 10,
      24
    );

    ctx.fillStyle = '#07110e';
    ctx.fillText(label, x + 5, Math.max(17, y - 7));
  }
}

async function scanScene(source = 'button') {
  if (!state.running) {
    message('Start camera before scanning.');
    return;
  }

  if (!state.session) {
    message('Load a compatible ONNX model before scanning.');

    if (source === 'gesture') {
      speak('Please load the object detection model first.');
    }

    return;
  }

  if (state.inferBusy) return;

  state.inferBusy = true;
  $('scanButton').disabled = true;

  message(
    source === 'gesture'
      ? 'Gesture accepted. Analysing scene…'
      : 'Analysing current scene…'
  );

  try {
    const prep = prepareInput();

    const out = await state.session.run({
      [state.modelInput]: prep.tensor
    });

    const dets = decode(
      out[state.session.outputNames[0]],
      prep
    );

    const summary =
      summarizeDetections(dets, video.videoWidth);

    state.scans++;

    $('summaryHeading').textContent =
      `${summary.objectCount} recognised objects`;

    $('sceneSummary').textContent = summary.spoken;
    $('objectCount').textContent = summary.objectCount;
    $('personCount').textContent = summary.peopleCount;
    $('scanCount').textContent = state.scans;

    render(dets);
    drawBoxes(dets);

    message(
      'Scene analysed. This is a visual description, not a safety assessment.'
    );

    speak(summary.spoken);
  } catch (e) {
    message(`Scene analysis failed: ${e.message}`);
    speak('Scene analysis failed. Please try again.');
  } finally {
    state.inferBusy = false;
    $('scanButton').disabled = false;
  }
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia) {
    message(
      'Camera requires HTTPS or localhost in a supported browser.'
    );
    return;
  }

  $('startButton').disabled = true;

  try {
    state.stream =
      await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 }
        }
      });

    video.srcObject = state.stream;
    await video.play();

    $('cameraPlaceholder').classList.add('hidden');
    $('cameraStatus').textContent = 'Camera active';
    $('cameraStatus').classList.add('online');
    $('stopButton').disabled = false;
    $('scanButton').disabled = false;

    state.running = true;

    try {
      await initHands();
      cancelAnimationFrame(animationFrame);
      handLoop();
    } catch (e) {
      gestureMessage(
        `Gesture detector failed: ${readableError(e)}. ` +
        'Button scan still works.'
      );

      message(
        `Camera started; gesture detector failed to load: ` +
        `${readableError(e)}. Manual scan remains available.`
      );
    }
  } catch (e) {
    stop();

    message(
      `Camera could not start: ${e.message}. Check permissions and use HTTPS.`
    );
  } finally {
    $('startButton').disabled = false;
  }
}

function stop() {
  state.running = false;

  cancelAnimationFrame(animationFrame);

  if (state.stream) {
    state.stream.getTracks().forEach(t => t.stop());
  }

  state.stream = null;
  video.srcObject = null;

  if (state.handLandmarker) {
    state.handLandmarker.close();
    state.handLandmarker = null;
  }

  if ('speechSynthesis' in window) {
    speechSynthesis.cancel();
  }

  $('cameraPlaceholder').classList.remove('hidden');
  $('cameraStatus').textContent = 'Camera off';
  $('cameraStatus').classList.remove('online');
  $('stopButton').disabled = true;
  $('scanButton').disabled = true;
  $('gestureProgress').style.width = '0%';

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  gestureMessage('Gesture detector stopped.');
}

$('modelFile').addEventListener('change', e => {
  const f = e.target.files?.[0];
  if (f) loadYolo(f);
});

$('startButton').addEventListener('click', start);
$('stopButton').addEventListener('click', stop);
$('scanButton').addEventListener('click', () => scanScene('button'));

$('voiceButton').addEventListener('click', () => {
  speak(
    'Blind Navigator voice test. ' +
    'Hold two open palms in view to scan the scene.'
  );
});

window.addEventListener('beforeunload', stop);

if ('speechSynthesis' in window) {
  speechSynthesis.getVoices();
}
