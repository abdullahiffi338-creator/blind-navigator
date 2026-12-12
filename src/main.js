import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/+esm';
import { COCO_LABELS, summarizeDetections, shouldSpeak } from './navigation.js';

const $ = id => document.getElementById(id);
const video = $('camera');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');
const state = { stream: null, session: null, modelInput: null, running: false, lastSpokenAt: -Infinity, scans: 0, detections: [], inferBusy: false };
const SPEECH_COOLDOWN_MS = 7000;
const MODEL_SIZE = 640;

function message(text) { $('runtimeMessage').textContent = text; }
function setModelStatus(text, good = false) { $('modelStatus').textContent = text; $('modelStatus').classList.toggle('good', good); }

function speak(text) {
  if (!('speechSynthesis' in window)) { message('Speech synthesis is not supported in this browser.'); return; }
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 0.96;
  utterance.pitch = 1;
  utterance.volume = 1;
  const voices = window.speechSynthesis.getVoices();
  const preferred = voices.find(v => /^en(-|_)/i.test(v.lang));
  if (preferred) utterance.voice = preferred;
  window.speechSynthesis.speak(utterance);
}

async function loadYolo(file) {
  setModelStatus('Loading model…');
  try {
    const bytes = await file.arrayBuffer();
    state.session = await ort.InferenceSession.create(bytes, { executionProviders: ['webgl', 'wasm'], graphOptimizationLevel: 'all' });
    state.modelInput = state.session.inputNames[0];
    setModelStatus(`Loaded: ${file.name}`, true);
    message('Object detection model ready. Start the camera, then press Scan Scene when you want a description.');
  } catch (error) {
    state.session = null;
    setModelStatus('Could not load this ONNX model');
    message(`Model error: ${error.message}`);
  }
}

function makeInput() {
  const sourceW = video.videoWidth, sourceH = video.videoHeight;
  const scale = Math.min(MODEL_SIZE / sourceW, MODEL_SIZE / sourceH);
  const drawW = Math.round(sourceW * scale), drawH = Math.round(sourceH * scale);
  const padX = Math.floor((MODEL_SIZE - drawW) / 2), padY = Math.floor((MODEL_SIZE - drawH) / 2);
  const temp = document.createElement('canvas'); temp.width = MODEL_SIZE; temp.height = MODEL_SIZE;
  const tctx = temp.getContext('2d', { willReadFrequently: true });
  tctx.fillStyle = '#808080'; tctx.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE);
  tctx.drawImage(video, padX, padY, drawW, drawH);
  const rgba = tctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
  const chw = new Float32Array(3 * MODEL_SIZE * MODEL_SIZE);
  const area = MODEL_SIZE * MODEL_SIZE;
  for (let i = 0; i < area; i++) { chw[i] = rgba[i * 4] / 255; chw[area + i] = rgba[i * 4 + 1] / 255; chw[2 * area + i] = rgba[i * 4 + 2] / 255; }
  return { tensor: new ort.Tensor('float32', chw, [1, 3, MODEL_SIZE, MODEL_SIZE]), scale, padX, padY, sourceW, sourceH };
}

function decodeYolo(output, prep) {
  const dims = output.dims;
  const data = output.data;
  let channelsFirst = dims.length === 3 && dims[1] < dims[2];
  const channels = channelsFirst ? dims[1] : dims[2];
  const count = channelsFirst ? dims[2] : dims[1];
  if (channels < 84) throw new Error(`Unexpected YOLO output shape: ${dims.join('×')}. Expected 84×8400 or 8400×84.`);
  const at = (row, col) => channelsFirst ? data[col * count + row] : data[row * channels + col];
  const raw = [];
  for (let i = 0; i < count; i++) {
    let best = -1, score = 0;
    for (let c = 0; c < 80; c++) { const value = at(i, c + 4); if (value > score) { score = value; best = c; } }
    if (score < 0.35 || best < 0) continue;
    const cx = at(i, 0), cy = at(i, 1), w = at(i, 2), h = at(i, 3);
    const x1 = Math.max(0, (cx - w / 2 - prep.padX) / prep.scale);
    const y1 = Math.max(0, (cy - h / 2 - prep.padY) / prep.scale);
    const x2 = Math.min(prep.sourceW, (cx + w / 2 - prep.padX) / prep.scale);
    const y2 = Math.min(prep.sourceH, (cy + h / 2 - prep.padY) / prep.scale);
    if (x2 > x1 && y2 > y1) raw.push({ label: COCO_LABELS[best], classId: best, score, box: [x1, y1, x2 - x1, y2 - y1] });
  }
  raw.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const item of raw) {
    const [x, y, w, h] = item.box;
    const suppressed = kept.some(k => {
      if (k.classId !== item.classId) return false;
      const [kx, ky, kw, kh] = k.box;
      const ix = Math.max(0, Math.min(x + w, kx + kw) - Math.max(x, kx));
      const iy = Math.max(0, Math.min(y + h, ky + kh) - Math.max(y, ky));
      const inter = ix * iy, union = w * h + kw * kh - inter;
      return union > 0 && inter / union > 0.45;
    });
    if (!suppressed) kept.push(item);
    if (kept.length >= 35) break;
  }
  return kept;
}

async function scanScene() {
  if (!state.running) { message('Start the camera before scanning.'); return; }
  if (!state.session) { message('No object detection model is loaded. Choose the model file first.'); speak('Please load the object detection model first.'); return; }
  if (state.inferBusy) return;
  state.inferBusy = true;
  $('scanButton').disabled = true;
  message('Analysing the current camera scene…');
  try {
    const prep = makeInput();
    const result = await state.session.run({ [state.modelInput]: prep.tensor });
    const output = result[state.session.outputNames[0]];
    const detections = decodeYolo(output, prep);
    state.detections = detections;
    const summary = summarizeDetections(detections, video.videoWidth);
    state.scans++;
    $('summaryHeading').textContent = `${summary.objectCount} recognised objects`;
    $('sceneSummary').textContent = summary.spoken;
    $('objectCount').textContent = summary.objectCount;
    $('personCount').textContent = summary.peopleCount;
    $('scanCount').textContent = state.scans;
    renderDetections(detections);
    drawDetections(detections);
    const now = Date.now();
    if (shouldSpeak(now, state.lastSpokenAt, SPEECH_COOLDOWN_MS)) {
      speak(summary.spoken);
      state.lastSpokenAt = now;
      message('Scene described. Press Scan Scene whenever you want another scan.');
    } else {
      message('Scene analysed. Speech cooldown is active; wait before requesting another scan.');
    }
  } catch (error) { message(`Scene analysis failed: ${error.message}`); speak('Scene analysis failed. Please try again.'); }
  finally { state.inferBusy = false; $('scanButton').disabled = false; }
}

function renderDetections(detections) {
  const list = $('detectionList');
  if (!detections.length) { list.innerHTML = '<p class="muted small">No objects passed the confidence threshold.</p>'; return; }
  list.replaceChildren();
  detections.slice(0, 15).forEach(d => {
    const item = document.createElement('div'); item.className = 'detection-item';
    const name = document.createElement('strong'); name.textContent = d.label;
    const meta = document.createElement('span'); meta.textContent = `${Math.round(d.score * 100)}% confidence · ${d.box[0] < video.videoWidth / 3 ? 'left' : d.box[0] + d.box[2] > video.videoWidth * 2 / 3 ? 'right' : 'centre'}`;
    item.append(name, meta); list.append(item);
  });
}

function drawDetections(detections) {
  if (!video.videoWidth) return;
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#5ee0b5'; ctx.lineWidth = Math.max(2, canvas.width / 320);
  ctx.font = `bold ${Math.max(14, canvas.width / 36)}px system-ui`;
  for (const d of detections) {
    const [x, y, w, h] = d.box;
    ctx.strokeRect(x, y, w, h);
    const label = `${d.label} ${Math.round(d.score * 100)}%`;
    ctx.fillStyle = '#5ee0b5'; ctx.fillRect(x, Math.max(0, y - 24), ctx.measureText(label).width + 10, 24);
    ctx.fillStyle = '#07110e'; ctx.fillText(label, x + 5, Math.max(17, y - 7));
  }
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia) { message('Camera access requires HTTPS or localhost and a supported browser.'); return; }
  $('startButton').disabled = true;
  try {
    if (!state.session) message('Starting camera. Load an object detection model for recognition.');
    state.stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } } });
    video.srcObject = state.stream;
    await video.play();
    $('cameraPlaceholder').classList.add('hidden');
    $('cameraStatus').textContent = 'Camera active'; $('cameraStatus').classList.add('online');
    $('stopButton').disabled = false; $('scanButton').disabled = false; state.running = true;
    if (state.session) message('Ready. Press Scan Scene to describe the current view.');
    else message('Camera is ready. Choose a YOLOv8n COCO ONNX model to enable scene recognition.');
  } catch (error) {
    stop(); message(`Could not start: ${error.message}. Check camera permission and use HTTPS.`);
  } finally { $('startButton').disabled = false; }
}

function stop() {
  state.running = false;
  if (state.stream) state.stream.getTracks().forEach(track => track.stop());
  state.stream = null; video.srcObject = null;
  if ('speechSynthesis' in window) window.speechSynthesis.cancel();
  $('cameraPlaceholder').classList.remove('hidden'); $('cameraStatus').textContent = 'Camera off'; $('cameraStatus').classList.remove('online');
  $('stopButton').disabled = true; $('scanButton').disabled = true; ctx.clearRect(0, 0, canvas.width, canvas.height);
}

$('modelFile').addEventListener('change', e => { const file = e.target.files?.[0]; if (file) loadYolo(file); });
$('startButton').addEventListener('click', start);
$('stopButton').addEventListener('click', stop);
$('scanButton').addEventListener('click', scanScene);
$('voiceButton').addEventListener('click', () => speak('Blind Navigator voice test. Raise both open hands in front of the camera to describe the scene.'));
window.addEventListener('beforeunload', stop);
if ('speechSynthesis' in window) window.speechSynthesis.getVoices();
