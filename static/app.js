/**
 * ═══════════════════════════════════════════════════════════════
 * KINETIC VISION — CLINICAL PRECISION LOGIC
 * ═══════════════════════════════════════════════════════════════
 */

import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/vision_bundle.mjs";

// ─── Configuration ───────────────────────────────────────────────
// Smart URL detection for securing WebSockets (WSS) and enabling Cross-Origin (GitHub -> HuggingFace)
const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
const IS_GITHUB_PAGES = window.location.hostname.includes('github.io');
const HF_BACKEND_HOST = 'mamgai1-abhi.hf.space'; // Your live HuggingFace Space

const wsHost = IS_GITHUB_PAGES ? HF_BACKEND_HOST : window.location.host;

const CONFIG = {
  WS_URL: `${protocol}//${wsHost}/ws`,
  MEDIAPIPE_WASM: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm',
  HAND_MODEL: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task',
  FRAME_INTERVAL_MS: 300, // ~3.3 FPS
  GAUGE_MAX_OFFSET: 251.2, // SVG Math: Pi * 80
  DEBOUNCE_FRAMES: 1, // Reduced to 1 because inference is heavy (~2s)
  CONFIDENCE_THRESHOLD: 30 // Reduced from 50 to allow softer predictions to type out
};

// ─── State ───────────────────────────────────────────────────────
let ws = null;
let handLandmarker = null;
let isCameraActive = false;
let isConnected = false;
let frameInterval = null;
let currentLanguage = 'ASL';
let isAwaitingInference = false;

// Debounce state
let currentTopPrediction = '';
let currentTopCount = 0;
let lastRenderedTopPrediction = '';

// ─── DOM Elements ────────────────────────────────────────────────
const DOM = {
  body: document.body,
  videoElement: document.getElementById('webcam'),
  overlayCanvas: document.getElementById('output_canvas'),
  cameraOverlay: document.getElementById('camera-overlay'),
  videoWrapper: document.getElementById('video-wrapper'),
  
  // Status
  systemStatus: document.getElementById('system-status'),
  latencyBadge: document.getElementById('latency-badge'),
  recIndicator: document.getElementById('rec-indicator'),
  
  // Data Panel
  gaugeProgress: document.getElementById('gauge-progress'),
  confidenceVal: document.getElementById('confidence-val'),
  predictionsList: document.getElementById('predictions-list'),
  translationOutput: document.getElementById('translation-output'),
};

const tempCanvas = document.createElement('canvas');
const tempCtx = tempCanvas.getContext('2d');

// ─── Startup Sequence ────────────────────────────────────────────

function runStartupSequence() {
  // Phase 1: Background Fade (0s to 0.4s)
  setTimeout(() => DOM.body.classList.add('startup-phase-1'), 50);
  
  // Phase 2: Header Pop (0.4s)
  setTimeout(() => DOM.body.classList.add('startup-phase-2'), 400);
  
  // Phase 3: Split Layout Slide (0.8s)
  setTimeout(() => DOM.body.classList.add('startup-phase-3'), 800);
  
  // Phase 4: Data Containers fade up (1.2s)
  setTimeout(() => DOM.body.classList.add('startup-phase-4'), 1200);
  
  setTimeout(() => initWebSocket(), 1500); // Start networking after UI settles
}

// ─── Application Core ────────────────────────────────────────────

function initWebSocket() {
  updateStatus('network', 'warn', 'Connecting...');
  
  ws = new WebSocket(CONFIG.WS_URL);
  
  ws.onopen = () => {
    isConnected = true;
    updateStatus('network', 'ok', 'Connected');
  };
  
  ws.onclose = () => {
    isConnected = false;
    updateStatus('network', 'error', 'Disconnected');
    setTimeout(initWebSocket, 2000);
  };
  
  ws.onerror = (err) => {
    updateStatus('network', 'error', 'Error');
  };
  
  ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    handlePrediction(data);
  };
}

async function initHandTracking() {
  try {
    updateStatus('model', 'processing', 'Loading Models...');

    const vision = await FilesetResolver.forVisionTasks(CONFIG.MEDIAPIPE_WASM);

    handLandmarker = await HandLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: CONFIG.HAND_MODEL,
        delegate: 'GPU',
      },
      runningMode: 'VIDEO',
      numHands: 1
    });

    updateStatus('model', 'ok', 'System Ready');
  } catch (error) {
    console.error("MediaPipe init error:", error);
    updateStatus('model', 'error', 'ML Init Failed');
  }
}

async function startCamera() {
  if (!handLandmarker) {
    await initHandTracking();
  }

  DOM.cameraOverlay.classList.add('hidden');
  
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'user', width: 640, height: 480 } // Force 4:3 standard
    });
    
    const video = DOM.videoElement;
    video.srcObject = stream;
    video.onloadedmetadata = () => {
      video.play();
      isCameraActive = true;
      DOM.videoWrapper.classList.add('active'); // removes blur
      DOM.recIndicator.classList.add('active'); // shows REC
      resizeCanvas();
      startFrameCapture();
    };
  } catch (err) {
    console.error("Camera error:", err);
    DOM.cameraOverlay.classList.remove('hidden');
    DOM.cameraOverlay.querySelector('h3').textContent = 'Camera blocked';
  }
}

function resizeCanvas() {
  const video = DOM.videoElement;
  const canvas = DOM.overlayCanvas;
  // Match the inner stream dims to maintain alignment
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
}

// ─── Loop & Logic ────────────────────────────────────────────────

function startFrameCapture() {
  if (frameInterval) clearInterval(frameInterval);

  frameInterval = setInterval(() => {
    if (!isCameraActive) return;
    
    // Animate Gear and Rec Dot
    updateStatus('model', 'processing', 'Analyzing');
    DOM.recIndicator.classList.add('processing');

    captureAndSendFrame();
  }, CONFIG.FRAME_INTERVAL_MS);
}

function captureAndSendFrame() {
  const video = DOM.videoElement;
  const canvas = DOM.overlayCanvas;
  const ctx = canvas.getContext('2d');
  
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const now = performance.now();
  
  if (handLandmarker) {
    const results = handLandmarker.detectForVideo(video, now);
    
    if (results.landmarks && results.landmarks.length > 0) {
      drawHandLandmarks(ctx, results.landmarks[0]);
      
      // Prevent frontend from spamming backend. Wait until last frame is processed!
      if (isConnected && !isAwaitingInference) {
        sendFrameToBackend(video);
      }
    } else {
      // No hands, stop gear
      updateStatus('model', 'ok', 'System Ready');
      DOM.recIndicator.classList.remove('processing');
    }
  }
}

function sendFrameToBackend(video) {
  isAwaitingInference = true;
  tempCanvas.width = 224;
  tempCanvas.height = 224;
  
  const size = Math.min(video.videoWidth, video.videoHeight);
  const sx = (video.videoWidth - size) / 2;
  const sy = (video.videoHeight - size) / 2;
  
  tempCtx.drawImage(video, sx, sy, size, size, 0, 0, 224, 224);
  const base64 = tempCanvas.toDataURL('image/jpeg', 0.85).split(',')[1];
  
  ws.send(JSON.stringify({
    frame: base64,
    language: currentLanguage
  }));
}

// ─── UI Rendering ────────────────────────────────────────────────

function drawHandLandmarks(ctx, landmarks) {
  ctx.save();
  ctx.fillStyle = '#C084FC'; // light purple
  ctx.strokeStyle = '#9333EA'; // mid purple
  ctx.lineWidth = 3;

  for (const point of landmarks) {
    ctx.beginPath();
    ctx.arc(point.x * ctx.canvas.width, point.y * ctx.canvas.height, 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

function handlePrediction(data) {
  isAwaitingInference = false;
  // Slow down status so it doesn't instantly snap back
  setTimeout(() => {
     updateStatus('model', 'ok', 'System Ready');
     DOM.recIndicator.classList.remove('processing');
  }, 100);

  if (data.error) {
    updateGauge(0);
    DOM.latencyBadge.textContent = 'Err';
    return;
  }

  // Update Latency
  DOM.latencyBadge.textContent = `${data.processing_time_ms} ms`;
  
  const confidencePct = Math.round(data.confidence * 100);
  
  updateGauge(confidencePct);
  updateTopPredictions(data.top5);
  handleDebounceOutput(data.prediction, confidencePct);
}

function updateGauge(pct) {
  // SVG Math: 0% = 251.2 offset, 100% = 0 offset
  const offset = CONFIG.GAUGE_MAX_OFFSET - (pct / 100) * CONFIG.GAUGE_MAX_OFFSET;
  DOM.gaugeProgress.style.strokeDashoffset = offset;
  
  DOM.confidenceVal.textContent = pct;
  
  if (pct < 60) {
    DOM.gaugeProgress.classList.add('low-confidence');
  } else {
    DOM.gaugeProgress.classList.remove('low-confidence');
  }
}

function updateTopPredictions(top5) {
  if (!top5) return;
  const entries = Object.entries(top5).sort((a,b) => b[1] - a[1]).slice(0, 3);
  
  let html = '';
  const newTopLabel = entries[0]?.[0];
  const isNewLeader = lastRenderedTopPrediction && newTopLabel && lastRenderedTopPrediction !== newTopLabel;
  lastRenderedTopPrediction = newTopLabel;

  entries.forEach((entry, i) => {
    const [label, prob] = entry;
    const pct = Math.round(prob * 100);
    const flashClass = (i === 0 && isNewLeader) ? 'new-leader' : '';
    
    html += `
      <div class="pred-row ${flashClass}">
        <span class="pred-label">${label}</span>
        <div class="pred-bar-bg">
          <div class="pred-bar-fill" style="width: ${Math.max(1, pct)}%"></div>
        </div>
        <span class="pred-score">${pct}%</span>
      </div>
    `;
  });

  DOM.predictionsList.innerHTML = html;
}

function handleDebounceOutput(prediction, confidencePct) {
  if (confidencePct > CONFIG.CONFIDENCE_THRESHOLD) {
    if (prediction === currentTopPrediction) {
      currentTopCount++;
    } else {
      currentTopPrediction = prediction;
      currentTopCount = 1;
    }
    
    // Commit if we hit exact debounce target
    if (currentTopCount === CONFIG.DEBOUNCE_FRAMES) {
      commitToConsole(prediction);
    }
  } else {
    currentTopCount = 0;
  }
}

function commitToConsole(char) {
  const container = DOM.translationOutput;
  // Remove placeholder
  const placeholder = container.querySelector('.console-placeholder');
  if (placeholder) placeholder.remove();
  
  // Find cursor
  const cursor = container.querySelector('.cursor');
  
  // Create animated span
  const charSpan = document.createElement('span');
  charSpan.className = 'console-char';
  charSpan.textContent = char;
  
  container.insertBefore(charSpan, cursor);
}

// ─── Utils ───────────────────────────────────────────────────────

function updateStatus(type, state, text) {
  // Master status component
  const el = DOM.systemStatus;
  el.className = `status-pill status-${state}`;
  el.querySelector('span').textContent = text;
}

function switchLanguage(lang) {
  currentLanguage = lang;
  DOM.body.setAttribute('data-theme', lang);
  
  const isl = document.getElementById('btn-isl');
  const asl = document.getElementById('btn-asl');
  
  if (lang === 'ISL') {
    isl.classList.add('active');
    asl.classList.remove('active');
  } else {
    asl.classList.add('active');
    isl.classList.remove('active');
  }
  
  // Clear counts and console on change
  currentTopCount = 0;
}

function clearGloss() {
  currentTopCount = 0;
  DOM.translationOutput.innerHTML = `<span class="console-placeholder">Awaiting input...</span><span class="cursor">_</span>`;
}

// ─── INIT ────────────────────────────────────────────────────────

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', runStartupSequence);
} else {
  // If the module loaded after the event fired
  runStartupSequence();
}

// Expose globally for onclicks
window.startCamera = startCamera;
window.switchLanguage = switchLanguage;
window.clearGloss = clearGloss;
