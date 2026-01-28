/* =========================
   CONFIG
========================= */
const MODEL_PATH = "models/best_saved_model_2/best_float32.tflite";
const INPUT_WIDTH = 320;
const INPUT_HEIGHT = 320;
const CONF_THRESHOLD = 0.7; // adjust as needed

const classNames = ["airtel", "background", "banglalink", "grameenphone", "robi", "teletalk"];
const colors = ["red", "green", "blue", "yellow", "purple", "cyan"];

/* =========================
   ELEMENTS
========================= */
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let model;
let frameCount = 0;
let lastTime = performance.now();
let fps = 0;

/* =========================
   CAMERA SETUP
========================= */
async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { ideal: "environment" } }
  });
  video.srcObject = stream;

  return new Promise(resolve => {
    video.onloadedmetadata = () => {
      video.play();
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      resolve();
    };
  });
}

/* =========================
   LOAD TFLITE MODEL
========================= */
async function loadModel() {
  tf.wasm.setWasmPaths(
    "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.16.0/dist/"
  );
  await tf.setBackend("wasm");
  await tf.ready();

  model = await tflite.loadTFLiteModel(MODEL_PATH);
  console.log("✅ TFLite model loaded");
}

/* =========================
   PREPROCESS FRAME
========================= */
function preprocess(videoEl) {
  const tmpCanvas = document.createElement("canvas");
  tmpCanvas.width = INPUT_WIDTH;
  tmpCanvas.height = INPUT_HEIGHT;
  const tmpCtx = tmpCanvas.getContext("2d");

  // Draw video directly to model input
  tmpCtx.drawImage(videoEl, 0, 0, INPUT_WIDTH, INPUT_HEIGHT);

  const tensor = tf.browser.fromPixels(tmpCanvas)
    .toFloat()
    .div(255.0)
    .expandDims(0); // shape [1, 320, 320, 3]

  return tensor;
}

/* =========================
   DRAW BOXES
========================= */
function drawBoxes(boxes) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  boxes.forEach(b => {
    // Assume coordinates are normalized [0, 1]
    const x1 = b.x1 * canvas.width;
    const y1 = b.y1 * canvas.height;
    const x2 = b.x2 * canvas.width;
    const y2 = b.y2 * canvas.height;
    const w = x2 - x1;
    const h = y2 - y1;

    // Only draw if box has valid dimensions
    if (w > 2 && h > 2) {
      const color = colors[b.classId % colors.length];
      
      // Draw rectangle
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.strokeRect(x1, y1, w, h);

      // Draw label background
      ctx.fillStyle = color;
      const label = `${classNames[b.classId] || 'Unknown'} ${b.conf.toFixed(2)}`;
      const metrics = ctx.measureText(label);
      const labelHeight = 20;
      const labelY = y1 > labelHeight ? y1 - 5 : y1 + h + 15;
      
      ctx.fillRect(x1, labelY - labelHeight, metrics.width + 4, labelHeight);
      
      // Draw label text
      ctx.fillStyle = "#000";
      ctx.font = "bold 12px Arial";
      ctx.fillText(label, x1 + 2, labelY - 5);
    }
  });
}

/* =========================
   MAIN LOOP
========================= */
async function detect() {
  const inputTensor = preprocess(video);

  // Run inference
  const outputTensor = model.predict(inputTensor);
  
  // Log output shape for debugging
  console.log("Output shape:", outputTensor.shape);
  
  // Reshape output to [300, 6] (remove batch dimension)
  const reshaped = outputTensor.reshape([300, 6]);
  const data = await reshaped.data();
  
  console.log("Sample output values:", data[0], data[1], data[2], data[3], data[4], data[5]);
  
  // Output format: [x1, y1, x2, y2, conf, class_id] for each detection
  const numDetections = 300;
  const boxes = [];

  for (let i = 0; i < numDetections; i++) {
    const base = i * 6;
    const x1Raw = data[base + 0];
    const y1Raw = data[base + 1];
    const x2Raw = data[base + 2];
    const y2Raw = data[base + 3];
    const conf = data[base + 4];
    const classId = Math.round(data[base + 5]);

    // Filter by confidence threshold
    if (conf < CONF_THRESHOLD) continue;

    // Skip background class (index 1)
    if (classId === 1) continue;

    // Clamp coordinates to [0, 1] if normalized, or [0, INPUT_WIDTH/HEIGHT] if in pixel space
    const x1 = Math.max(0, Math.min(1, x1Raw));
    const y1 = Math.max(0, Math.min(1, y1Raw));
    const x2 = Math.max(0, Math.min(1, x2Raw));
    const y2 = Math.max(0, Math.min(1, y2Raw));

    if (x2 > x1 && y2 > y1) {
      boxes.push({ x1, y1, x2, y2, conf, classId });
      console.log(`Box ${i}: (${x1.toFixed(3)}, ${y1.toFixed(3)}, ${x2.toFixed(3)}, ${y2.toFixed(3)}) conf=${conf.toFixed(3)} class=${classId}`);
    }
  }

  console.log(`Detections after filter: ${boxes.length}`);

  // Draw bounding boxes
  drawBoxes(boxes);
  
  // Calculate and display FPS
  frameCount++;
  const currentTime = performance.now();
  if (currentTime - lastTime >= 1000) {
    fps = frameCount;
    frameCount = 0;
    lastTime = currentTime;
  }
  
  // Draw FPS on canvas
  ctx.fillStyle = "#00FF00";
  ctx.font = "bold 18px monospace";
  ctx.fillText(`FPS: ${fps}`, 10, 30);

  tf.dispose([inputTensor, outputTensor, reshaped]);
  requestAnimationFrame(detect);
}


/* =========================
   START EVERYTHING
========================= */
(async () => {
  await setupCamera();
  await loadModel();
  detect();
})();