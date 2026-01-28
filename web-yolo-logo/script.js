/* =========================
   CONFIG
========================= */
const MODEL_PATH = "best.onnx"; // Make sure this file is in the same folder as index.html
const INPUT_WIDTH = 320;
const INPUT_HEIGHT = 320;
const CONF_THRESHOLD = 0.9;

const classNames = ["airtel", "background", "banglalink", "grameenphone", "robi", "teletalk"];
const colors = ["red", "green", "blue", "yellow", "purple", "cyan"];

/* =========================
   ELEMENTS
========================= */
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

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
   PREPROCESS FRAME
========================= */
function preprocess(videoEl) {
  const scale = Math.min(INPUT_WIDTH / videoEl.videoWidth, INPUT_HEIGHT / videoEl.videoHeight);
  const scaledWidth = videoEl.videoWidth * scale;
  const scaledHeight = videoEl.videoHeight * scale;
  const dx = (INPUT_WIDTH - scaledWidth) / 2;
  const dy = (INPUT_HEIGHT - scaledHeight) / 2;

  const tmpCanvas = document.createElement("canvas");
  tmpCanvas.width = INPUT_WIDTH;
  tmpCanvas.height = INPUT_HEIGHT;
  const tmpCtx = tmpCanvas.getContext("2d");

  // Letterbox with black background
  tmpCtx.fillStyle = "black";
  tmpCtx.fillRect(0, 0, INPUT_WIDTH, INPUT_HEIGHT);
  tmpCtx.drawImage(videoEl, 0, 0, videoEl.videoWidth, videoEl.videoHeight, dx, dy, scaledWidth, scaledHeight);

  const imageData = tmpCtx.getImageData(0, 0, INPUT_WIDTH, INPUT_HEIGHT);
  const data = imageData.data;
  const input = new Float32Array(1 * 3 * INPUT_HEIGHT * INPUT_WIDTH);
  const hw = INPUT_WIDTH * INPUT_HEIGHT;

  for (let i = 0; i < hw; i++) {
    input[i] = data[i * 4] / 255.0;          // R
    input[i + hw] = data[i * 4 + 1] / 255.0; // G
    input[i + 2 * hw] = data[i * 4 + 2] / 255.0; // B
  }

  return { input, scale, dx, dy };
}

/* =========================
   DRAW BOXES
========================= */
function drawBoxes(boxes, scale, dx, dy) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const canvasScale = Math.min(canvas.width / video.videoWidth, canvas.height / video.videoHeight);
  const offsetX = (canvas.width - video.videoWidth * canvasScale) / 2;
  const offsetY = (canvas.height - video.videoHeight * canvasScale) / 2;

  boxes.forEach(b => {
    // Undo letterbox scaling to get video coordinates
    const x1v = (b.x1 - dx) / scale;
    const y1v = (b.y1 - dy) / scale;
    const x2v = (b.x2 - dx) / scale;
    const y2v = (b.y2 - dy) / scale;

    // Map video coordinates to canvas coordinates
    const cx1 = x1v * canvasScale + offsetX;
    const cy1 = y1v * canvasScale + offsetY;
    const cx2 = x2v * canvasScale + offsetX;
    const cy2 = y2v * canvasScale + offsetY;

    const w = cx2 - cx1;
    const h = cy2 - cy1;

    const color = colors[b.classId % colors.length];
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(cx1, cy1, w, h);

    ctx.fillStyle = color;
    ctx.font = "16px Arial";
    ctx.fillText(`${classNames[b.classId]} ${b.conf.toFixed(2)}`, cx1, cy1 > 20 ? cy1 - 5 : cy1 + 15);
  });
}

/* =========================
   MAIN DETECTION LOOP
========================= */
async function run() {
  await setupCamera();

  // Use global 'ort' from script tag
  const session = await ort.InferenceSession.create(MODEL_PATH, { executionProviders: ["wasm"] });

  const inputTensor = new ort.Tensor(
    "float32",
    new Float32Array(1 * 3 * INPUT_HEIGHT * INPUT_WIDTH),
    [1, 3, INPUT_HEIGHT, INPUT_WIDTH]
  );

  async function detect() {
    const { input, scale, dx, dy } = preprocess(video);
    inputTensor.data.set(input);

    const feeds = {};
    feeds[session.inputNames[0]] = inputTensor;

    const output = await session.run(feeds);
    const outputTensor = output[session.outputNames[0]];
    const data = outputTensor.data;
    const numDetections = outputTensor.dims[1];

    const boxes = [];

    for (let i = 0; i < numDetections; i++) {
      const base = i * 6;
      const conf = data[base + 4];
      if (conf < CONF_THRESHOLD) continue;

      const classId = Math.round(data[base + 5]);
      if (classId === 1) continue; // skip background

      boxes.push({
        x1: data[base],
        y1: data[base + 1],
        x2: data[base + 2],
        y2: data[base + 3],
        conf,
        classId
      });
    }

    drawBoxes(boxes, scale, dx, dy);
    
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
    
    requestAnimationFrame(detect);
  }

  detect();
}

// Start everything
run();
