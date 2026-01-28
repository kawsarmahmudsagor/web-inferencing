const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const MODEL_PATH = "best.onnx";
const INPUT_SIZE = 320;
const CONF_THRESHOLD = 0.5;

// ================= CAMERA =================
async function setupCamera() {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { exact: "environment" } }
    });
  } catch {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
  }

  video.srcObject = stream;
  await video.play();

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
}

// ================= PREPROCESS =================
function preprocess(video) {
  const tmp = document.createElement("canvas");
  tmp.width = INPUT_SIZE;
  tmp.height = INPUT_SIZE;
  const tctx = tmp.getContext("2d");

  // IMPORTANT: direct resize, NO letterbox
  tctx.drawImage(video, 0, 0, INPUT_SIZE, INPUT_SIZE);

  const img = tctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
  const input = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

  for (let i = 0; i < INPUT_SIZE * INPUT_SIZE; i++) {
    input[i] = img[i * 4] / 255;
    input[i + INPUT_SIZE * INPUT_SIZE] = img[i * 4 + 1] / 255;
    input[i + 2 * INPUT_SIZE * INPUT_SIZE] = img[i * 4 + 2] / 255;
  }

  return input;
}

// ================= POSTPROCESS (NMS OUTPUT) =================
// ONNX output: [1, 300, 6]
// [x1, y1, x2, y2, conf, class]
function processOutput(output) {
  const data = output.data;
  const boxes = [];

  const sx = canvas.width / INPUT_SIZE;
  const sy = canvas.height / INPUT_SIZE;

  for (let i = 0; i < data.length; i += 6) {
    const conf = data[i + 4];
    if (conf < CONF_THRESHOLD) continue;

    let x1 = data[i] * sx;
    let y1 = data[i + 1] * sy;
    let x2 = data[i + 2] * sx;
    let y2 = data[i + 3] * sy;

    // clamp (safety)
    x1 = Math.max(0, Math.min(canvas.width, x1));
    y1 = Math.max(0, Math.min(canvas.height, y1));
    x2 = Math.max(0, Math.min(canvas.width, x2));
    y2 = Math.max(0, Math.min(canvas.height, y2));

    if (x2 <= x1 || y2 <= y1) continue;

    boxes.push({ x1, y1, x2, y2, conf });
  }

  return boxes;
}

// ================= DRAW =================
function draw(boxes) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (const b of boxes) {
    ctx.strokeStyle = "#00BFFF";
    ctx.lineWidth = 3;
    ctx.strokeRect(
      b.x1,
      b.y1,
      b.x2 - b.x1,
      b.y2 - b.y1
    );

    ctx.fillStyle = "#00BFFF";
    ctx.font = "16px Arial";
    ctx.fillText(
      `Sky ${b.conf.toFixed(2)}`,
      b.x1 + 5,
      Math.max(16, b.y1 - 5)
    );
  }
}

// ================= MAIN =================
async function run() {
  await setupCamera();

  const session = await ort.InferenceSession.create(MODEL_PATH);

  const inputTensor = new ort.Tensor(
    "float32",
    new Float32Array(3 * INPUT_SIZE * INPUT_SIZE),
    [1, 3, INPUT_SIZE, INPUT_SIZE]
  );

  async function loop() {
    const input = preprocess(video);
    inputTensor.data.set(input);

    const feeds = {};
    feeds[session.inputNames[0]] = inputTensor;

    const output = await session.run(feeds);
    const boxes = processOutput(output[session.outputNames[0]]);

    draw(boxes);
    requestAnimationFrame(loop);
  }

  loop();
}

run();
