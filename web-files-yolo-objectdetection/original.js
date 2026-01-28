const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

const MODEL_PATH = 'best.onnx';
const INPUT_WIDTH = 320;
const INPUT_HEIGHT = 320;

const colors = ['red', 'green', 'blue', 'yellow'];

async function setupCamera() 
{
  const stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;
  return new Promise(resolve => {
    video.onloadedmetadata = () => {
      resolve(video);
    };
  });
}

function preprocess(videoEl) {
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = INPUT_WIDTH;
  tmpCanvas.height = INPUT_HEIGHT;
  const tmpCtx = tmpCanvas.getContext('2d');
  tmpCtx.drawImage(videoEl, 0, 0, INPUT_WIDTH, INPUT_HEIGHT);
  const imageData = tmpCtx.getImageData(0, 0, INPUT_WIDTH, INPUT_HEIGHT);
  const { data } = imageData;

  const input = new Float32Array(INPUT_WIDTH * INPUT_HEIGHT * 3);
  for (let i = 0; i < INPUT_WIDTH * INPUT_HEIGHT; i++) {
    input[i] = data[i * 4] / 255.0;
    input[i + INPUT_WIDTH * INPUT_HEIGHT] = data[i * 4 + 1] / 255.0;
    input[i + 2 * INPUT_WIDTH * INPUT_HEIGHT] = data[i * 4 + 2] / 255.0;
  }

  return input;
}

function sigmoid(x) {
  return 1 / (1 + Math.exp(-x));
}

function processOutput(output, confThreshold = 0.4, iouThreshold = 0.5) {
  const boxes = [];
  const data = output.data;
  const numDetections = data.length / 85;

  for (let i = 0; i < numDetections; i++) {
    const offset = i * 85;
    const conf = sigmoid(data[offset + 4]);
    if (conf < confThreshold) continue;

    const classScores = data.slice(offset + 5, offset + 85);
    const maxClassScore = Math.max(...classScores);
    const classId = classScores.indexOf(maxClassScore);
    const finalConf = conf * sigmoid(maxClassScore);

    if (finalConf < confThreshold) continue;

    const [cx, cy, w, h] = data.slice(offset, offset + 4).map(sigmoid);
    const x1 = (cx - w / 2) * canvas.width;
    const y1 = (cy - h / 2) * canvas.height;
    const x2 = (cx + w / 2) * canvas.width;
    const y2 = (cy + h / 2) * canvas.height;

    boxes.push({ x1, y1, x2, y2, conf: finalConf, classId });
  }

  return boxes;
}

function drawBoxes(boxes) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  boxes.forEach(({ x1, y1, x2, y2, conf, classId }) => {
    ctx.strokeStyle = colors[classId % colors.length];
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillStyle = colors[classId % colors.length];
    ctx.font = '16px Arial';
    ctx.fillText(`Class ${classId}: ${conf.toFixed(2)}`, x1, y1 - 5);
  });
}

async function run() {
  await setupCamera();
  const session = await ort.InferenceSession.create(MODEL_PATH);

  const inputTensor = new ort.Tensor('float32', new Float32Array(INPUT_WIDTH * INPUT_HEIGHT * 3), [1, 3, INPUT_HEIGHT, INPUT_WIDTH]);

  const detectLoop = async () => {
    const inputData = preprocess(video);
    inputTensor.data.set(inputData);

    const feeds = {};
    feeds[session.inputNames[0]] = inputTensor;
    const output = await session.run(feeds);

    const outputTensor = output[session.outputNames[0]];
    const boxes = processOutput(outputTensor);

    drawBoxes(boxes);
    requestAnimationFrame(detectLoop);
  };
  detectLoop();
}

run();
