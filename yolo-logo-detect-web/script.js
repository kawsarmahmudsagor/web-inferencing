const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

const MODEL_PATH = 'best.onnx';
const INPUT_WIDTH = 320;   // match export size
const INPUT_HEIGHT = 320;

const colors = ['red','green','blue','yellow','purple','cyan'];
const classNames = ['airtel','banglalink','grameenphone','robi','skitto','teletalk'];

// ----------------------------
// Setup back camera
// ----------------------------
async function setupCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: { exact: "environment" } }  // back camera
  });
  video.srcObject = stream;
  return new Promise(resolve => {
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      resolve(video);
    };
  });
}

// ----------------------------
// Preprocess video frame
// ----------------------------
function preprocess(videoEl) {
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = INPUT_WIDTH;
  tmpCanvas.height = INPUT_HEIGHT;
  const tmpCtx = tmpCanvas.getContext('2d');
  tmpCtx.drawImage(videoEl, 0, 0, INPUT_WIDTH, INPUT_HEIGHT);
  const imageData = tmpCtx.getImageData(0,0,INPUT_WIDTH,INPUT_HEIGHT);
  const { data } = imageData;

  const input = new Float32Array(1 * 3 * INPUT_HEIGHT * INPUT_WIDTH); // [1,3,H,W]
  for (let i = 0; i < INPUT_HEIGHT*INPUT_WIDTH; i++) {
    input[i] = data[i*4]/255.0;                         // R
    input[i + INPUT_HEIGHT*INPUT_WIDTH] = data[i*4+1]/255.0; // G
    input[i + 2*INPUT_HEIGHT*INPUT_WIDTH] = data[i*4+2]/255.0; // B
  }
  return input;
}

// ----------------------------
// Draw detections
// ----------------------------
function drawBoxes(boxes) {
  ctx.clearRect(0,0,canvas.width,canvas.height);
  boxes.forEach(b => {
    const scaleX = canvas.width / INPUT_WIDTH;
    const scaleY = canvas.height / INPUT_HEIGHT;
    const x = b.x1 * scaleX;
    const y = b.y1 * scaleY;
    const w = (b.x2 - b.x1) * scaleX;
    const h = (b.y2 - b.y1) * scaleY;

    ctx.strokeStyle = colors[b.classId % colors.length];
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);

    ctx.fillStyle = colors[b.classId % colors.length];
    ctx.font = '16px Arial';
    ctx.fillText(`${classNames[b.classId]}: ${b.conf.toFixed(2)}`, x, y - 5);
  });
}

// ----------------------------
// Run inference loop
// ----------------------------
async function run() {
  try {
    await setupCamera();
    const session = await ort.InferenceSession.create(MODEL_PATH);

    const inputTensor = new ort.Tensor('float32', new Float32Array(1*3*INPUT_HEIGHT*INPUT_WIDTH), [1,3,INPUT_HEIGHT,INPUT_WIDTH]);

    async function detectLoop() {
      const inputData = preprocess(video);
      inputTensor.data.set(inputData);

      const feeds = {};
      feeds[session.inputNames[0]] = inputTensor;
      const output = await session.run(feeds);

      const outputTensor = output[session.outputNames[0]];  // shape [1,300,6]
      const boxes = [];
      const data = outputTensor.data;
      const n = outputTensor.dims[1]; // 300 detections

      for (let i = 0; i < n; i++) {
        const base = i*6;
        const x1 = data[base];
        const y1 = data[base+1];
        const x2 = data[base+2];
        const y2 = data[base+3];
        const conf = data[base+4];
        const classId = data[base+5];
        if (conf > 0.4) boxes.push({x1,y1,x2,y2,conf,classId});
      }

      drawBoxes(boxes);
      requestAnimationFrame(detectLoop);
    }

    detectLoop();
  } catch(err) {
    console.error("Error running YOLO ONNX:", err);
  }
}

run();
