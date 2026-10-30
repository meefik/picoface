/**
 * Constructs a face detector using the PICO algorithm with rotation invariance.
 *
 * Reference: https://arxiv.org/abs/1305.4537
 * Source: https://github.com/meefik/picoface
 *
 * @param {ArrayBuffer|ArrayLike<number>} cascade Classification cascade data.
 * @param {Object} [options] Algorithm options.
 * @param {number} [options.shiftfactor=0.1] Step size as a fraction of window size.
 * @param {number} [options.scalefactor=1.1] Scale reduction factor per iteration (must be > 1).
 * @param {number} [options.initialsize=0.1] Minimum face size as a fraction of sqrt(width * height).
 * @param {number} [options.threshold=0.2] Overlap threshold for clustering.
 * @param {number} [options.memory=1] Number of frames to keep in memory for smoothing.
 * @param {number[]} [options.rotation=[0]] Array of rotation angles (degrees).
 * @returns {function} Detector function.
 */
function createDetector(cascade, options = {}) {
  const {
    shiftfactor = 0.1,
    scalefactor = 1.1,
    initialsize = 0.1,
    threshold = 0.2,
    memory = 1,
  } = options;
  if (!(shiftfactor > 0)) throw new RangeError("shiftfactor must be > 0");
  if (!(scalefactor > 1)) throw new RangeError("scalefactor must be > 1");
  if (!(initialsize >= 0)) throw new RangeError("initialsize must be >= 0");
  if (!(Number.isInteger(memory) && memory >= 1)) {
    throw new RangeError("memory must be an integer >= 1");
  }
  // normalize angles to integers in [0, 360) to index the sin/cos tables
  const rotation = (options.rotation || [0]).map(
    (a) => ((Math.round(a) % 360) + 360) % 360,
  );
  if (!rotation.length || rotation.some(isNaN)) {
    throw new RangeError("rotation must be a non-empty array of numbers");
  }

  const runCascade = unpackCascade(new Int8Array(cascade));
  const memoryUpdater = getMemoryUpdater(memory);

  /**
   * Detects faces in the image.
   *
   * @param {ImageData} image Image data.
   * @returns {{r: number, c: number, s: number, q: number, a: number}[]} Array of detected faces with properties:
   *   r - row, c - col, s - size, q - quality, a - angle (degrees)
   */
  function detect(image) {
    const { data, width, height } = image;
    const pixels = grayscale(data);
    const dets = runCascade(pixels, width, height);
    return clusterDetections(memoryUpdater(dets), threshold);
  }

  /**
   * Unpacks cascade binary data and returns a classifier function.
   *
   * @param {Int8Array} bytes Cascade binary data.
   * @returns {function} Cascade classifier function.
   */
  function unpackCascade(bytes) {
    // use a DataView directly over the Int8Array buffer for fast reads
    const dview = new DataView(
      bytes.buffer,
      bytes.byteOffset,
      bytes.byteLength,
    );
    // skip the first 8 bytes of the cascade file
    // (cascade version number and metadata used during training)
    let p = 8;
    const tdepth = dview.getInt32(p, true);
    p += 4;
    const pow2tdepth = 1 << tdepth;
    const ntrees = dview.getInt32(p, true);
    p += 4;
    // allocate typed arrays sized ahead of time to reduce allocations
    const tcodes = new Int8Array(ntrees * 4 * pow2tdepth);
    const tpreds = new Float32Array(ntrees * pow2tdepth);
    const thresh = new Float32Array(ntrees);
    for (let t = 0; t < ntrees; ++t) {
      const base = t * 4 * pow2tdepth;
      // first 4 values are zeros (retained for historical layout compatibility)
      tcodes[base + 0] = 0;
      tcodes[base + 1] = 0;
      tcodes[base + 2] = 0;
      tcodes[base + 3] = 0;
      // copy rest of tcodes for this tree
      const sliceLen = 4 * pow2tdepth - 4;
      tcodes.set(bytes.subarray(p, p + sliceLen), base + 4);
      p += sliceLen;
      // read predictions (float32)
      for (let i = 0; i < pow2tdepth; ++i) {
        tpreds[t * pow2tdepth + i] = dview.getFloat32(p, true);
        p += 4;
      }
      // read threshold
      thresh[t] = dview.getFloat32(p, true);
      p += 4;
    }
    // cosine and sine tables (integer Q16 fixed-point) — using Int32Array is faster than pushing into JS arrays
    const qcostable = new Int32Array(360);
    const qsintable = new Int32Array(360);
    for (let i = 0; i < 360; ++i) {
      const a = (i * Math.PI) / 180;
      qcostable[i] = (Math.cos(a) * 256) | 0;
      qsintable[i] = (Math.sin(a) * 256) | 0;
    }

    /**
     * Runs the cascade classifier over the image at multiple scales and rotations.
     *
     * @param {Uint8Array} pixels Grayscale image pixels.
     * @param {number} width Image width.
     * @param {number} height Image height.
     * @returns {Array} Raw detection results.
     */
    function runCascade(pixels, width, height) {
      const detections = [];
      // a window smaller than 1px would never shrink further
      const minsize = Math.max(1, (initialsize * Math.sqrt(width * height)) | 0);
      const nrotations = rotation.length;
      let s = Math.min(width, height) | 0;
      while (s >= minsize) {
        const step = (shiftfactor * s + 1) | 0;
        // largest sampling distance from the window center (rotated points
        // can reach up to sqrt(2) * s / 2), used as the image border margin
        let maxoff = 0;
        const angles = new Array(nrotations);
        for (let k = 0; k < nrotations; ++k) {
          // rotation angle
          const a = rotation[k];
          // compute qcos/qsin once for this scale/angle
          const qsin = s * qsintable[a];
          const qcos = s * qcostable[a];
          // we will build an Int32Array with 4 int offsets per node:
          // [dr1, dc1, dr2, dc2] per (tree, nodeIndex)
          // number of nodes per tree = pow2tdepth (we keep full pow2tdepth entries, idx starting at 0)
          const nodesPerTree = pow2tdepth;
          const offsets = new Int32Array(ntrees * nodesPerTree * 4);
          // precompute offsets for all trees and all nodes
          for (let t = 0; t < ntrees; ++t) {
            const baseNode = t * nodesPerTree * 4;
            for (let idx = 0; idx < nodesPerTree; ++idx) {
              const n = 4 * (pow2tdepth * t + idx);
              const t0 = tcodes[n + 0];
              const t1 = tcodes[n + 1];
              const t2 = tcodes[n + 2];
              const t3 = tcodes[n + 3];
              // precompute integer offsets (these correspond to the >>16 shifts in original code)
              offsets[baseNode + idx * 4 + 0] = (qcos * t0 - qsin * t1) >> 16;
              offsets[baseNode + idx * 4 + 1] = (qsin * t0 + qcos * t1) >> 16;
              offsets[baseNode + idx * 4 + 2] = (qcos * t2 - qsin * t3) >> 16;
              offsets[baseNode + idx * 4 + 3] = (qsin * t2 + qcos * t3) >> 16;
              for (let m = 0; m < 4; ++m) {
                const off = offsets[baseNode + idx * 4 + m];
                if (off > maxoff) maxoff = off;
                else if (-off > maxoff) maxoff = -off;
              }
            }
          }
          // store the offsets for this angle
          angles[k] = offsets;
        }
        const offset = Math.max((s / 2 + 1) | 0, maxoff + 1);
        // slide the detection window over the image
        for (let r = offset; r < height - offset; r += step) {
          for (let c = offset; c < width - offset; c += step) {
            // evaluate the classifier for each rotation
            for (let k = 0; k < nrotations; ++k) {
              const a = rotation[k];
              const offsets = angles[k];
              let o = 0;
              let passed = true;
              for (let i = 0; i < ntrees; ++i) {
                let idx = 1;
                const baseNode = i * pow2tdepth * 4;
                for (let j = 0; j < tdepth; ++j) {
                  const offIndex = baseNode + idx * 4;
                  const r1 = r + offsets[offIndex + 0];
                  const c1 = c + offsets[offIndex + 1];
                  const r2 = r + offsets[offIndex + 2];
                  const c2 = c + offsets[offIndex + 3];

                  const p1 = pixels[r1 * width + c1] | 0;
                  const p2 = pixels[r2 * width + c2] | 0;
                  idx = 2 * idx + (p1 <= p2 ? 1 : 0);
                }
                o += tpreds[pow2tdepth * (i - 1) + idx];
                if (o <= thresh[i]) {
                  passed = false;
                  break;
                }
              }
              // check the detection score (thresholds can be negative,
              // so a rejected window is tracked by a flag, not by o)
              if (passed) {
                const q = o - thresh[ntrees - 1];
                if (q > 0) {
                  detections.push([r, c, s, q, a]);
                }
              }
            }
          }
        }
        s = (s / scalefactor) | 0;
      }
      return detections;
    }

    return runCascade;
  }

  /**
   * Calculates the overlap ratio of two detections: the intersection area
   * divided by the area of the smaller detection (not IoU), so a small
   * detection fully inside a larger one has an overlap of 1.
   *
   * @param {number[]} det1 First detection.
   * @param {number[]} det2 Second detection.
   * @returns {number} Overlap ratio in [0, 1].
   */
  function calcOverlap(det1, det2) {
    // unpack the position and size of each detection
    const [r1, c1, s1] = det1;
    const [r2, c2, s2] = det2;
    // calculate detection overlap in each dimension
    const or = Math.max(
      0,
      Math.min(r1 + s1 / 2, r2 + s2 / 2) - Math.max(r1 - s1 / 2, r2 - s2 / 2),
    );
    const oc = Math.max(
      0,
      Math.min(c1 + s1 / 2, c2 + s2 / 2) - Math.max(c1 - s1 / 2, c2 - s2 / 2),
    );
    // minimum size
    const ms = Math.min(s1, s2);
    // calculate and return overlap
    return (or * oc) / (ms * ms);
  }

  /**
   * Clusters overlapping detections using non-maximum suppression.
   *
   * @param {number[][]} dets Array of detections.
   * @param {number} threshold Overlap threshold.
   * @returns {{r: number, c: number, s: number, q: number, a: number}[]} Clustered detections:
   *   r, c, s are averaged over the cluster, q is the sum of its members' scores,
   *   a is the angle of the best-scoring member.
   */
  function clusterDetections(dets, threshold) {
    // sort detections by their quality
    dets.sort((a, b) => b[3] - a[3]);
    // do clustering through non-maximum suppression
    const assignments = new Uint8Array(dets.length);
    const clusters = [];
    for (let i = 0; i < dets.length; i++) {
      if (assignments[i]) continue;
      // now we make a cluster out of it and see whether some other detections belong to it
      let r = dets[i][0];
      let c = dets[i][1];
      let s = dets[i][2];
      let q = dets[i][3];
      const a = dets[i][4];
      let n = 1;
      for (let j = i + 1; j < dets.length; j++) {
        if (assignments[j]) continue;
        // check overlap with other
        if (calcOverlap(dets[i], dets[j]) > threshold) {
          assignments[j] = 1;
          r += dets[j][0];
          c += dets[j][1];
          s += dets[j][2];
          q += dets[j][3];
          n++;
        }
      }
      // make a cluster representative
      clusters.push({
        r: (r / n) | 0,
        c: (c / n) | 0,
        s: (s / n) | 0,
        q,
        a,
      });
    }
    return clusters;
  }

  /**
   * Returns a function to update and merge detections from multiple frames.
   *
   * @param {number} capacity Number of frames to keep in memory.
   * @returns {function} Memory updater function.
   */
  function getMemoryUpdater(capacity) {
    // initialize a circular buffer with `capacity` slots
    let n = 0;
    const memory = [];
    for (let i = 0; i < capacity; ++i) {
      memory.push([]);
    }
    // build a function that:
    // (1) inserts the current frame's detections into the buffer;
    // (2) merges all detections from the last `capacity` frames and returns them
    function updateMemory(dets) {
      memory[n] = dets;
      n = (n + 1) % memory.length;
      dets = [];
      for (let i = 0; i < memory.length; ++i) {
        dets = dets.concat(memory[i]);
      }
      return dets;
    }
    return updateMemory;
  }

  /**
   * Converts RGBA image data to grayscale luminance values.
   * Uses REC/BT.709 weights for human visual sensitivity.
   *
   * Source: adapted from tracking.js — https://github.com/eduardolundgren/tracking.js
   *
   * @param {Uint8Array|Uint8ClampedArray|Array} pixels RGBA pixel array.
   * @returns {Uint8Array} Grayscale pixel array, one value per pixel.
   */
  function grayscale(pixels) {
    const len = pixels.length >> 2;
    const gray = new Uint8Array(len);
    // copy array-likes and views with an offset into a fresh buffer
    const bytes =
      pixels.buffer && pixels.byteOffset === 0
        ? pixels
        : new Uint8Array(pixels);
    const data32 = new Uint32Array(bytes.buffer, 0, len);
    const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;

    for (let i = 0; i < len; ++i) {
      // whole pixel: 0xAABBGGRR on little-endian, 0xRRGGBBAA on big-endian
      const c = data32[i];
      const red = littleEndian ? c & 0xff : c >>> 24;
      const green = littleEndian ? (c >>> 8) & 0xff : (c >>> 16) & 0xff;
      const blue = littleEndian ? (c >>> 16) & 0xff : (c >>> 8) & 0xff;
      // REC/BT.709 luma weights [0.2126, 0.7152, 0.0722] scaled by 2^16
      gray[i] = (red * 13933 + green * 46871 + blue * 4732) >>> 16;
    }

    return gray;
  }

  return detect;
}

/**
 * Creates a detector function using a Web Worker for asynchronous face detection.
 *
 * @param {ArrayBuffer|ArrayLike<number>} cascade Classification cascade data.
 * @param {Object} [options] Algorithm options.
 * @returns {function} Asynchronous detector function with a `terminate()` method.
 */
export default function PicoFace(cascade, options = {}) {
  // validate the cascade and options synchronously, before starting the worker
  createDetector(cascade, options);
  // create worker
  const fnString = `(function(){${createDetector.toString()};var detect=${
    createDetector.name
  }([${new Int8Array(cascade).toString()}],${JSON.stringify(
    options,
  )});onmessage=function(e){var res;try{res={dets:detect(e.data)};}catch(err){res={error:String(err&&err.message||err)};}postMessage(res);};})();`;
  const workerBlob = new Blob([fnString], {
    type: "application/javascript",
  });
  const workerBlobURL = URL.createObjectURL(workerBlob);
  const worker = new Worker(workerBlobURL);
  // the worker handles messages in order, so replies match a FIFO queue
  let pending = [];
  function rejectAll(err) {
    const list = pending;
    pending = [];
    list.forEach((p) => p.reject(err));
  }
  worker.onmessage = (e) => {
    const p = pending.shift();
    if (!p) return;
    if (e.data.error) p.reject(new Error(e.data.error));
    else p.resolve(e.data.dets);
  };
  worker.onerror = (e) => {
    e.preventDefault();
    rejectAll(new Error(e.message || "Worker error"));
  };
  let terminated = false;
  // send data
  function detect(data) {
    if (terminated) {
      return Promise.reject(new Error("Detector has been terminated"));
    }
    return new Promise((resolve, reject) => {
      pending.push({ resolve, reject });
      worker.postMessage(data);
    });
  }
  // stop the worker and release its resources
  detect.terminate = function () {
    if (terminated) return;
    terminated = true;
    worker.terminate();
    URL.revokeObjectURL(workerBlobURL);
    rejectAll(new Error("Detector has been terminated"));
  };
  return detect;
}
