/**
 * Microscopic Blood Cell Counter & Anomaly Detector
 * Client-Side 7-Stage Computer Vision Pipeline (Web Worker + Node.js compatible)
 *
 * Faithful browser-native port of processing.py & classification.py:
 *   1. Color conversions (RGB, Gray, HSV, CIE Lab) & illumination compensation
 *   2. CLAHE contrast enhancement & Gaussian noise filtering
 *   3. Cytological thresholding (Otsu + Triangle fallback / Adaptive Gaussian) + platelet stain pathway
 *   4. Border-padded flood-fill hole filling, 3x3 morphological opening, micro-cell recovery & border exclusion
 *   5. Exact Euclidean Distance Transform, multi-scale peak NMS + saddle-valley verification, Marker-Controlled Watershed
 *   6. Moore-Neighbor contour extraction, convex hull, geometric & photometric feature extraction
 *   7. Transparent rule-based classification (Normal RBC, Abnormal RBC, WBC, Platelet) & anomaly tagging
 */

'use strict';

const CLASS_NORMAL_RBC = 'Normal RBC';
const CLASS_ABNORMAL_RBC = 'Abnormal / Irregular RBC';
const CLASS_WBC = 'WBC';
const CLASS_PLATELET = 'Platelet';
const CLASS_UNKNOWN = 'Unknown';

// Calibrated morphology & color thresholds (matching classification.py)
const THRESHOLDS = {
  PLATELET_MIN_AREA: 10,
  PLATELET_MAX_AREA: 160,
  RBC_MIN_AREA: 160,
  RBC_MAX_AREA: 4500,
  WBC_MIN_AREA: 700,
  RBC_ANOMALY_LOW_CIRCULARITY: 0.52,
  RBC_ANOMALY_HIGH_ASPECT_RATIO: 1.95,
  RBC_ANOMALY_LOW_SOLIDITY: 0.80,
  RBC_MICROCYTIC_AREA: 200,
  RBC_MACROCYTIC_AREA: 3400
};

// ---------------------------------------------------------------------------
// Color Space Helpers (exact OpenCV conventions)
// ---------------------------------------------------------------------------

function srgbToLinear(c) {
  const v = c / 255.0;
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

// Precompute sRGB -> linear LUT for speed
const SRGB_LUT = new Float32Array(256);
for (let i = 0; i < 256; i++) SRGB_LUT[i] = srgbToLinear(i);

function labF(t) {
  return t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16.0 / 116.0;
}

function rgbToLabPixel(r, g, b) {
  const rl = SRGB_LUT[r];
  const gl = SRGB_LUT[g];
  const bl = SRGB_LUT[b];

  // D65 reference white
  const x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
  const y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
  const z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;

  const fx = labF(x);
  const fy = labF(y);
  const fz = labF(z);

  const L = y > 0.008856 ? 116.0 * fy - 16.0 : 903.3 * y;
  const a = 500.0 * (fx - fy);
  const bVal = 200.0 * (fy - fz);

  // OpenCV 8-bit Lab scaling
  return [
    Math.max(0, Math.min(255, Math.round((L * 255.0) / 100.0))),
    Math.max(0, Math.min(255, Math.round(a + 128.0))),
    Math.max(0, Math.min(255, Math.round(bVal + 128.0)))
  ];
}

function computeColorChannels(rgba, width, height) {
  const n = width * height;
  const gray = new Uint8Array(n);
  const green = new Uint8Array(n);
  const hsvH = new Uint8Array(n);
  const hsvS = new Uint8Array(n);
  const hsvV = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const p = i << 2;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];

    green[i] = g;
    gray[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);

    const max = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const min = r < g ? (r < b ? r : b) : (g < b ? g : b);
    const delta = max - min;

    hsvV[i] = max;
    hsvS[i] = max === 0 ? 0 : Math.round((delta * 255) / max);

    let h = 0;
    if (delta !== 0) {
      if (max === r) {
        h = 60 * (((g - b) / delta) % 6);
      } else if (max === g) {
        h = 60 * ((b - r) / delta + 2);
      } else {
        h = 60 * ((r - g) / delta + 4);
      }
      if (h < 0) h += 360;
    }
    // OpenCV H is [0, 179]
    hsvH[i] = Math.round(h / 2) % 180;
  }

  return { gray, green, hsvH, hsvS, hsvV };
}

// ---------------------------------------------------------------------------
// Stage 1: Separable O(N) Rectangular Morphological Dilation (Monotonic Deque)
// ---------------------------------------------------------------------------

function dilateRectSeparable(src, width, height, ksize) {
  const half = ksize >> 1;
  const tmp = new Uint8Array(width * height);
  const dst = new Uint8Array(width * height);
  const deque = new Int32Array(Math.max(width, height) + ksize);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    let head = 0;
    let tail = 0;

    // Seed first half
    for (let x = 0; x <= Math.min(half, width - 1); x++) {
      const val = src[rowOff + x];
      while (tail > head && src[rowOff + deque[tail - 1]] <= val) tail--;
      deque[tail++] = x;
    }

    for (let x = 0; x < width; x++) {
      const right = x + half;
      if (right < width && x > 0) {
        const val = src[rowOff + right];
        while (tail > head && src[rowOff + deque[tail - 1]] <= val) tail--;
        deque[tail++] = right;
      }
      const left = x - half;
      while (head < tail && deque[head] < left) head++;
      tmp[rowOff + x] = src[rowOff + deque[head]];
    }
  }

  // Vertical pass
  for (let x = 0; x < width; x++) {
    let head = 0;
    let tail = 0;

    for (let y = 0; y <= Math.min(half, height - 1); y++) {
      const val = tmp[y * width + x];
      while (tail > head && tmp[deque[tail - 1] * width + x] <= val) tail--;
      deque[tail++] = y;
    }

    for (let y = 0; y < height; y++) {
      const bottom = y + half;
      if (bottom < height && y > 0) {
        const val = tmp[bottom * width + x];
        while (tail > head && tmp[deque[tail - 1] * width + x] <= val) tail--;
        deque[tail++] = bottom;
      }
      const top = y - half;
      while (head < tail && deque[head] < top) head++;
      dst[y * width + x] = tmp[deque[head] * width + x];
    }
  }

  return dst;
}

// ---------------------------------------------------------------------------
// Stage 2: CLAHE & Separable Gaussian Blur
// ---------------------------------------------------------------------------

function applyCLAHE(src, width, height, clipLimit = 2.0, tileGridSize = 8) {
  const tilesX = Math.max(1, tileGridSize);
  const tilesY = Math.max(1, tileGridSize);
  const tileW = width / tilesX;
  const tileH = height / tilesY;

  const luts = new Array(tilesX * tilesY);

  for (let ty = 0; ty < tilesY; ty++) {
    const y0 = Math.floor(ty * tileH);
    const y1 = ty === tilesY - 1 ? height : Math.floor((ty + 1) * tileH);
    for (let tx = 0; tx < tilesX; tx++) {
      const x0 = Math.floor(tx * tileW);
      const x1 = tx === tilesX - 1 ? width : Math.floor((tx + 1) * tileW);

      const hist = new Int32Array(256);
      let count = 0;
      for (let y = y0; y < y1; y++) {
        const row = y * width;
        for (let x = x0; x < x1; x++) {
          hist[src[row + x]]++;
          count++;
        }
      }

      if (count === 0) {
        const idLut = new Uint8Array(256);
        for (let i = 0; i < 256; i++) idLut[i] = i;
        luts[ty * tilesX + tx] = idLut;
        continue;
      }

      const limit = Math.max(1, Math.round((clipLimit * count) / 256));
      let clipped = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > limit) {
          clipped += hist[i] - limit;
          hist[i] = limit;
        }
      }

      const redistBatch = Math.floor(clipped / 256);
      const residual = clipped - redistBatch * 256;
      for (let i = 0; i < 256; i++) hist[i] += redistBatch;
      if (residual > 0) {
        const step = Math.max(1, Math.floor(256 / residual));
        let rem = residual;
        for (let i = 0; i < 256 && rem > 0; i += step) {
          hist[i]++;
          rem--;
        }
      }

      const lut = new Uint8Array(256);
      let sum = 0;
      const scale = 255.0 / count;
      for (let i = 0; i < 256; i++) {
        sum += hist[i];
        lut[i] = Math.min(255, Math.round(sum * scale));
      }
      luts[ty * tilesX + tx] = lut;
    }
  }

  const dst = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const tyf = (y + 0.5) / tileH - 0.5;
    let ty0 = Math.floor(tyf);
    let ty1 = ty0 + 1;
    let wy = tyf - ty0;
    if (ty0 < 0) { ty0 = 0; ty1 = 0; wy = 0; }
    else if (ty1 >= tilesY) { ty0 = tilesY - 1; ty1 = tilesY - 1; wy = 0; }

    const row = y * width;
    for (let x = 0; x < width; x++) {
      const txf = (x + 0.5) / tileW - 0.5;
      let tx0 = Math.floor(txf);
      let tx1 = tx0 + 1;
      let wx = txf - tx0;
      if (tx0 < 0) { tx0 = 0; tx1 = 0; wx = 0; }
      else if (tx1 >= tilesX) { tx0 = tilesX - 1; tx1 = tilesX - 1; wx = 0; }

      const v = src[row + x];
      const top = luts[ty0 * tilesX + tx0][v] * (1 - wx) + luts[ty0 * tilesX + tx1][v] * wx;
      const bot = luts[ty1 * tilesX + tx0][v] * (1 - wx) + luts[ty1 * tilesX + tx1][v] * wx;
      dst[row + x] = Math.round(top * (1 - wy) + bot * wy);
    }
  }

  return dst;
}

function makeGaussianKernel(ksize) {
  const k = ksize % 2 === 1 ? ksize : ksize + 1;
  const half = k >> 1;
  const sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8;
  const kernel = new Float32Array(k);
  let sum = 0;
  for (let i = -half; i <= half; i++) {
    const val = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + half] = val;
    sum += val;
  }
  for (let i = 0; i < k; i++) kernel[i] /= sum;
  return kernel;
}

function gaussianBlur(src, width, height, ksize) {
  const kernel = makeGaussianKernel(Math.max(3, ksize));
  const half = kernel.length >> 1;
  const tmp = new Float32Array(width * height);
  const dst = new Uint8Array(width * height);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let i = -half; i <= half; i++) {
        const xx = x + i < 0 ? 0 : (x + i >= width ? width - 1 : x + i);
        acc += src[row + xx] * kernel[i + half];
      }
      tmp[row + x] = acc;
    }
  }

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let i = -half; i <= half; i++) {
        const yy = y + i < 0 ? 0 : (y + i >= height ? height - 1 : y + i);
        acc += tmp[yy * width + x] * kernel[i + half];
      }
      dst[row + x] = Math.max(0, Math.min(255, Math.round(acc)));
    }
  }

  return dst;
}

// ---------------------------------------------------------------------------
// Stage 3: Otsu, Triangle & Adaptive Thresholding
// ---------------------------------------------------------------------------

function computeHistogram(src) {
  const hist = new Int32Array(256);
  for (let i = 0; i < src.length; i++) hist[src[i]]++;
  return hist;
}

function computeOtsuThreshold(hist, total) {
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];

  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let bestT = 0;

  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const betweenVar = wB * wF * (mB - mF) * (mB - mF);
    if (betweenVar > maxVar) {
      maxVar = betweenVar;
      bestT = t;
    }
  }
  return bestT;
}

function computeTriangleThreshold(hist) {
  let left = 0;
  while (left < 255 && hist[left] === 0) left++;
  let right = 255;
  while (right > 0 && hist[right] === 0) right--;

  let maxH = -1;
  let maxIdx = 0;
  for (let i = left; i <= right; i++) {
    if (hist[i] > maxH) {
      maxH = hist[i];
      maxIdx = i;
    }
  }

  let flipped = false;
  let h = hist;
  let peak = maxIdx;
  let end = right;

  if (maxIdx - left > right - maxIdx) {
    flipped = true;
    h = new Int32Array(256);
    for (let i = 0; i < 256; i++) h[i] = hist[255 - i];
    peak = 255 - maxIdx;
    end = 255 - left;
  }

  if (end <= peak) return flipped ? 255 - peak : peak;

  const nx = h[peak];
  const ny = peak - end;
  let maxDist = -1;
  let split = peak;

  for (let i = peak + 1; i <= end; i++) {
    const d = nx * (i - peak) + ny * (h[i] - h[peak]);
    if (d > maxDist) {
      maxDist = d;
      split = i;
    }
  }

  split--;
  return flipped ? 255 - split : split;
}

function adaptiveThresholdGaussian(src, width, height, blockSize = 31, C = -3) {
  const blurred = gaussianBlur(src, width, height, blockSize);
  const dst = new Uint8Array(width * height);
  for (let i = 0; i < src.length; i++) {
    dst[i] = src[i] > blurred[i] - C ? 255 : 0;
  }
  return dst;
}

// ---------------------------------------------------------------------------
// Stage 4: Flood-Fill Hole Filling, 3x3 Cross Morphology & Connected Components
// ---------------------------------------------------------------------------

function fillHolesBorderPadded(binary, width, height) {
  const pw = width + 2;
  const ph = height + 2;
  const visited = new Uint8Array(pw * ph);
  const queue = new Int32Array(pw * ph);
  let head = 0;
  let tail = 0;

  visited[0] = 1;
  queue[tail++] = 0;

  while (head < tail) {
    const idx = queue[head++];
    const px = idx % pw;
    const py = (idx - px) / pw;

    const neighbors = [
      px > 0 ? idx - 1 : -1,
      px < pw - 1 ? idx + 1 : -1,
      py > 0 ? idx - pw : -1,
      py < ph - 1 ? idx + pw : -1
    ];

    for (let k = 0; k < 4; k++) {
      const nIdx = neighbors[k];
      if (nIdx < 0 || visited[nIdx]) continue;
      const nx = nIdx % pw;
      const ny = (nIdx - nx) / pw;
      let isBg = true;
      if (nx >= 1 && nx <= width && ny >= 1 && ny <= height) {
        isBg = binary[(ny - 1) * width + (nx - 1)] === 0;
      }
      if (isBg) {
        visited[nIdx] = 1;
        queue[tail++] = nIdx;
      }
    }
  }

  const filled = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const pRow = (y + 1) * pw + 1;
    const row = y * width;
    for (let x = 0; x < width; x++) {
      filled[row + x] = visited[pRow + x] ? 0 : 255;
    }
  }
  return filled;
}

function erodeCross3x3(src, width, height) {
  const dst = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const up = y > 0 ? row - width : row;
    const dn = y < height - 1 ? row + width : row;
    for (let x = 0; x < width; x++) {
      const lt = x > 0 ? x - 1 : x;
      const rt = x < width - 1 ? x + 1 : x;
      if (
        src[row + x] &&
        src[row + lt] &&
        src[row + rt] &&
        src[up + x] &&
        src[dn + x]
      ) {
        dst[row + x] = 255;
      }
    }
  }
  return dst;
}

function dilateCross3x3(src, width, height) {
  const dst = new Uint8Array(width * height);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    const up = y > 0 ? row - width : row;
    const dn = y < height - 1 ? row + width : row;
    for (let x = 0; x < width; x++) {
      const lt = x > 0 ? x - 1 : x;
      const rt = x < width - 1 ? x + 1 : x;
      if (
        src[row + x] ||
        src[row + lt] ||
        src[row + rt] ||
        src[up + x] ||
        src[dn + x]
      ) {
        dst[row + x] = 255;
      }
    }
  }
  return dst;
}

function connectedComponentsWithStats(binary, width, height) {
  const n = width * height;
  const labels = new Int32Array(n);
  const queue = new Int32Array(n);
  const stats = [{ area: 0, minX: 0, minY: 0, maxX: 0, maxY: 0 }]; // index 0 = background
  let labelCount = 0;

  for (let i = 0; i < n; i++) {
    if (binary[i] === 0 || labels[i] !== 0) continue;
    labelCount++;
    let head = 0;
    let tail = 0;
    labels[i] = labelCount;
    queue[tail++] = i;

    let minX = i % width;
    let maxX = minX;
    let minY = (i - minX) / width;
    let maxY = minY;
    let area = 0;

    while (head < tail) {
      const idx = queue[head++];
      area++;
      const x = idx % width;
      const y = (idx - x) / width;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      // 8-connectivity (matches OpenCV connectedComponentsWithStats default)
      for (let dy = -1; dy <= 1; dy++) {
        const ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        const nRow = ny * width;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          const nIdx = nRow + nx;
          if (binary[nIdx] !== 0 && labels[nIdx] === 0) {
            labels[nIdx] = labelCount;
            queue[tail++] = nIdx;
          }
        }
      }
    }

    stats.push({ area, minX, minY, maxX, maxY });
  }

  return { count: labelCount + 1, labels, stats };
}

// ---------------------------------------------------------------------------
// Stage 5: Exact Euclidean Distance Transform (Felzenszwalb & Huttenlocher)
// ---------------------------------------------------------------------------

function distanceTransformL2(binary, width, height) {
  const INF = 1e12;
  const n = width * height;
  const f = new Float64Array(n);
  for (let i = 0; i < n; i++) f[i] = binary[i] === 0 ? 0 : INF;

  const maxDim = Math.max(width, height);
  const v = new Int32Array(maxDim);
  const z = new Float64Array(maxDim + 1);
  const d = new Float64Array(maxDim);

  function dt1d(line, len) {
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < len; q++) {
      let s = ((line[q] + q * q) - (line[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        s = ((line[q] + q * q) - (line[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < len; q++) {
      while (z[k + 1] < q) k++;
      const diff = q - v[k];
      d[q] = diff * diff + line[v[k]];
    }
  }

  const colBuf = new Float64Array(height);
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) colBuf[y] = f[y * width + x];
    dt1d(colBuf, height);
    for (let y = 0; y < height; y++) f[y * width + x] = d[y];
  }

  const rowBuf = new Float64Array(width);
  const out = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) rowBuf[x] = f[row + x];
    dt1d(rowBuf, width);
    for (let x = 0; x < width; x++) out[row + x] = Math.sqrt(d[x]);
  }

  return out;
}

// ---------------------------------------------------------------------------
// Stage 5.3: Priority-Queue Marker-Controlled Watershed
// ---------------------------------------------------------------------------

function runWatershed(morphClean, distTransform, sureFg, width, height) {
  const n = width * height;
  const fgCC = connectedComponentsWithStats(sureFg, width, height);
  const numMarkers = fgCC.count; // background=0, seeds=1..numMarkers-1
  const markers = new Int32Array(n);

  // Max distance for integer bucket priority queue (higher distance flooded first)
  let maxDist = 0;
  for (let i = 0; i < n; i++) {
    if (distTransform[i] > maxDist) maxDist = distTransform[i];
  }
  const numBuckets = Math.max(2, Math.ceil(maxDist * 4) + 2);
  const buckets = new Array(numBuckets);
  for (let b = 0; b < numBuckets; b++) buckets[b] = [];

  const queued = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    if (morphClean[i] === 0) {
      markers[i] = 1; // background glass
    } else if (fgCC.labels[i] > 0) {
      markers[i] = fgCC.labels[i] + 1; // 2..numMarkers
    } else {
      markers[i] = 0; // unknown cell interior to flood
    }
  }

  // Enqueue unknown pixels adjacent to any seed marker
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      if (markers[idx] < 2) continue;
      const nbs = [
        x > 0 ? idx - 1 : -1,
        x < width - 1 ? idx + 1 : -1,
        y > 0 ? idx - width : -1,
        y < height - 1 ? idx + width : -1
      ];
      for (let k = 0; k < 4; k++) {
        const nb = nbs[k];
        if (nb >= 0 && markers[nb] === 0 && !queued[nb]) {
          queued[nb] = 1;
          const b = Math.min(numBuckets - 1, Math.max(0, Math.round(distTransform[nb] * 4)));
          buckets[b].push(nb);
        }
      }
    }
  }

  // Flood from highest distance bucket downward
  let topBucket = numBuckets - 1;
  while (topBucket >= 0) {
    const bucket = buckets[topBucket];
    if (bucket.length === 0) {
      topBucket--;
      continue;
    }
    const idx = bucket.pop();
    if (markers[idx] !== 0) continue;

    const x = idx % width;
    const y = (idx - x) / width;
    const nbs = [
      x > 0 ? idx - 1 : -1,
      x < width - 1 ? idx + 1 : -1,
      y > 0 ? idx - width : -1,
      y < height - 1 ? idx + width : -1
    ];

    let assigned = 0;
    let isDam = false;
    for (let k = 0; k < 4; k++) {
      const nb = nbs[k];
      if (nb < 0) continue;
      const ml = markers[nb];
      if (ml >= 2) {
        if (assigned === 0) assigned = ml;
        else if (assigned !== ml) {
          isDam = true;
          break;
        }
      }
    }

    if (isDam) {
      markers[idx] = -1; // watershed dam line
    } else if (assigned >= 2) {
      markers[idx] = assigned;
      for (let k = 0; k < 4; k++) {
        const nb = nbs[k];
        if (nb >= 0 && markers[nb] === 0 && !queued[nb]) {
          queued[nb] = 1;
          const b = Math.min(numBuckets - 1, Math.max(0, Math.round(distTransform[nb] * 4)));
          buckets[b].push(nb);
          if (b > topBucket) topBucket = b;
        }
      }
    }
  }

  return { numMarkers, markers };
}

// ---------------------------------------------------------------------------
// Stage 6: Contour Tracing (Moore-Neighbor), Convex Hull & Geometry
// ---------------------------------------------------------------------------

// Clockwise 8-neighbor offsets starting from North
const DX8 = [0, 1, 1, 1, 0, -1, -1, -1];
const DY8 = [-1, -1, 0, 1, 1, 1, 0, -1];

function traceOuterContour(localMask, lw, lh, offsetX, offsetY) {
  // Find topmost-leftmost foreground pixel
  let startX = -1;
  let startY = -1;
  outer: for (let y = 0; y < lh; y++) {
    const row = y * lw;
    for (let x = 0; x < lw; x++) {
      if (localMask[row + x]) {
        startX = x;
        startY = y;
        break outer;
      }
    }
  }
  if (startX < 0) return [];

  const contour = [[startX + offsetX, startY + offsetY]];
  let cx = startX;
  let cy = startY;
  // Came from West (dir = 6), so start clockwise search at dir 7 (NW)
  let backtrackDir = 6;
  const maxSteps = lw * lh * 4 + 16;

  for (let step = 0; step < maxSteps; step++) {
    let found = false;
    let startDir = (backtrackDir + 1) & 7;
    for (let k = 0; k < 8; k++) {
      const dir = (startDir + k) & 7;
      const nx = cx + DX8[dir];
      const ny = cy + DY8[dir];
      if (nx >= 0 && nx < lw && ny >= 0 && ny < lh && localMask[ny * lw + nx]) {
        // Opposite direction of entry is (dir + 4) & 7, previous empty neighbor was (dir + 7) & 7
        // Standard Moore-Neighbor: next backtrack is (dir + 5) & 7 (or (dir + 4) & 7 for 4-backtrack)
        backtrackDir = (dir + 5) & 7;
        cx = nx;
        cy = ny;
        found = true;
        break;
      }
    }
    if (!found) break;
    if (cx === startX && cy === startY) break;
    contour.push([cx + offsetX, cy + offsetY]);
  }

  return contour;
}

function polygonArea(pts) {
  const n = pts.length;
  if (n < 3) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % n];
    sum += x1 * y2 - x2 * y1;
  }
  return Math.abs(sum) * 0.5;
}

function polygonPerimeter(pts) {
  const n = pts.length;
  if (n < 2) return 0;
  let p = 0;
  for (let i = 0; i < n; i++) {
    const [x1, y1] = pts[i];
    const [x2, y2] = pts[(i + 1) % n];
    p += Math.hypot(x2 - x1, y2 - y1);
  }
  return p;
}

function convexHull(pts) {
  if (pts.length <= 3) return pts.slice();
  const sorted = pts.slice().sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

  const lower = [];
  for (let i = 0; i < sorted.length; i++) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], sorted[i]) <= 0) {
      lower.pop();
    }
    lower.push(sorted[i]);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], sorted[i]) <= 0) {
      upper.pop();
    }
    upper.push(sorted[i]);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

// ---------------------------------------------------------------------------
// Stage 7: Rule-Based Classification (exact port of classification.py)
// ---------------------------------------------------------------------------

function classifyCellRuleBased(f) {
  const {
    area, circularity, aspect_ratio, solidity,
    mean_s, mean_v, mean_r, mean_g, mean_b,
    min_intensity, chromatin_count
  } = f;

  // 1. WBC Detection
  const isTrueWbc =
    area >= THRESHOLDS.WBC_MIN_AREA &&
    (chromatin_count >= 20 || (min_intensity < 115 && mean_b > mean_g + 12)) &&
    (mean_b >= mean_r - 10 || mean_b > mean_g + 15);
  if (isTrueWbc) {
    return { cls: CLASS_WBC, anomaly: false, reason: '' };
  }

  // 2. Platelet Discrimination Pathway
  if (area >= THRESHOLDS.PLATELET_MIN_AREA && area < THRESHOLDS.PLATELET_MAX_AREA) {
    const isCompact = solidity >= 0.65 && aspect_ratio <= 2.6;
    const hasStain = mean_s >= 22.0 || mean_b > mean_g + 4 || (mean_v <= 210.0 && mean_s >= 18.0);
    if (isCompact && hasStain) {
      return { cls: CLASS_PLATELET, anomaly: false, reason: '' };
    }
    return { cls: CLASS_UNKNOWN, anomaly: false, reason: 'Sub-cellular debris' };
  }

  // 3. Sub-cellular noise
  if (area < THRESHOLDS.PLATELET_MIN_AREA) {
    return { cls: CLASS_UNKNOWN, anomaly: false, reason: 'Sub-cellular debris' };
  }

  // 4. Red Blood Cells (RBCs) Evaluation
  const reasons = [];
  if (circularity < THRESHOLDS.RBC_ANOMALY_LOW_CIRCULARITY) {
    reasons.push('Low circularity (crenated / notched)');
  }
  if (aspect_ratio > THRESHOLDS.RBC_ANOMALY_HIGH_ASPECT_RATIO) {
    reasons.push('High aspect ratio (elongated / sickle)');
  }
  if (solidity < THRESHOLDS.RBC_ANOMALY_LOW_SOLIDITY) {
    reasons.push('Irregular contour morphology');
  }
  if (area < THRESHOLDS.RBC_MICROCYTIC_AREA) {
    reasons.push('Unusual size (microcytic)');
  } else if (area > THRESHOLDS.RBC_MACROCYTIC_AREA) {
    reasons.push('Unusual size (macrocytic)');
  }

  if (reasons.length > 0) {
    return { cls: CLASS_ABNORMAL_RBC, anomaly: true, reason: reasons.join(', ') };
  }
  return { cls: CLASS_NORMAL_RBC, anomaly: false, reason: '' };
}

// ---------------------------------------------------------------------------
// Stage Visualization Builders (RGBA buffers for 7-stage inspector)
// ---------------------------------------------------------------------------

function grayToRgba(gray) {
  const out = new Uint8ClampedArray(gray.length * 4);
  for (let i = 0; i < gray.length; i++) {
    const v = gray[i];
    const p = i << 2;
    out[p] = v;
    out[p + 1] = v;
    out[p + 2] = v;
    out[p + 3] = 255;
  }
  return out;
}

function jetColormap(val01) {
  const v = Math.max(0, Math.min(1, val01));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

function distanceToJetRgba(dist) {
  let maxD = 0;
  for (let i = 0; i < dist.length; i++) if (dist[i] > maxD) maxD = dist[i];
  const invMax = maxD > 0 ? 1 / maxD : 0;
  const out = new Uint8ClampedArray(dist.length * 4);
  for (let i = 0; i < dist.length; i++) {
    const [r, g, b] = jetColormap(dist[i] * invMax);
    const p = i << 2;
    out[p] = r;
    out[p + 1] = g;
    out[p + 2] = b;
    out[p + 3] = 255;
  }
  return out;
}

function watershedToRgba(markers, numMarkers) {
  // Deterministic color palette matching seeded RNG
  const palette = new Uint8Array((numMarkers + 2) * 3);
  let seed = 42;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return 40 + (seed % 200);
  };
  // Background label 1 = dark slate
  palette[3] = 24; palette[4] = 36; palette[5] = 32;
  for (let m = 2; m <= numMarkers; m++) {
    palette[m * 3] = nextRand();
    palette[m * 3 + 1] = nextRand();
    palette[m * 3 + 2] = nextRand();
  }

  const out = new Uint8ClampedArray(markers.length * 4);
  for (let i = 0; i < markers.length; i++) {
    const m = markers[i];
    const p = i << 2;
    if (m === -1) {
      out[p] = 255; out[p + 1] = 255; out[p + 2] = 255; out[p + 3] = 255;
    } else if (m >= 1 && m <= numMarkers) {
      out[p] = palette[m * 3];
      out[p + 1] = palette[m * 3 + 1];
      out[p + 2] = palette[m * 3 + 2];
      out[p + 3] = 255;
    } else {
      out[p] = 16; out[p + 1] = 24; out[p + 2] = 22; out[p + 3] = 255;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Main 7-Stage Pipeline Entry Point
// ---------------------------------------------------------------------------

function runPipeline(rgba, width, height, options = {}) {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const clipLimit = options.clipLimit ?? 2.0;
  const tileGridSize = options.tileGridSize ?? 8;
  const blurKernel = options.blurKernel ?? 5;
  const thresholdMethod = (options.thresholdMethod ?? 'otsu').toLowerCase();
  const distThreshRatio = options.distThreshRatio ?? 0.52;
  const minCellArea = options.minCellArea ?? 10;
  const includeStageBuffers = options.includeStageBuffers !== false;

  const n = width * height;

  // STAGE 1: Color conversions & illumination compensation
  const { gray, green, hsvH, hsvS, hsvV } = computeColorChannels(rgba, width, height);
  const bgGlass = dilateRectSeparable(green, width, height, 41);
  const cellResponse = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const diff = bgGlass[i] - green[i];
    cellResponse[i] = diff > 0 ? diff : 0;
  }

  // STAGE 2: CLAHE & Gaussian smoothing
  const enhancedCell = applyCLAHE(cellResponse, width, height, clipLimit, tileGridSize);
  const blurred = gaussianBlur(enhancedCell, width, height, blurKernel);

  // STAGE 3: Binarization / Segmentation
  let binary;
  let usedThreshold = 0;
  if (thresholdMethod === 'adaptive') {
    binary = adaptiveThresholdGaussian(blurred, width, height, 31, -3);
  } else {
    const hist = computeHistogram(blurred);
    const otsuVal = computeOtsuThreshold(hist, n);
    const triVal = computeTriangleThreshold(hist);
    if (otsuVal > 100 && triVal > 0) {
      usedThreshold = Math.min(otsuVal, Math.max(triVal, 28));
    } else {
      usedThreshold = Math.max(otsuVal, 24);
    }
    binary = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (blurred[i] > usedThreshold || (hsvS[i] >= 30 && cellResponse[i] >= 18)) {
        binary[i] = 255;
      }
    }
  }

  // STAGE 4: Morphological cleaning, hole-filling & boundary exclusion
  const filled = fillHolesBorderPadded(binary, width, height);
  const eroded = erodeCross3x3(filled, width, height);
  const opened = dilateCross3x3(eroded, width, height);

  // Recover stained micro-cellular bodies eroded by 3x3 opening
  const diffMask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (filled[i] && !opened[i]) diffMask[i] = 255;
  }
  const diffCC = connectedComponentsWithStats(diffMask, width, height);
  const morphClean = new Uint8Array(opened);
  const recoverLabels = new Uint8Array(diffCC.count);

  for (let lbl = 1; lbl < diffCC.count; lbl++) {
    const st = diffCC.stats[lbl];
    if (st.area >= 8 && st.area < 80) {
      let satSum = 0;
      let boxCount = 0;
      for (let y = st.minY; y <= st.maxY; y++) {
        const row = y * width;
        for (let x = st.minX; x <= st.maxX; x++) {
          satSum += hsvS[row + x];
          boxCount++;
        }
      }
      if (boxCount > 0 && satSum / boxCount >= 24) {
        recoverLabels[lbl] = 1;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    const lbl = diffCC.labels[i];
    if (lbl > 0 && recoverLabels[lbl]) morphClean[i] = 255;
  }

  // 4.3 Pre-watershed boundary exclusion
  const preCC = connectedComponentsWithStats(morphClean, width, height);
  const borderLabels = new Uint8Array(preCC.count);
  let borderObjectsCount = 0;

  for (let x = 0; x < width; x++) {
    const topL = preCC.labels[x];
    if (topL > 0 && !borderLabels[topL]) { borderLabels[topL] = 1; borderObjectsCount++; }
    const botL = preCC.labels[(height - 1) * width + x];
    if (botL > 0 && !borderLabels[botL]) { borderLabels[botL] = 1; borderObjectsCount++; }
  }
  for (let y = 0; y < height; y++) {
    const leftL = preCC.labels[y * width];
    if (leftL > 0 && !borderLabels[leftL]) { borderLabels[leftL] = 1; borderObjectsCount++; }
    const rightL = preCC.labels[y * width + (width - 1)];
    if (rightL > 0 && !borderLabels[rightL]) { borderLabels[rightL] = 1; borderObjectsCount++; }
  }
  for (let i = 0; i < n; i++) {
    const lbl = preCC.labels[i];
    if (lbl > 0 && borderLabels[lbl]) morphClean[i] = 0;
  }

  // STAGE 5: Distance Transform & Multi-Scale Peak Detection
  const distTransform = distanceTransformL2(morphClean, width, height);
  const sureFg = new Uint8Array(n);
  const cc = connectedComponentsWithStats(morphClean, width, height);

  // Scale separation factor gently with distThreshRatio (default 0.52 -> 0.72)
  const sepFactor = Math.max(0.50, Math.min(0.95, 0.72 * (distThreshRatio / 0.52)));

  for (let cIdx = 1; cIdx < cc.count; cIdx++) {
    const st = cc.stats[cIdx];
    if (st.area < minCellArea) continue;

    // Find max distance inside component
    let maxD = 0;
    let maxX = st.minX;
    let maxY = st.minY;
    for (let y = st.minY; y <= st.maxY; y++) {
      const row = y * width;
      for (let x = st.minX; x <= st.maxX; x++) {
        if (cc.labels[row + x] === cIdx) {
          const dv = distTransform[row + x];
          if (dv > maxD) {
            maxD = dv;
            maxX = x;
            maxY = y;
          }
        }
      }
    }
    if (maxD <= 0) continue;

    if (st.area < 60 || maxD < 2.5) {
      sureFg[maxY * width + maxX] = 255;
      continue;
    }

    // 3x3 local maxima with dist >= 1.8
    const candPts = [];
    for (let y = st.minY; y <= st.maxY; y++) {
      const row = y * width;
      for (let x = st.minX; x <= st.maxX; x++) {
        const idx = row + x;
        if (cc.labels[idx] !== cIdx) continue;
        const dv = distTransform[idx];
        if (dv < 1.8) continue;

        let isMax = true;
        for (let dy = -1; dy <= 1 && isMax; dy++) {
          const ny = y + dy;
          if (ny < st.minY || ny > st.maxY) continue;
          const nRow = ny * width;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < st.minX || nx > st.maxX) continue;
            const nIdx = nRow + nx;
            if (cc.labels[nIdx] === cIdx && distTransform[nIdx] > dv) {
              isMax = false;
              break;
            }
          }
        }
        if (isMax) candPts.push([y, x, dv]);
      }
    }

    if (candPts.length === 0) {
      sureFg[maxY * width + maxX] = 255;
      continue;
    }

    candPts.sort((a, b) => b[2] - a[2]);
    const accepted = [];

    for (let p = 0; p < candPts.length; p++) {
      const [y1, x1, d1] = candPts[p];
      let ok = true;
      for (let a = 0; a < accepted.length; a++) {
        const [y0, x0, d0] = accepted[a];
        const distBetween = Math.hypot(x1 - x0, y1 - y0);
        const minSep = Math.max(3.5, sepFactor * (d0 + d1));
        if (distBetween < minSep) {
          ok = false;
          break;
        }

        // Saddle-valley verification
        const steps = Math.max(2, Math.ceil(distBetween));
        let minLineVal = Infinity;
        for (let s = 0; s <= steps; s++) {
          const t = s / steps;
          const sx = Math.max(0, Math.min(width - 1, Math.round(x0 + t * (x1 - x0))));
          const sy = Math.max(0, Math.min(height - 1, Math.round(y0 + t * (y1 - y0))));
          const val = cc.labels[sy * width + sx] === cIdx ? distTransform[sy * width + sx] : 0;
          if (val < minLineVal) minLineVal = val;
        }
        if (minLineVal > 0.88 * Math.min(d0, d1)) {
          ok = false;
          break;
        }
      }
      if (ok) accepted.push([y1, x1, d1]);
    }

    if (accepted.length === 0) {
      sureFg[maxY * width + maxX] = 255;
    } else {
      for (let a = 0; a < accepted.length; a++) {
        const [py, px, pd] = accepted[a];
        const rad = Math.max(1, Math.round(pd * 0.35));
        const r2 = rad * rad;
        for (let dy = -rad; dy <= rad; dy++) {
          const yy = py + dy;
          if (yy < 0 || yy >= height) continue;
          const rRow = yy * width;
          for (let dx = -rad; dx <= rad; dx++) {
            const xx = px + dx;
            if (xx < 0 || xx >= width) continue;
            if (dx * dx + dy * dy <= r2) sureFg[rRow + xx] = 255;
          }
        }
      }
    }
  }

  // 5.3 Watershed Flooding
  const { numMarkers, markers } = runWatershed(morphClean, distTransform, sureFg, width, height);

  // STAGE 6: Basin Aggregation & Feature Extraction
  // Collect bounding boxes & pixel lists per marker in a single O(N) pass
  const basinCount = new Int32Array(numMarkers + 1);
  const bMinX = new Int32Array(numMarkers + 1).fill(width);
  const bMinY = new Int32Array(numMarkers + 1).fill(height);
  const bMaxX = new Int32Array(numMarkers + 1).fill(-1);
  const bMaxY = new Int32Array(numMarkers + 1).fill(-1);

  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const m = markers[row + x];
      if (m >= 2 && m <= numMarkers) {
        basinCount[m]++;
        if (x < bMinX[m]) bMinX[m] = x;
        if (x > bMaxX[m]) bMaxX[m] = x;
        if (y < bMinY[m]) bMinY[m] = y;
        if (y > bMaxY[m]) bMaxY[m] = y;
      }
    }
  }

  const rawRecords = [];
  let cellIdCounter = 1;
  let borderRemovedCount = borderObjectsCount;

  for (let m = 2; m <= numMarkers; m++) {
    if (basinCount[m] < 8) continue;

    const x0 = bMinX[m];
    const y0 = bMinY[m];
    const lw = bMaxX[m] - x0 + 1;
    const lh = bMaxY[m] - y0 + 1;

    // Extract local basin mask
    let localMask = new Uint8Array(lw * lh);
    for (let ly = 0; ly < lh; ly++) {
      const gRow = (y0 + ly) * width + x0;
      const lRow = ly * lw;
      for (let lx = 0; lx < lw; lx++) {
        if (markers[gRow + lx] === m) localMask[lRow + lx] = 255;
      }
    }

    // Isthmus / attached satellite detachment for RBC-sized basins
    if (basinCount[m] >= 160) {
      const openedLocal = dilateCross3x3(erodeCross3x3(localMask, lw, lh), lw, lh);
      const subCC = connectedComponentsWithStats(openedLocal, lw, lh);
      if (subCC.count > 2) {
        let maxSubLbl = 1;
        let maxSubArea = 0;
        for (let s = 1; s < subCC.count; s++) {
          if (subCC.stats[s].area > maxSubArea) {
            maxSubArea = subCC.stats[s].area;
            maxSubLbl = s;
          }
        }
        let hasSatellite = false;
        for (let s = 1; s < subCC.count; s++) {
          const sa = subCC.stats[s].area;
          if (sa < 60 && sa < 0.25 * maxSubArea) {
            hasSatellite = true;
            break;
          }
        }
        if (hasSatellite) {
          const mainOnly = new Uint8Array(lw * lh);
          for (let i = 0; i < lw * lh; i++) {
            if (subCC.labels[i] === maxSubLbl) mainOnly[i] = 255;
          }
          const mainDil = dilateCross3x3(mainOnly, lw, lh);
          for (let i = 0; i < lw * lh; i++) {
            localMask[i] = mainDil[i] && localMask[i] ? 255 : 0;
          }
        }
      }
    }

    // Recompute tight bounding box & moments + photometric features inside localMask
    let minX = width, minY = height, maxX = -1, maxY = -1;
    let pixCount = 0;
    let sumX = 0, sumY = 0;
    let sumR = 0, sumG = 0, sumB = 0;
    let sumH = 0, sumS = 0, sumV = 0;
    let sumLabA = 0, sumLabB = 0;
    let minInt = 255;
    let chromatinCount = 0;

    for (let ly = 0; ly < lh; ly++) {
      const gy = y0 + ly;
      const gRow = gy * width;
      const lRow = ly * lw;
      for (let lx = 0; lx < lw; lx++) {
        if (!localMask[lRow + lx]) continue;
        const gx = x0 + lx;
        const gIdx = gRow + gx;
        const p = gIdx << 2;

        pixCount++;
        sumX += gx;
        sumY += gy;
        if (gx < minX) minX = gx;
        if (gx > maxX) maxX = gx;
        if (gy < minY) minY = gy;
        if (gy > maxY) maxY = gy;

        const r = rgba[p], g = rgba[p + 1], b = rgba[p + 2];
        sumR += r; sumG += g; sumB += b;
        sumH += hsvH[gIdx];
        sumS += hsvS[gIdx];
        sumV += hsvV[gIdx];

        const gv = gray[gIdx];
        if (gv < minInt) minInt = gv;
        if (hsvV[gIdx] < 120 && hsvS[gIdx] > 30) chromatinCount++;

        const lab = rgbToLabPixel(r, g, b);
        sumLabA += lab[1];
        sumLabB += lab[2];
      }
    }

    if (pixCount < 8) continue;

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;

    // Border exclusion
    if (minX <= 1 || minY <= 1 || maxX >= width - 2 || maxY >= height - 2) {
      borderRemovedCount++;
      continue;
    }

    // Outer contour tracing
    const contour = traceOuterContour(localMask, lw, lh, x0, y0);
    if (contour.length < 4) continue;

    // Polygon area (fallback to pixel area if degenerate)
    const polyArea = polygonArea(contour);
    const area = polyArea >= 4 ? polyArea : pixCount;
    if (area < 8) continue;

    const perimeter = polygonPerimeter(contour);
    let circularity = perimeter > 0 ? (4.0 * Math.PI * area) / (perimeter * perimeter) : 0;
    circularity = Math.min(1.0, Math.max(0.0, circularity));

    // Convex hull & solidity
    const hull = convexHull(contour);
    const hullArea = polygonArea(hull);
    let solidity = hullArea > 0 ? area / (hullArea + 1e-6) : 1.0;
    solidity = Math.min(1.0, Math.max(0.0, solidity));

    // Extent & Equivalent Diameter
    const extent = Math.min(1.0, Math.max(0.0, area / (bw * bh + 1e-6)));
    const eqDiameter = Math.sqrt((4.0 * area) / Math.PI);

    // Centroid & second-moment ellipse aspect ratio
    const cx = sumX / pixCount;
    const cy = sumY / pixCount;
    let mu20 = 0, mu02 = 0, mu11 = 0;
    for (let ly = 0; ly < lh; ly++) {
      const gy = y0 + ly;
      const lRow = ly * lw;
      for (let lx = 0; lx < lw; lx++) {
        if (!localMask[lRow + lx]) continue;
        const dx = x0 + lx - cx;
        const dy = gy - cy;
        mu20 += dx * dx;
        mu02 += dy * dy;
        mu11 += dx * dy;
      }
    }
    mu20 /= pixCount;
    mu02 /= pixCount;
    mu11 /= pixCount;
    const common = Math.sqrt(Math.max(0, (mu20 - mu02) * (mu20 - mu02) + 4 * mu11 * mu11));
    const lam1 = (mu20 + mu02 + common) * 0.5;
    const lam2 = Math.max(1e-4, (mu20 + mu02 - common) * 0.5);
    const aspectRatio = Math.max(1.0, Math.sqrt(lam1 / lam2));

    // Downsample contour slightly for compact transfer if very dense
    const step = contour.length > 90 ? 2 : 1;
    const compactContour = [];
    for (let k = 0; k < contour.length; k += step) compactContour.push(contour[k]);

    rawRecords.push({
      id: cellIdCounter++,
      x: minX,
      y: minY,
      width: bw,
      height: bh,
      cx: Math.round(cx),
      cy: Math.round(cy),
      area: Math.round(area * 100) / 100,
      perimeter: Math.round(perimeter * 100) / 100,
      circularity: Math.round(circularity * 10000) / 10000,
      aspect_ratio: Math.round(aspectRatio * 1000) / 1000,
      solidity: Math.round(solidity * 10000) / 10000,
      extent: Math.round(extent * 10000) / 10000,
      eq_diameter: Math.round(eqDiameter * 100) / 100,
      mean_r: Math.round((sumR / pixCount) * 10) / 10,
      mean_g: Math.round((sumG / pixCount) * 10) / 10,
      mean_b: Math.round((sumB / pixCount) * 10) / 10,
      mean_h: Math.round((sumH / pixCount) * 10) / 10,
      mean_s: Math.round((sumS / pixCount) * 10) / 10,
      mean_v: Math.round((sumV / pixCount) * 10) / 10,
      lab_a: Math.round((sumLabA / pixCount) * 10) / 10,
      lab_b: Math.round((sumLabB / pixCount) * 10) / 10,
      min_intensity: Math.round(minInt * 10) / 10,
      chromatin_count: chromatinCount,
      contour: compactContour
    });
  }

  // STAGE 7: Classification & Quantitative Summary
  const validCells = [];
  let debrisCount = 0;
  let normalRbc = 0;
  let abnormalRbc = 0;
  let wbcCount = 0;
  let plateletCount = 0;

  for (let i = 0; i < rawRecords.length; i++) {
    const rec = rawRecords[i];
    const { cls, anomaly, reason } = classifyCellRuleBased(rec);
    rec.class = cls;
    rec.anomaly = anomaly;
    rec.anomaly_reason = reason;
    if (cls === CLASS_UNKNOWN) {
      debrisCount++;
    } else {
      validCells.push(rec);
      if (cls === CLASS_NORMAL_RBC) normalRbc++;
      else if (cls === CLASS_ABNORMAL_RBC) abnormalRbc++;
      else if (cls === CLASS_WBC) wbcCount++;
      else if (cls === CLASS_PLATELET) plateletCount++;
    }
  }

  const totalCells = validCells.length;
  const pct = (c) => (totalCells > 0 ? Math.round((c / totalCells) * 10000) / 100 : 0);

  const summary = {
    total_cells: totalCells,
    normal_rbc_count: normalRbc,
    normal_rbc_pct: pct(normalRbc),
    abnormal_rbc_count: abnormalRbc,
    abnormal_rbc_pct: pct(abnormalRbc),
    wbc_count: wbcCount,
    wbc_pct: pct(wbcCount),
    platelet_count: plateletCount,
    platelet_pct: pct(plateletCount),
    unknown_count: debrisCount,
    unknown_pct: pct(debrisCount),
    debris_count: debrisCount,
    border_objects_removed: borderRemovedCount,
    used_threshold: usedThreshold,
    elapsed_ms: Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0)
  };

  let stages = null;
  if (includeStageBuffers) {
    stages = {
      '2_enhanced': grayToRgba(enhancedCell),
      '3_binary': grayToRgba(binary),
      '4_morph': grayToRgba(morphClean),
      '5_distance': distanceToJetRgba(distTransform),
      '6_watershed': watershedToRgba(markers, numMarkers)
    };
  }

  return { records: validCells, summary, stages, width, height };
}

// Web Worker message handler
if (typeof self !== 'undefined' && typeof self.postMessage === 'function' && typeof window === 'undefined') {
  self.onmessage = function (e) {
    const { id, rgbaBuffer, width, height, options } = e.data;
    try {
      const rgba = new Uint8ClampedArray(rgbaBuffer);
      const result = runPipeline(rgba, width, height, options);
      const transferables = [];
      const stageBuffers = {};
      if (result.stages) {
        for (const [k, arr] of Object.entries(result.stages)) {
          stageBuffers[k] = arr.buffer;
          transferables.push(arr.buffer);
        }
      }
      self.postMessage(
        {
          id,
          ok: true,
          records: result.records,
          summary: result.summary,
          stageBuffers,
          width,
          height
        },
        transferables
      );
    } catch (err) {
      self.postMessage({ id, ok: false, error: err && err.message ? err.message : String(err) });
    }
  };
}

// Node.js CommonJS export for automated parity verification
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { runPipeline, classifyCellRuleBased, THRESHOLDS };
}
