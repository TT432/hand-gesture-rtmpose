// 动作录制与匹配内核：帧特征、时间归一化、DTW 距离、模板存取。纯逻辑，无 DOM。

import { toLocalCoords } from './landmarks.mjs';

export const FEATURE_DIM = 63;
export const DEFAULT_SEQUENCE_LEN = 32;
export const SCORE_K = 0.42;
export const MATCH_THRESHOLD = 0.72;

export function frameFeature(lm) {
  return toLocalCoords(lm);
}

function toFrameArray(frame) {
  const out = new Float32Array(FEATURE_DIM);
  const n = Math.min(FEATURE_DIM, frame.length);
  for (let k = 0; k < n; k++) out[k] = frame[k];
  return out;
}

/** 线性插值到 n 帧（按归一化时间轴）；长度 1 复制，长度 0 抛错。 */
export function resample(sequence, n) {
  if (!Array.isArray(sequence)) {
    throw new TypeError('resample: sequence 必须是帧数组');
  }
  const len = sequence.length;
  if (len === 0) {
    throw new RangeError('resample: 不能重采样空序列');
  }
  const want = Math.round(Number(n));
  if (!Number.isFinite(want) || want < 2) {
    throw new RangeError(`resample: n 必须是 ≥2 的整数，收到 ${n}`);
  }
  if (len === 1) {
    const frames = [];
    for (let i = 0; i < want; i++) frames.push(Float32Array.from(sequence[0]).slice(0, FEATURE_DIM));
    return frames;
  }
  const out = new Array(want);
  for (let i = 0; i < want; i++) {
    const t = (i * (len - 1)) / (want - 1);
    const i0 = Math.floor(t);
    const i1 = Math.min(i0 + 1, len - 1);
    const frac = t - i0;
    if (frac === 0 || i0 === i1) {
      out[i] = toFrameArray(sequence[i0]);
      continue;
    }
    const a = sequence[i0];
    const b = sequence[i1];
    const dim = Math.min(FEATURE_DIM, a.length, b.length);
    const frame = new Float32Array(FEATURE_DIM);
    for (let k = 0; k < dim; k++) frame[k] = a[k] + (b[k] - a[k]) * frac;
    out[i] = frame;
  }
  return out;
}

function frameCost(a, b) {
  let sum = 0;
  for (let k = 0; k < FEATURE_DIM; k++) {
    const d = a[k] - b[k];
    sum += d * d;
  }
  return Math.sqrt(sum);
}

/**
 * 等长序列的 DTW（逐帧 63 维欧氏代价），返回平均逐帧代价（总代价 / 路径长度）。
 * band 为 Sakoe-Chiba 带宽比例：|i/(L-1) - j/(L-1)| ≤ band。
 */
export function dtwDistance(a, b, { band = 0.25 } = {}) {
  if (!Array.isArray(a) || !Array.isArray(b)) {
    throw new TypeError('dtwDistance: 两段序列都必须是帧数组');
  }
  const len = a.length;
  if (len === 0 || b.length !== len) {
    throw new RangeError(`dtwDistance: 需要两段等长非空序列，收到 ${len} / ${b.length}`);
  }
  if (len === 1) return frameCost(toFrameArray(a[0]), toFrameArray(b[0]));

  const ratio = Number.isFinite(band) ? Math.max(0, band) : 0;
  const width = ratio * (len - 1) + 1e-9;
  const INF = Infinity;
  let prev = new Float64Array(len).fill(INF);
  let cur = new Float64Array(len).fill(INF);
  let prevLen = new Int32Array(len);
  let curLen = new Int32Array(len);
  const colFrames = new Array(len);
  for (let j = 0; j < len; j++) colFrames[j] = toFrameArray(b[j]);

  for (let i = 0; i < len; i++) {
    cur.fill(INF);
    curLen.fill(0);
    const rowCost = toFrameArray(a[i]);
    for (let j = 0; j < len; j++) {
      if (Math.abs(i - j) > width) continue;
      const step = frameCost(rowCost, colFrames[j]);
      if (i === 0 && j === 0) {
        cur[j] = step;
        curLen[j] = 1;
        continue;
      }
      let best = INF;
      let bestLen = 0;
      if (i > 0 && j > 0 && prev[j - 1] < best) {
        best = prev[j - 1];
        bestLen = prevLen[j - 1];
      }
      if (i > 0 && prev[j] < best) {
        best = prev[j];
        bestLen = prevLen[j];
      }
      if (j > 0 && cur[j - 1] < best) {
        best = cur[j - 1];
        bestLen = curLen[j - 1];
      }
      if (best === INF || bestLen === 0) continue;
      cur[j] = best + step;
      curLen[j] = bestLen + 1;
    }
    const swapCost = prev;
    prev = cur;
    cur = swapCost;
    const swapLen = prevLen;
    prevLen = curLen;
    curLen = swapLen;
  }

  const lastCost = prev[len - 1];
  if (!Number.isFinite(lastCost)) {
    throw new RangeError('dtwDistance: 给定 band 下没有可行对齐路径');
  }
  return lastCost / prevLen[len - 1];
}

export function sequenceDistance(seqA, seqB, { len = DEFAULT_SEQUENCE_LEN, band = 0.25 } = {}) {
  const a = resample(seqA, len);
  const b = resample(seqB, len);
  return dtwDistance(a, b, { band });
}

export function distanceToScore(d) {
  if (!Number.isFinite(d)) return 0;
  const raw = 1 - d / SCORE_K;
  return raw < 0 ? 0 : raw > 1 ? 1 : raw;
}

const SUBSEQ_MISS = { score: 0, distance: Infinity, endIndex: -1, startIndex: -1 };

function subsequenceMiss() {
  return { ...SUBSEQ_MISS };
}

/**
 * 子序列 DTW（open-begin / open-end）：查询可落在流中任意起点、结束于任意终点。
 * 单调对齐 + 零代价跳步/重复：每个查询帧只被计一次 63 维欧氏代价，
 * 因此 `distance` = 最小总代价 / query.length（每个查询帧的平均代价），`score = distanceToScore(distance)`。
 * `band` 约束相邻查询帧在流上的最大前进量 span = round((M/N)·(1+band))，防止跨度过大的退化对齐。
 * 返回 { score, distance, endIndex, startIndex }；空流 / 流不足 2 帧 / 空查询返回哨兵对象。
 */
export function dtwSubsequence(query, stream, { band = 0.3 } = {}) {
  if (!Array.isArray(query) || !Array.isArray(stream)) {
    throw new TypeError('dtwSubsequence: 两段序列都必须是帧数组');
  }
  const n = query.length;
  const m = stream.length;
  if (n === 0 || m < 2) return subsequenceMiss();

  const q = query.map(toFrameArray);
  const s = stream.map(toFrameArray);
  const ratio = Number.isFinite(band) ? Math.max(0, band) : 0;
  const span = Math.max(1, Math.round((m / n) * (1 + ratio)));

  let prevCost = new Float64Array(m);
  let prevStart = new Int32Array(m);
  for (let j = 0; j < m; j++) {
    prevCost[j] = frameCost(q[0], s[j]);
    prevStart[j] = j;
  }
  let curCost = new Float64Array(m);
  let curStart = new Int32Array(m);
  // 单调双端队列：维护 [j-span, j] 上的最小 prevCost 及其起点。
  const window = new Int32Array(m);

  for (let i = 1; i < n; i++) {
    const row = q[i];
    let head = 0;
    let tail = 0;
    for (let j = 0; j < m; j++) {
      while (tail > head && prevCost[window[tail - 1]] >= prevCost[j]) tail -= 1;
      window[tail] = j;
      tail += 1;
      const floor = j - span;
      while (head < tail && window[head] < floor) head += 1;
      const best = window[head];
      curCost[j] = prevCost[best] + frameCost(row, s[j]);
      curStart[j] = prevStart[best];
    }
    const swapCost = prevCost;
    prevCost = curCost;
    curCost = swapCost;
    const swapStart = prevStart;
    prevStart = curStart;
    curStart = swapStart;
  }

  let bestJ = -1;
  let bestCost = Infinity;
  for (let j = 0; j < m; j++) {
    if (prevCost[j] < bestCost) {
      bestCost = prevCost[j];
      bestJ = j;
    }
  }
  if (bestJ < 0 || !Number.isFinite(bestCost)) return subsequenceMiss();
  const distance = bestCost / n;
  return {
    score: distanceToScore(distance),
    distance,
    endIndex: bestJ,
    startIndex: prevStart[bestJ],
  };
}

function isLeftRight(value) {
  return value === 'left' || value === 'right';
}

function isFrame63(frame) {
  if (!Array.isArray(frame) || frame.length !== FEATURE_DIM) return false;
  for (let k = 0; k < FEATURE_DIM; k++) {
    if (!Number.isFinite(frame[k])) return false;
  }
  return true;
}

function isCleanTemplate(t) {
  return (
    !!t &&
    typeof t === 'object' &&
    typeof t.id === 'string' &&
    t.id.length > 0 &&
    typeof t.name === 'string' &&
    t.name.length > 0 &&
    isLeftRight(t.handedness) &&
    typeof t.createdAt === 'string' &&
    Array.isArray(t.sequence) &&
    t.sequence.length > 0 &&
    t.sequence.every(isFrame63)
  );
}

function randomSuffix4() {
  const n = Math.floor(Math.random() * 36 ** 4);
  return n.toString(36).padStart(4, '0');
}

/** 录制时长（毫秒）是否可用；旧模板缺该字段时由调用方按 sequence.length * 33 估算。 */
function isDurationMs(value) {
  const n = Number(value);
  return Number.isFinite(n) && n > 0;
}

export function createTemplate({ name, handedness, sequence, createdAt, durationMs } = {}) {
  if (typeof name !== 'string' || name.length === 0) {
    throw new TypeError('createTemplate: name 必须是非空字符串');
  }
  if (!isLeftRight(handedness)) {
    throw new TypeError(`createTemplate: handedness 必须是 'left' 或 'right'，收到 ${handedness}`);
  }
  if (!Array.isArray(sequence) || sequence.length === 0) {
    throw new TypeError('createTemplate: sequence 必须是非空帧数组');
  }
  const frames = sequence.map((frame, i) => {
    if (!frame || typeof frame.length !== 'number' || frame.length !== FEATURE_DIM) {
      throw new TypeError(`createTemplate: 第 ${i} 帧长度必须为 ${FEATURE_DIM}`);
    }
    const plain = Array.from(frame);
    for (let k = 0; k < FEATURE_DIM; k++) {
      if (!Number.isFinite(plain[k])) {
        throw new TypeError(`createTemplate: 第 ${i} 帧含非有限数`);
      }
    }
    return plain;
  });
  const stamp = createdAt === undefined ? new Date().toISOString() : String(createdAt);
  const template = {
    id: `tpl_${Date.now().toString(36)}_${randomSuffix4()}`,
    name,
    handedness,
    sequence: frames,
    createdAt: stamp,
  };
  if (isDurationMs(durationMs)) template.durationMs = Math.round(Number(durationMs));
  return template;
}

export function normalizeTemplates(raw) {
  if (!Array.isArray(raw)) return [];
  const out = [];
  for (const t of raw) {
    if (!isCleanTemplate(t)) continue;
    const clean = {
      id: t.id,
      name: t.name,
      handedness: t.handedness,
      sequence: t.sequence.map((frame) => Array.from(frame)),
      createdAt: t.createdAt,
    };
    if (isDurationMs(t.durationMs)) clean.durationMs = Math.round(Number(t.durationMs));
    out.push(clean);
  }
  return out;
}

/** 只在指定手性的模板里比，取最高分；无可用模板返回 null。 */
export function bestMatch(sequence, templates, { handedness, len = DEFAULT_SEQUENCE_LEN, band = 0.25 } = {}) {
  if (!Array.isArray(templates) || templates.length === 0) return null;
  if (!isLeftRight(handedness)) return null;
  let best = null;
  for (const t of templates) {
    if (!t || t.handedness !== handedness) continue;
    let distance;
    try {
      distance = sequenceDistance(sequence, t.sequence, { len, band });
    } catch {
      continue;
    }
    const score = distanceToScore(distance);
    if (!best || score > best.score) best = { template: t, score, distance };
  }
  return best;
}
