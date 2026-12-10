// 合成手部关键点构造器：三种姿态（张开手 / 握拳 / 只伸食指），含噪声与插值工具。
// 手性由调用方单独传入，不靠坐标翻转区分。

import { LM } from '../../src/core/landmarks.mjs';

const DEG = Math.PI / 180;

const WRIST = { x: 0.5, y: 0.9, z: 0 };

// 每根手指：MCP 位置 + 三段骨长。中指 MCP 固定在 (0.5, 0.62, 0)，故 handScale = 0.28。
const FINGER_SPEC = {
  index: { mcp: { x: 0.455, y: 0.63, z: 0 }, lens: [0.095, 0.058, 0.045] },
  middle: { mcp: { x: 0.5, y: 0.62, z: 0 }, lens: [0.105, 0.062, 0.048] },
  ring: { mcp: { x: 0.545, y: 0.632, z: 0 }, lens: [0.098, 0.058, 0.044] },
  pinky: { mcp: { x: 0.588, y: 0.655, z: 0 }, lens: [0.08, 0.048, 0.038] },
};

// 四指关节折叠角（度）：伸直、握拳、半弯。
const FOLD = {
  open: [10, 6],
  half: [70, 60],
  fist: [120, 110],
};

// 拇指链：CMC 起点 + 首段方向 + 骨长 + 两个关节折叠角。
const THUMB = {
  open: {
    cmc: { x: 0.435, y: 0.855, z: 0.005 },
    dir: { x: -0.72, y: -0.694, z: 0 },
    lens: [0.055, 0.048, 0.04],
    folds: [4, 6],
  },
  fist: {
    cmc: { x: 0.43, y: 0.86, z: 0.005 },
    dir: { x: 0.3006, y: -0.9018, z: -0.3106 },
    lens: [0.075, 0.05, 0.04],
    folds: [30, 150],
  },
};

function rotX(v, deg) {
  const c = Math.cos(deg * DEG);
  const s = Math.sin(deg * DEG);
  return { x: v.x, y: v.y * c - v.z * s, z: v.y * s + v.z * c };
}

function unit(v) {
  const n = Math.hypot(v.x, v.y, v.z) || 1;
  return { x: v.x / n, y: v.y / n, z: v.z / n };
}

/** 沿 dir 走 lens[0]，之后每段前按 folds[i-1] 绕 x 轴追加折叠角。返回 lens.length+1 个点。 */
function buildChain(start, dir, lens, folds) {
  const pts = [{ ...start }];
  let cur = { ...start };
  let cum = 0;
  for (let i = 0; i < lens.length; i++) {
    if (i > 0) cum += folds[i - 1];
    const d = rotX(dir, cum);
    cur = { x: cur.x + d.x * lens[i], y: cur.y + d.y * lens[i], z: cur.z + d.z * lens[i] };
    pts.push({ ...cur });
  }
  return pts;
}

export const POSES = ['open', 'fist', 'index'];

/**
 * pose: 'open' | 'fist' | 'index'（'index' = 只伸食指，其余四指折叠）
 * 返回 21 个 {x,y,z} 点，索引与 LM 一致。
 */
export function makeHand(pose = 'open') {
  const p = String(pose).toLowerCase();
  if (!POSES.includes(p)) {
    throw new RangeError(`makeHand: 未知姿态 ${pose}`);
  }
  const fourFold = p === 'open' ? FOLD.open : FOLD.fist;
  const indexFold = p === 'index' || p === 'open' ? FOLD.open : FOLD.fist;
  const thumbSpec = p === 'open' ? THUMB.open : THUMB.fist;

  const lm = new Array(21);
  lm[LM.WRIST] = { ...WRIST };

  const thumb = buildChain(
    thumbSpec.cmc,
    unit(thumbSpec.dir),
    thumbSpec.lens,
    thumbSpec.folds,
  );
  lm[LM.THUMB_CMC] = thumb[0];
  lm[LM.THUMB_MCP] = thumb[1];
  lm[LM.THUMB_IP] = thumb[2];
  lm[LM.THUMB_TIP] = thumb[3];

  const ids = {
    index: [LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP],
    middle: [LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_DIP, LM.MIDDLE_TIP],
    ring: [LM.RING_MCP, LM.RING_PIP, LM.RING_DIP, LM.RING_TIP],
    pinky: [LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_DIP, LM.PINKY_TIP],
  };
  for (const [finger, spec] of Object.entries(FINGER_SPEC)) {
    const folds = finger === 'index' ? indexFold : fourFold;
    const pts = buildChain(spec.mcp, { x: 0, y: -1, z: 0 }, spec.lens, folds);
    for (let i = 0; i < 4; i++) lm[ids[finger][i]] = pts[i];
  }
  return lm;
}

/** 两个姿态按 t∈[0,1] 线性混合，得到过渡帧。 */
export function lerpHand(a, b, t) {
  const k = Math.min(1, Math.max(0, t));
  return a.map((p, i) => ({
    x: p.x + (b[i].x - p.x) * k,
    y: p.y + (b[i].y - p.y) * k,
    z: p.z + (b[i].z - p.z) * k,
  }));
}

/** mulberry32：可复现随机数。 */
export function seededRng(seed = 1) {
  let s = seed >>> 0;
  return function next() {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng) {
  const u = Math.max(rng(), 1e-12);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** 给一帧关键点加高斯噪声（sigma 为原始归一化坐标尺度）。 */
export function jitterHand(lm, sigma, rng) {
  return lm.map((p) => ({
    x: p.x + gauss(rng) * sigma,
    y: p.y + gauss(rng) * sigma,
    z: p.z + gauss(rng) * sigma,
  }));
}

/** 生成从 poseA 缓慢过渡到 poseB 的 n 帧关键点序列。 */
export function makeMoveFrames(poseA, poseB, n = 24) {
  const a = makeHand(poseA);
  const b = makeHand(poseB);
  const frames = [];
  for (let i = 0; i < n; i++) {
    frames.push(lerpHand(a, b, n === 1 ? 0 : i / (n - 1)));
  }
  return frames;
}

/** 给整段关键点序列逐帧加噪。 */
export function jitterFrames(frames, sigma, rng) {
  return frames.map((lm) => jitterHand(lm, sigma, rng));
}
