// 五指折叠程度：三 cue 融合（关节外张角 / 指尖到腕距离 / 关节链长度），对遮挡鲁棒。纯逻辑，无 DOM。

import { LM, lm_point, lm_dist3, handScale, lm_assert } from './landmarks.mjs';

export const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'];

export const FINGERS_ZH = {
  thumb: '拇指',
  index: '食指',
  middle: '中指',
  ring: '无名指',
  pinky: '小指',
};

export const DEFAULT_FOLD_THRESHOLD = 0.5;

const FINGER_CHAINS = {
  index: [LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP],
  middle: [LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_DIP, LM.MIDDLE_TIP],
  ring: [LM.RING_MCP, LM.RING_PIP, LM.RING_DIP, LM.RING_TIP],
  pinky: [LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_DIP, LM.PINKY_TIP],
};

const THUMB_CHAIN = [LM.THUMB_MCP, LM.THUMB_IP, LM.THUMB_TIP];

// 伸直时的经验比值（除以手掌尺度）：指尖到腕距离 EXT，关节链总长 CHAIN。
const EXT_OPEN = { thumb: 1.15, index: 1.55, middle: 1.62, ring: 1.55, pinky: 1.32 };
const CHAIN_OPEN = { thumb: 0.78, index: 1.05, middle: 1.12, ring: 1.05, pinky: 0.92 };

const REACH_SPAN = 0.55;
const W_ANGLE = 0.45;
const W_REACH = 0.35;
const W_CHAIN = 0.2;

// 遮挡保护：链长不到伸直经验值的这个比例（且有绝对下限）即视为关键点塌缩。
const COLLAPSE_CHAIN_FRACTION = 0.35;
const COLLAPSE_MIN_RATIO = 0.25;
const COLLAPSE_CURL = 0.8;

// 会话内自适应：只在「本指伸直的连续帧」里抬高学习值，按每标定帧衰减。
const CAL_DECAY = 0.995;
const CAL_MIN_STREAK = 3;
const CAL_OPEN_CURL = 0.3;
const CAL_WEIGHT = 0.5;

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

const learned = {
  chain: { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
  reach: { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
  streak: { thumb: 0, index: 0, middle: 0, ring: 0, pinky: 0 },
};

/** 清空会话内标定（测试或重新标定时用）。 */
export function resetCalibration() {
  for (const finger of FINGERS) {
    learned.chain[finger] = 0;
    learned.reach[finger] = 0;
    learned.streak[finger] = 0;
  }
}

/** 外张角（度）：0 完全伸直，180 完全折回；是 180° 减去 b 处的内角。 */
function bendDeg(a, b, c) {
  const ax = a.x - b.x, ay = a.y - b.y, az = a.z - b.z;
  const cx = c.x - b.x, cy = c.y - b.y, cz = c.z - b.z;
  const la = Math.sqrt(ax * ax + ay * ay + az * az);
  const lc = Math.sqrt(cx * cx + cy * cy + cz * cz);
  if (!(la > 0) || !(lc > 0)) return 0;
  const cos = clamp((ax * cx + ay * cy + az * cz) / (la * lc), -1, 1);
  const inner = (Math.acos(cos) * 180) / Math.PI;
  return 180 - inner;
}

function chainOf(finger) {
  return finger === 'thumb' ? THUMB_CHAIN : FINGER_CHAINS[finger];
}

function angleCurl(pts, finger) {
  const chain = chainOf(finger);
  if (finger === 'thumb') {
    return clamp(bendDeg(pts[chain[0]], pts[chain[1]], pts[chain[2]]) / 150, 0, 1);
  }
  const [mcp, pip, dip, tip] = chain;
  const sum = bendDeg(pts[mcp], pts[pip], pts[dip]) + bendDeg(pts[pip], pts[dip], pts[tip]);
  return clamp(sum / 260, 0, 1);
}

function chainLength(pts, finger) {
  const chain = chainOf(finger);
  let sum = 0;
  for (let i = 0; i + 1 < chain.length; i += 1) sum += lm_dist3(pts[chain[i]], pts[chain[i + 1]]);
  return sum;
}

function blended(base, learnedValue) {
  return learnedValue > 0 ? base * (1 - CAL_WEIGHT) + learnedValue * CAL_WEIGHT : base;
}

function cuesOf(pts, finger, scale) {
  const chain = chainOf(finger);
  const tip = pts[chain[chain.length - 1]];
  const chainRatio = chainLength(pts, finger) / scale;
  const reachRatio = lm_dist3(tip, pts[LM.WRIST]) / scale;
  const extOpen = blended(EXT_OPEN[finger], learned.reach[finger]);
  const chainOpen = blended(CHAIN_OPEN[finger], learned.chain[finger]);
  const reachCurl = clamp((1 - clamp(reachRatio / extOpen, 0, 1)) / REACH_SPAN, 0, 1);
  const chainCurl = clamp(1 - clamp(chainRatio / chainOpen, 0, 1), 0, 1);
  return { angle: angleCurl(pts, finger), reachCurl, chainCurl, chainRatio, reachRatio };
}

function fuse(cues, finger) {
  const curl = clamp(W_ANGLE * cues.angle + W_REACH * cues.reachCurl + W_CHAIN * cues.chainCurl, 0, 1);
  const collapseLine = Math.max(COLLAPSE_MIN_RATIO, COLLAPSE_CHAIN_FRACTION * CHAIN_OPEN[finger]);
  return cues.chainRatio <= collapseLine ? Math.max(curl, COLLAPSE_CURL) : curl;
}

export function computeFingerStates(lm, opts = {}) {
  lm_assert(lm);
  const foldThreshold = Number.isFinite(opts.foldThreshold) ? opts.foldThreshold : DEFAULT_FOLD_THRESHOLD;
  const pts = lm.map(lm_point);
  const scale = handScale(lm);
  const states = {};
  for (const finger of FINGERS) {
    const curl = fuse(cuesOf(pts, finger, scale), finger);
    states[finger] = { folded: curl >= foldThreshold, curl };
  }
  return states;
}

/**
 * 会话内标定：本指连续 ≥3 帧判为伸直（curl < 0.3）时，学习「伸直时的链长/指尖到腕比值」的衰减最大值，
 * 学习值以 CAL_WEIGHT 权重并入经验表，用来适配手型与拍摄距离。折叠帧永不参与学习。
 */
export function calibrate(lm) {
  lm_assert(lm);
  const pts = lm.map(lm_point);
  const scale = handScale(lm);
  for (const finger of FINGERS) {
    const cues = cuesOf(pts, finger, scale);
    if (fuse(cues, finger) >= CAL_OPEN_CURL) {
      learned.streak[finger] = 0;
      continue;
    }
    learned.streak[finger] += 1;
    if (learned.streak[finger] < CAL_MIN_STREAK) continue;
    learned.chain[finger] = Math.max(cues.chainRatio, learned.chain[finger] * CAL_DECAY);
    learned.reach[finger] = Math.max(cues.reachRatio, learned.reach[finger] * CAL_DECAY);
  }
}

export function foldedCount(states) {
  let n = 0;
  for (const finger of FINGERS) {
    if (states && states[finger] && states[finger].folded) n += 1;
  }
  return n;
}

/** 顺序 thumb→pinky，伸直='1'，折叠='0'。 */
export function fingerSignature(states) {
  let sig = '';
  for (const finger of FINGERS) {
    const folded = !!(states && states[finger] && states[finger].folded);
    sig += folded ? '0' : '1';
  }
  return sig;
}

export function statesToVector(states) {
  const out = new Float32Array(FINGERS.length);
  for (let i = 0; i < FINGERS.length; i++) {
    const s = states && states[FINGERS[i]];
    out[i] = s && Number.isFinite(s.curl) ? s.curl : 0;
  }
  return out;
}
