// 手部关键点基础换算：尺度归一、局部坐标、左右手判定。纯逻辑，无 DOM。

export const LM = {
  WRIST: 0,
  THUMB_CMC: 1,
  THUMB_MCP: 2,
  THUMB_IP: 3,
  THUMB_TIP: 4,
  INDEX_MCP: 5,
  INDEX_PIP: 6,
  INDEX_DIP: 7,
  INDEX_TIP: 8,
  MIDDLE_MCP: 9,
  MIDDLE_PIP: 10,
  MIDDLE_DIP: 11,
  MIDDLE_TIP: 12,
  RING_MCP: 13,
  RING_PIP: 14,
  RING_DIP: 15,
  RING_TIP: 16,
  PINKY_MCP: 17,
  PINKY_PIP: 18,
  PINKY_DIP: 19,
  PINKY_TIP: 20,
};

const LM_COUNT = 21;
const EPS_SCALE = 1e-6;

/** 兼容 MediaPipe 的 {x,y,z} 与三元数组 [x,y,z] 两种点形态。 */
export function lm_point(p) {
  if (Array.isArray(p)) {
    return { x: p[0], y: p[1], z: Number.isFinite(p[2]) ? p[2] : 0 };
  }
  if (!p || typeof p !== 'object') {
    throw new TypeError('lm_point: 关键点必须是 {x,y,z} 或 [x,y,z]');
  }
  return { x: p.x, y: p.y, z: Number.isFinite(p.z) ? p.z : 0 };
}

export function lm_assert(lm) {
  if (!Array.isArray(lm) || lm.length < LM_COUNT) {
    throw new TypeError(`关键点数组必须是 21 个点，收到 ${Array.isArray(lm) ? lm.length : typeof lm}`);
  }
  return lm;
}

export function lm_dist3(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/** 腕→中指 MCP 的三维距离；退化时用腕→中指指尖兜底，恒 > 0。 */
export function handScale(lm) {
  lm_assert(lm);
  const wrist = lm_point(lm[LM.WRIST]);
  const s = lm_dist3(wrist, lm_point(lm[LM.MIDDLE_MCP]));
  if (s > EPS_SCALE) return s;
  const fb = lm_dist3(wrist, lm_point(lm[LM.MIDDLE_TIP]));
  return fb > EPS_SCALE ? fb : EPS_SCALE;
}

/** 21 点 × (x,y,z)：减腕 + 除以 handScale。不平移旋转、不做镜像翻转。 */
export function toLocalCoords(lm) {
  lm_assert(lm);
  const wrist = lm_point(lm[LM.WRIST]);
  const scale = handScale(lm);
  const out = new Float32Array(LM_COUNT * 3);
  for (let i = 0; i < LM_COUNT; i++) {
    const p = lm_point(lm[i]);
    const o = i * 3;
    out[o] = (p.x - wrist.x) / scale;
    out[o + 1] = (p.y - wrist.y) / scale;
    out[o + 2] = (p.z - wrist.z) / scale;
  }
  return out;
}

/** 21 点全部 x/y/z 有限才算可用。 */
export function lm_is_usable(lm) {
  if (!Array.isArray(lm) || lm.length < LM_COUNT) return false;
  for (let i = 0; i < LM_COUNT; i++) {
    const p = lm[i];
    const x = Array.isArray(p) ? p[0] : p?.x;
    const y = Array.isArray(p) ? p[1] : p?.y;
    const z = Array.isArray(p) ? p[2] : p?.z;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return false;
  }
  return true;
}

/**
 * 几何量用哪套坐标：优先米制三维 worldLandmarks（侧视时图像投影被压扁，world 不失真），
 * 缺失或含非法值则回退归一化图像 landmarks，并用 coordSpace 标记实际来源。
 */
export function lm_pick_geometry(worldLandmarks, landmarks) {
  if (lm_is_usable(worldLandmarks)) return { landmarks: worldLandmarks, coordSpace: 'world' };
  if (lm_is_usable(landmarks)) return { landmarks, coordSpace: 'image' };
  return { landmarks: null, coordSpace: 'none' };
}

function normalizeHandednessText(value) {
  const raw = String(value ?? '').trim().toLowerCase();
  if (raw === 'left' || raw === 'l') return 'left';
  if (raw === 'right' || raw === 'r') return 'right';
  return null;
}

/**
 * MediaPipe 的 Left/Right 标签假设输入图像已镜像；原始未镜像帧必须翻转。
 */
export function resolveHandedness(mediapipeLabel, { inputMirrored = false } = {}) {
  const label = normalizeHandednessText(mediapipeLabel);
  if (!label) {
    throw new TypeError(`resolveHandedness: 无法识别的标签 ${JSON.stringify(mediapipeLabel)}`);
  }
  if (inputMirrored) return label;
  return label === 'left' ? 'right' : 'left';
}

export function handLabelZh(handedness) {
  const label = normalizeHandednessText(handedness);
  if (!label) {
    throw new TypeError(`handLabelZh: 无法识别的手性 ${JSON.stringify(handedness)}`);
  }
  return label === 'left' ? '左手' : '右手';
}
