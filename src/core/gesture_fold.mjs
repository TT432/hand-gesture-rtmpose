// 折叠判定：Gesture Recognizer 7 类优先 + 几何兜底，类别外标「不确定」。纯逻辑、零 DOM，Node 可直接导入。

import { FINGERS } from './fingers.mjs';

export const GESTURE_ZH = {
  Closed_Fist: '握拳',
  Open_Palm: '张掌',
  Pointing_Up: '比 1',
  Victory: '比 V',
  Thumb_Up: '拇指竖',
  Thumb_Down: '拇指下',
  ILoveYou: '我爱你',
  None: '未知',
};

// 顺序 thumb→index→middle→ring→pinky，'1' = 伸直，与 fingers.mjs 的 fingerSignature 同口径。
export const GESTURE_EXT = {
  Closed_Fist: '00000',
  Open_Palm: '11111',
  Pointing_Up: '01000',
  Victory: '01100',
  Thumb_Up: '10000',
  Thumb_Down: '10000',
  ILoveYou: '11001',
};

export const DEFAULT_MIN_SCORE = 0.5;

/** 类别名归一：大小写不敏感；None 与未知类别一律返回 ''（即无类别映射）。 */
function gestureKeyOf(name) {
  if (typeof name !== 'string') return '';
  const text = name.trim();
  if (!text) return '';
  if (Object.prototype.hasOwnProperty.call(GESTURE_EXT, text)) return text;
  const lower = text.toLowerCase();
  for (const key of Object.keys(GESTURE_EXT)) {
    if (key.toLowerCase() === lower) return key;
  }
  return '';
}

/** 类别中文名；未收录或非字符串回落到「未知」。 */
export function gestureZh(name) {
  const key = gestureKeyOf(name);
  if (key) return GESTURE_ZH[key];
  const text = typeof name === 'string' ? name.trim() : '';
  return Object.prototype.hasOwnProperty.call(GESTURE_ZH, text) ? GESTURE_ZH[text] : GESTURE_ZH.None;
}

/** 类别 → 五指状态；curl 只取 0（伸直）或 1（折叠），不臆造中间态。无映射返回 null。 */
export function gestureFoldStates(name) {
  const key = gestureKeyOf(name);
  const code = key ? GESTURE_EXT[key] : '';
  if (!code || code.length !== FINGERS.length) return null;
  const states = {};
  FINGERS.forEach((finger, index) => {
    const folded = code[index] === '0';
    states[finger] = { folded, curl: folded ? 1 : 0 };
  });
  return states;
}

/**
 * 类别命中且 score ≥ minScore → 用类别状态且 certain:true；
 * 类别未命中 / 类别为 None / score 不够 → 原样沿用几何状态且 certain:false（UI 必须如实显示不确定）。
 * 返回值：{ states, source:'gesture'|'landmarks', gestureName, gestureScore, certain }。
 */
export function foldFromGesture(name, score, landmarkStates, options = {}) {
  const minScore = Number.isFinite(options?.minScore) ? options.minScore : DEFAULT_MIN_SCORE;
  const value = Number(score);
  const gestureScore = Number.isFinite(value) ? value : 0;
  const base = landmarkStates && typeof landmarkStates === 'object' ? landmarkStates : {};
  const key = typeof name === 'string' ? name.trim() : '';
  const byGesture = key && gestureScore >= minScore ? gestureFoldStates(key) : null;
  if (!byGesture) {
    return { states: base, source: 'landmarks', gestureName: key, gestureScore, certain: false };
  }
  return { states: byGesture, source: 'gesture', gestureName: gestureKeyOf(key), gestureScore, certain: true };
}
