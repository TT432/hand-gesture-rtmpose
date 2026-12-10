// 跟手 ROI 与多帧类别投票：ROI 外扩/夹紧、ROI→全帧坐标映射、ROI 选择、类别投票。纯逻辑、零 DOM，Node 可直接导入。

const FULL_BOX = { x: 0, y: 0, w: 1, h: 1 };
const DEFAULT_MARGIN = 0.35;
const DEFAULT_MIN_SIDE = 0.28;
const DEFAULT_MAX_SIDE = 0.9;
const DEFAULT_WINDOW = 5;
const DEFAULT_MIN_AGREE = 3;

function roi_clamp01(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  if (n < 0) return 0;
  if (n > 1) return 1;
  return n;
}

function roi_num(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

/** 全帧归一化框的可用形态，或 null（非对象 / 非有限数 / 零面积 / 全在画外）。 */
function roi_norm(box) {
  if (!box || typeof box !== 'object') return null;
  const x = Number(box.x);
  const y = Number(box.y);
  const w = Number(box.w);
  const h = Number(box.h);
  if (![x, y, w, h].every(Number.isFinite)) return null;
  if (w <= 0 || h <= 0) return null;
  const left = roi_clamp01(x);
  const top = roi_clamp01(y);
  const right = roi_clamp01(x + w);
  const bottom = roi_clamp01(y + h);
  if (right - left <= 0 || bottom - top <= 0) return null;
  return { x: left, y: top, w: right - left, h: bottom - top };
}

/** 保持中心改尺寸：尺寸夹到 [0,1]，越界时平移回界内。 */
function roi_resizeCentered(box, target) {
  const out = { x: box.x, y: box.y, w: box.w, h: box.h };
  for (const [posKey, sizeKey] of [['x', 'w'], ['y', 'h']]) {
    const size = target[sizeKey];
    if (!Number.isFinite(size)) continue;
    const center = out[posKey] + out[sizeKey] / 2;
    const bounded = roi_clamp01(size);
    let start = center - bounded / 2;
    if (start < 0) start = 0;
    if (start + bounded > 1) start = 1 - bounded;
    out[posKey] = start;
    out[sizeKey] = bounded;
  }
  return out;
}

/** 按 margin（相对框自身宽/高）四边外扩，并夹紧到 [0,1]；非法框回退整帧。 */
export function expandBox(box, margin = DEFAULT_MARGIN) {
  const base = roi_norm(box);
  if (!base) return { ...FULL_BOX };
  const m = roi_num(margin, DEFAULT_MARGIN);
  const grow = m > 0 ? m : 0;
  const dx = base.w * grow;
  const dy = base.h * grow;
  const left = roi_clamp01(base.x - dx);
  const top = roi_clamp01(base.y - dy);
  const right = roi_clamp01(base.x + base.w + dx);
  const bottom = roi_clamp01(base.y + base.h + dy);
  return { x: left, y: top, w: right - left, h: bottom - top };
}

/**
 * ROI 归一化坐标点在「以帧高为单位」的像素短边（frameAspect = 帧宽/帧高，缺省按正方形帧）。
 * 16:9 帧里归一化正方形实际偏宽，minSide/maxSide 一律按这个口径比。
 */
function roi_shortSide(box, aspect) {
  return Math.min(box.w * aspect, box.h);
}

/** 保证像素短边 ≥ minSide（ROI 被夹到画边后仍成立）。 */
function roi_growToMinSide(box, minSide, aspect) {
  let out = { x: box.x, y: box.y, w: box.w, h: box.h };
  if (out.h < minSide) out = roi_resizeCentered(out, { h: minSide });
  if (out.w * aspect < minSide) out = roi_resizeCentered(out, { w: minSide / aspect });
  return out;
}

/** 把 ROI 归一化坐标（相对裁剪框）映射回全帧归一化坐标，只处理 x/y。 */
export function mapBoxToFrame(box, roi) {
  const point = box && typeof box === 'object' ? box : {};
  const frame = roi && typeof roi === 'object' ? roi : FULL_BOX;
  const rx = roi_num(frame.x, 0);
  const ry = roi_num(frame.y, 0);
  const rw = roi_num(frame.w, 1);
  const rh = roi_num(frame.h, 1);
  const px = Number(point.x);
  const py = Number(point.y);
  return {
    x: rx + (Number.isFinite(px) ? px : 0) * rw,
    y: ry + (Number.isFinite(py) ? py : 0) * rh,
  };
}

/**
 * ROI 选择：无 lastBox / 短边过小（可信度不足）/ 短边过大（已铺满画面）一律回退整帧；
 * 否则按 expandBox 外扩并保证短边 ≥ minSide。
 */
export function chooseRoi(lastBox, options = {}) {
  const opts = options && typeof options === 'object' ? options : {};
  const minSide = roi_num(opts.minSide, DEFAULT_MIN_SIDE);
  const maxSide = roi_num(opts.maxSide, DEFAULT_MAX_SIDE);
  const aspectRaw = Number(opts.frameAspect);
  const aspect = Number.isFinite(aspectRaw) && aspectRaw > 0 ? aspectRaw : 1;
  const base = roi_norm(lastBox);
  if (!base) return { ...FULL_BOX };
  const shortSide = roi_shortSide(base, aspect);
  if (shortSide < minSide || shortSide > maxSide) return { ...FULL_BOX };
  return roi_growToMinSide(expandBox(base, DEFAULT_MARGIN), minSide, aspect);
}

/** 单个投票样本归一：name 空/非字符串 → 'None'，score 夹到 [0,1]。 */
function roi_voteEntry(item) {
  if (!item || typeof item !== 'object') return null;
  const text = typeof item.name === 'string' ? item.name.trim() : '';
  const score = Number(item.score);
  return {
    name: text || 'None',
    score: Number.isFinite(score) ? Math.min(1, Math.max(0, score)) : 0,
  };
}

/**
 * 多帧类别投票：recent 为 [{name,score}]（新→旧）。
 * 窗口内同一类别出现 ≥ minAgree 次才 certain:true；否则 certain:false 且 name 取出现次数最多者（并列取更新的）。
 * 返回 { name, score, agree, certain }，score 取胜出类别在窗口内的最高分。
 */
export function voteGesture(recent, options = {}) {
  const opts = options && typeof options === 'object' ? options : {};
  const windowRaw = Math.floor(roi_num(opts.window, DEFAULT_WINDOW));
  const windowSize = windowRaw > 0 ? windowRaw : 1;
  const minAgree = Math.ceil(roi_num(opts.minAgree, DEFAULT_MIN_AGREE));
  const list = Array.isArray(recent) ? recent.slice(0, windowSize) : [];
  const entries = [];
  for (const item of list) {
    const entry = roi_voteEntry(item);
    if (entry) entries.push(entry);
  }
  if (entries.length === 0) return { name: 'None', score: 0, agree: 0, certain: false };
  const tally = new Map();
  for (const entry of entries) {
    const known = tally.get(entry.name);
    if (known) {
      known.count += 1;
      if (entry.score > known.best) known.best = entry.score;
    } else {
      tally.set(entry.name, { count: 1, best: entry.score });
    }
  }
  // entries 是新→旧，只在严格更多时才换胜者，并列天然保留更新的那个。
  let winner = null;
  for (const entry of entries) {
    const info = tally.get(entry.name);
    if (!winner || info.count > winner.agree) {
      winner = { name: entry.name, score: info.best, agree: info.count };
    }
  }
  return { name: winner.name, score: winner.score, agree: winner.agree, certain: winner.agree >= minAgree };
}
