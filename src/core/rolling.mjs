// 滚动窗口 + 子序列 DTW 匹配：环形缓冲按时间窗裁剪，模板在缓冲内以任意起点/终点对齐。纯逻辑、零 DOM。

import { dtwSubsequence, resample, MATCH_THRESHOLD } from './motion.mjs';

export const DEFAULT_WINDOW_MS = 3000;
export const DEFAULT_MIN_SCORE = MATCH_THRESHOLD;
export const DEFAULT_REFRACTORY_MS = 500;
export const DEFAULT_BAND = 0.3;
export const QUERY_FRAME_MS = 100;
export const FALLBACK_FRAME_MS = 33;

function rolling_num(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function rolling_positive(value, fallback) {
  const n = rolling_num(value, fallback);
  return n > 0 ? n : fallback;
}

/** 模板时长：模板自带 durationMs 优先，旧模板缺字段按 sequence.length * 33 估算。 */
export function templateDurationMs(template) {
  const declared = Number(template?.durationMs);
  if (Number.isFinite(declared) && declared > 0) return declared;
  const frames = Array.isArray(template?.sequence) ? template.sequence.length : 0;
  return frames * FALLBACK_FRAME_MS;
}

/** 查询序列帧数：每帧代表 QUERY_FRAME_MS（100ms），至少 2 帧（resample 下限）。 */
export function templateQueryLen(template) {
  const want = Math.round(templateDurationMs(template) / QUERY_FRAME_MS);
  return want >= 2 ? want : 2;
}

function templateKey(template, index) {
  const id = template?.id;
  if (typeof id === 'string' && id) return id;
  const name = template?.name;
  if (typeof name === 'string' && name) return `name:${name}`;
  return `index:${index}`;
}

export class RollingMatcher {
  constructor({ windowMs = DEFAULT_WINDOW_MS, minScore = DEFAULT_MIN_SCORE, refractoryMs = DEFAULT_REFRACTORY_MS, band = DEFAULT_BAND } = {}) {
    this.windowMs = rolling_positive(windowMs, DEFAULT_WINDOW_MS);
    this.minScore = rolling_num(minScore, DEFAULT_MIN_SCORE);
    this.refractoryMs = Math.max(0, rolling_num(refractoryMs, DEFAULT_REFRACTORY_MS));
    this.band = Math.max(0, rolling_num(band, DEFAULT_BAND));
    this.frames = [];
    this.times = [];
    this.lastTriggerAt = new Map();
  }

  /** 当前窗口帧数（调用方据此区分「采集中」与「无匹配」）。 */
  get size() {
    return this.frames.length;
  }

  /** 压入一帧并丢弃早于 tMs - windowMs 的帧；返回窗口帧数。 */
  push(feature, tMs) {
    if (!feature) return this.frames.length;
    const stampRaw = Number(tMs);
    const stamp = Number.isFinite(stampRaw) ? stampRaw : this.times.length ? this.times[this.times.length - 1] : 0;
    this.frames.push(feature);
    this.times.push(stamp);
    this.trim(stamp);
    return this.frames.length;
  }

  /** 按时间窗裁剪缓冲（只丢旧帧，不动触发记录）。 */
  trim(nowMs) {
    const now = rolling_num(nowMs, this.times.length ? this.times[this.times.length - 1] : 0);
    const cut = now - this.windowMs;
    let drop = 0;
    while (drop < this.times.length && this.times[drop] < cut) drop += 1;
    if (drop > 0) {
      this.frames.splice(0, drop);
      this.times.splice(0, drop);
    }
    return this.frames.length;
  }

  /**
   * 只在 handedness 相同的模板里比，取分最高者。
   * 命中需 score ≥ minScore 且距同一模板上次触发 ≥ refractoryMs，否则返回 null（同一次动作不连续刷屏）。
   */
  match(templates, { handedness, tMs } = {}) {
    const now = rolling_num(tMs, this.times.length ? this.times[this.times.length - 1] : 0);
    this.trim(now);
    if (handedness !== 'left' && handedness !== 'right') return null;
    if (!Array.isArray(templates) || templates.length === 0) return null;
    if (this.frames.length < 2) return null;
    let best = null;
    let bestTemplate = null;
    let bestKey = '';
    templates.forEach((template, index) => {
      if (!template || template.handedness !== handedness) return;
      let query = null;
      try {
        query = resample(template.sequence, templateQueryLen(template));
      } catch {
        return;
      }
      const hit = dtwSubsequence(query, this.frames, { band: this.band });
      if (!Number.isFinite(hit.distance)) return;
      if (!best || hit.score > best.score) {
        best = hit;
        bestTemplate = template;
        bestKey = templateKey(template, index);
      }
    });
    if (!best || !(best.score >= this.minScore)) return null;
    const last = this.lastTriggerAt.has(bestKey) ? this.lastTriggerAt.get(bestKey) : -Infinity;
    if (now - last < this.refractoryMs) return null;
    this.lastTriggerAt.set(bestKey, now);
    return {
      template: bestTemplate,
      score: best.score,
      distance: best.distance,
      endIndex: best.endIndex,
      startIndex: best.startIndex,
    };
  }

  /** 清空缓冲与触发记录（手丢失时必须调用）。 */
  reset() {
    this.frames.length = 0;
    this.times.length = 0;
    this.lastTriggerAt.clear();
  }
}
