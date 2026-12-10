import { bestMatch, MATCH_THRESHOLD } from '/src/core/motion.mjs'
import { RollingMatcher, DEFAULT_BAND, DEFAULT_REFRACTORY_MS, DEFAULT_WINDOW_MS } from '/src/core/rolling.mjs'

export const MATCH_WINDOW_MS = 2000
export const MIN_WINDOW_MS = 1200
export const MATCH_SCORE_MIN = Number(MATCH_THRESHOLD)

// 滚动窗口匹配（主路径）：3 秒窗口按时间裁剪，模板在窗口内任意起点/终点对齐。
export const ROLLING_WINDOW_MS = DEFAULT_WINDOW_MS
export const ROLLING_MIN_SCORE = MATCH_SCORE_MIN
export const ROLLING_REFRACTORY_MS = DEFAULT_REFRACTORY_MS
export const ROLLING_BAND = DEFAULT_BAND
// 窗口帧数低于此值仍显示「采集中」，不做「无匹配」判定。
export const COLLECT_MIN_FRAMES = 15
// 命中后卡片与状态条保留显示的时长（同一次动作只触发一次，靠这段保持可见）。
export const MATCH_HOLD_MS = 1200
// 手丢失超过该时长才 reset() 缓冲并把卡片打回「无匹配」。
export const LOST_RESET_MS = 300

const IDLE = { status: 'none', template: null, score: 0 }
const COLLECTING = { status: 'collecting', template: null, score: 0 }

export function createHandTrack(handedness) {
  return {
    handedness,
    frames: [],
    times: [],
    match: null,
    rolling: new RollingMatcher({
      windowMs: ROLLING_WINDOW_MS,
      minScore: ROLLING_MIN_SCORE,
      refractoryMs: ROLLING_REFRACTORY_MS,
      band: ROLLING_BAND,
    }),
  }
}

export function pushFrame(track, feature, nowMs) {
  if (!track || !feature) return
  const times = track.times
  const now = Number(nowMs)
  const stamp = Number.isFinite(now) ? now : times.length ? times[times.length - 1] : 0
  track.frames.push(feature)
  times.push(stamp)
  const cut = stamp - MATCH_WINDOW_MS
  let drop = 0
  while (drop < times.length && times[drop] < cut) drop += 1
  if (drop > 0) {
    track.frames.splice(0, drop)
    times.splice(0, drop)
  }
  if (track.rolling) track.rolling.push(feature, stamp)
}

export function clearBuffer(track) {
  if (!track) return
  track.frames.length = 0
  track.times.length = 0
  if (track.rolling) track.rolling.reset()
}

/** 定长 2 秒整段比较（旧路径，保留给既有单测与对照）。 */
export function matchHand(track, templates) {
  if (!track) return { ...IDLE }
  const frames = track.frames
  const times = track.times
  if (frames.length < 2) return { ...COLLECTING }
  const span = times[times.length - 1] - times[0]
  if (!(span >= MIN_WINDOW_MS)) return { ...COLLECTING }
  const list = Array.isArray(templates) ? templates : []
  if (list.length === 0) return { ...IDLE }
  let result = null
  try {
    result = bestMatch(frames, list, { handedness: track.handedness })
  } catch {
    return { ...IDLE }
  }
  if (!result || !result.template) return { ...IDLE }
  const raw = Number(result.score)
  const score = Number.isFinite(raw) ? raw : 0
  const threshold = Number.isFinite(MATCH_SCORE_MIN) ? MATCH_SCORE_MIN : 0
  return { status: score >= threshold ? 'matched' : 'none', template: result.template, score }
}

/**
 * 滚动窗口 + 子序列 DTW 匹配：每帧调用一次。
 * 命中 → matched（并在 MATCH_HOLD_MS 内保持显示）；未命中且窗口帧数 < COLLECT_MIN_FRAMES → collecting；否则 none。
 */
export function matchRolling(track, templates, { tMs } = {}) {
  if (!track || !track.rolling) return { ...IDLE }
  const nowRaw = Number(tMs)
  const now = Number.isFinite(nowRaw) ? nowRaw : track.rolling.times.length ? track.rolling.times[track.rolling.times.length - 1] : 0
  const rolling = track.rolling
  let hit = null
  try {
    hit = rolling.match(Array.isArray(templates) ? templates : [], { handedness: track.handedness, tMs: now })
  } catch {
    hit = null
  }
  if (hit && hit.template) {
    const score = Number(hit.score)
    track.match = {
      status: 'matched',
      template: hit.template,
      score: Number.isFinite(score) ? score : 0,
      distance: hit.distance,
      startIndex: hit.startIndex,
      endIndex: hit.endIndex,
      matchedAt: now,
    }
    return track.match
  }
  const held = track.match
  if (held && held.status === 'matched' && now - held.matchedAt < MATCH_HOLD_MS) return held
  if (rolling.size < COLLECT_MIN_FRAMES) return { ...COLLECTING }
  return { ...IDLE }
}

/** 手丢失：距最后检出 ≥ LOST_RESET_MS 才清缓冲 + 触发记录，返回是否已复位。 */
export function resetIfLost(track, nowMs) {
  if (!track) return false
  const seen = Number(track.lastSeenAt)
  const now = Number(nowMs)
  if (Number.isFinite(seen) && Number.isFinite(now) && now - seen < LOST_RESET_MS) return false
  track.match = null
  clearBuffer(track)
  return true
}
