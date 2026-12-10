import { frameFeature } from '/src/core/motion.mjs'

export const COUNTDOWN_MS = 3000
export const RECORD_MS = 2000
export const SAMPLE_INTERVAL_MS = 1000 / 30

export function createRecorder(handedness, now) {
  return {
    handedness,
    phase: 'countdown',
    startedAt: now,
    recordStart: 0,
    lastSampleAt: 0,
    frames: [],
    durationMs: 0,
    done: false,
  }
}

export function recorderStep(recorder, now, landmarks) {
  if (!recorder) return { phase: 'done', countdown: 0, frames: 0, done: true }
  if (recorder.done) return { phase: 'done', countdown: 0, frames: recorder.frames.length, done: true }
  if (recorder.phase === 'countdown') {
    const remain = COUNTDOWN_MS - (now - recorder.startedAt)
    if (remain > 0) {
      return { phase: 'countdown', countdown: Math.ceil(remain / 1000), frames: 0, done: false }
    }
    recorder.phase = 'record'
    recorder.recordStart = now
    recorder.lastSampleAt = now - SAMPLE_INTERVAL_MS
  }
  if (landmarks && now - recorder.lastSampleAt >= SAMPLE_INTERVAL_MS) {
    recorder.lastSampleAt = now
    try {
      recorder.frames.push(frameFeature(landmarks))
    } catch {
      /* 单帧特征失败不中断录制 */
    }
  }
  const done = now - recorder.recordStart >= RECORD_MS
  recorder.done = done
  if (done) {
    // 实际录制时长 = 末帧采样时刻 - 录制起点（空录制为 0，由模板回退估算）。
    const span = recorder.frames.length ? recorder.lastSampleAt - recorder.recordStart : 0
    recorder.durationMs = Number.isFinite(span) && span > 0 ? Math.round(span) : 0
  }
  return { phase: 'record', countdown: 0, frames: recorder.frames.length, done }
}
