import { createHandTracker, detectHandsImage, detectHandsVideo, logDetect, nextVideoTimestamp } from './tracking.mjs'
import { voteGesture } from './roi.mjs'
import { fingerViewsFromStates } from './fingers_view.mjs'
import { renderOverlay } from './overlay.mjs'
import { createHandCards, handKey, renderTemplateList } from './cards.mjs'
import { createHandTrack, matchRolling, pushFrame, resetIfLost } from './matcher.mjs'
import { addTemplate, loadTemplates, removeTemplate } from './store.mjs'
import { createRecorder, recorderStep } from './recorder.mjs'
import { installErrorHooks, postProbeState, reportProbe } from './probe.mjs'
import { createTemplate, frameFeature } from '/src/core/motion.mjs'
import { calibrate, computeFingerStates } from '/src/core/fingers.mjs'
import { foldFromGesture } from '/src/core/gesture_fold.mjs'

const HAND_KEYS = ['left', 'right']
const STALE_MS = 250
const MISSING_HAND_MS = 600
const MISSING_HAND_TEXT = '未检测到手：请把手掌正对镜头（侧向时无法稳定识别）'
const IMAGE_REACQUIRE_MS = 800
// 6 次/秒上限：1000/6≈166.7ms ≥ 160ms 下限，保证不会超过 6 次/秒；单次 >120ms 则自适应降到 2 次/秒。
const IMAGE_LIMIT_INTERVAL_MS = 1000 / 6
const IMAGE_SLOW_INTERVAL_MS = 1000 / 2
const IMAGE_SLOW_MS = 120
const IMAGE_DURATION_WINDOW = 5
const MIN_INFER_GAP_MS = 1000 / 30
const FPS_WINDOW_MS = 1000
const FPS_PAINT_MS = 250
const STATE_MIN_GAP_MS = 1000
// 多帧类别投票：每只手最近 5 帧、同类 ≥3 帧且胜出分类分数 ≥0.5 才走类别映射。
const VOTE_WINDOW = 5
const VOTE_MIN_AGREE = 3
const VOTE_MIN_SCORE = 0.5

const app = document.getElementById('app')
const video = document.getElementById('video')
const overlay = document.getElementById('overlay')
const statusText = document.getElementById('status-text')
const fpsEl = document.getElementById('fps')
const cardsRoot = document.getElementById('hand-cards')
const templateList = document.getElementById('template-list')

const state = {
  ready: false,
  detected: false,
  delegate: null,
  videoLandmarker: null,
  imageLandmarker: null,
  templates: loadTemplates(),
  tracks: new Map(),
  recorders: new Map(),
  prompts: new Set(),
  votes: new Map(),
  lastBox: null,
  lastHandSeenAt: 0,
  lastHandAt: 0,
}

const cards = createHandCards(cardsRoot, { onRecord: startRecording })

let timestamp = 0
let lastInferAt = 0
let lastImageAt = -Infinity
const imageDurations = []
let inferStamps = []
let fpsPaintedAt = 0
let lastStateAt = 0
let lastStateSig = ''

function setStatus(text) {
  if (statusText) statusText.textContent = text
}

function failInit(message) {
  const text = typeof message === 'string' && message ? message : '未知错误'
  app.dataset.ready = 'error'
  app.dataset.readyMsg = text
  setStatus(text)
  reportProbe({ event: 'error', message: text })
  for (const key of HAND_KEYS) {
    const card = cards.get(key)
    if (!card) continue
    card.setRecording(false)
    card.setBusy(true)
    card.setNotice(null)
    card.update({ present: false })
  }
}

function markReady() {
  if (state.ready) return
  state.ready = true
  app.dataset.ready = '1'
  setStatus('等待手势')
  reportProbe({ event: 'ready', delegate: state.delegate })
}

function cameraErrorText(error) {
  const name = String(error?.name ?? '')
  if (name === 'NotAllowedError' || name === 'SecurityError') return '未授权摄像头'
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return '未找到摄像头'
  if (name === 'NotReadableError' || name === 'TrackStartError') return '摄像头被占用'
  return '摄像头启动失败'
}

function refreshTemplates() {
  renderTemplateList(templateList, state.templates, (index) => {
    state.templates = removeTemplate(index)
    refreshTemplates()
  })
}

function ensureTrack(key, handedness) {
  let track = state.tracks.get(key)
  if (!track) {
    track = createHandTrack(handedness)
    state.tracks.set(key, track)
  }
  return track
}

function safeFeature(landmarks) {
  try {
    return frameFeature(landmarks)
  } catch {
    return null
  }
}

function syncCanvas() {
  const width = video.videoWidth
  const height = video.videoHeight
  if (!width || !height) return
  if (overlay.width !== width || overlay.height !== height) {
    overlay.width = width
    overlay.height = height
  }
}

function handScore(hand) {
  const value = Number(hand?.handednessScore)
  return Number.isFinite(value) ? value : 0
}

function matchView(match) {
  if (!match || match.status === 'collecting') {
    return { collecting: true, name: '', score: 0, matched: false }
  }
  const name = typeof match.template?.name === 'string' ? match.template.name : ''
  const score = Number(match.score)
  return {
    collecting: false,
    name,
    score: Number.isFinite(score) ? score : 0,
    matched: match.status === 'matched',
  }
}

function geometryOf(hand) {
  const world = hand?.geometryLandmarks
  if (Array.isArray(world) && world.length >= 21) return world
  return Array.isArray(hand?.landmarks) ? hand.landmarks : null
}

function roundN(value, digits) {
  const factor = 10 ** digits
  const number = Number(value)
  return Number.isFinite(number) ? Math.round(number * factor) / factor : 0
}

function round2(value) {
  return roundN(value, 2)
}

function geometricStates(geometry) {
  try {
    return computeFingerStates(geometry)
  } catch {
    return null
  }
}

/** 记一帧类别样本（新→旧、窗口 5 帧）并投票，返回 {name,score,agree,certain}。 */
function recordVote(key, name, score) {
  const sample = { name: typeof name === 'string' && name.trim() ? name.trim() : 'None', score: Number(score) }
  let history = state.votes.get(key)
  if (!history) {
    history = []
    state.votes.set(key, history)
  }
  history.unshift(sample)
  if (history.length > VOTE_WINDOW) history.length = VOTE_WINDOW
  return voteGesture(history, { window: VOTE_WINDOW, minAgree: VOTE_MIN_AGREE })
}

/**
 * 折叠判定入口：类别必须先过多帧投票（certain 且 score ≥ 0.5）才走类别映射，
 * 否则用 score=0 喂给 foldFromGesture，强制回退几何并标 certain:false（卡片显示「折叠不确定」）。
 */
function decideFold(key, geometry, hand) {
  const voted = key
    ? recordVote(key, hand?.gesture?.name, hand?.gesture?.score)
    : voteGesture([{ name: hand?.gesture?.name, score: hand?.gesture?.score }], { window: 1, minAgree: 1 })
  const states = geometricStates(geometry)
  const credible = voted.certain && voted.score >= VOTE_MIN_SCORE
  return { fold: foldFromGesture(voted.name, credible ? voted.score : 0, states), agree: voted.agree }
}

/** 遥测用的单手状态：手性 + 五指折叠签名 + curl + 类别与来源 + 最佳匹配名与分数。 */
function handSummary(key, views, match, fold) {
  const view = matchView(match)
  const curls = views.fingers.map((finger) => round2(finger.curl))
  const sig = views.fingers.map((finger) => (finger.folded ? '1' : '0')).join('')
  const name = !view.collecting && view.name ? view.name : null
  const gesture = fold && fold.gestureName ? fold.gestureName : 'None'
  return { side: key, curls, sig, gesture, src: fold?.source === 'gesture' ? 'gesture' : 'landmarks', match: name, score: view.collecting ? 0 : round2(view.score) }
}

/** 逐手应用：同一只手（手性）每帧只投票一次，重复检出复用同一份折叠判定。返回 { summary, agree }。 */
function applyHands(hands, now) {
  const seen = new Set()
  const drawList = []
  const summary = []
  const decisions = new Map()
  let agree = 0
  const ranked = (Array.isArray(hands) ? hands.slice() : []).sort((a, b) => handScore(b) - handScore(a))
  for (const hand of ranked) {
    // 骨架仍用图像坐标绘制；折叠度/特征/尺度一律用 world 坐标（缺失时回退图像坐标）。
    const geometry = geometryOf(hand)
    if (geometry) {
      try {
        calibrate(geometry)
      } catch {
        /* 标定失败不影响识别 */
      }
    }
    const key = handKey(hand?.handedness)
    let decided = key ? decisions.get(key) : null
    if (!decided) {
      decided = decideFold(key, geometry, hand)
      if (key) decisions.set(key, decided)
    }
    const { fold } = decided
    const views = fingerViewsFromStates(fold.states)
    drawList.push({ landmarks: hand?.landmarks, folded: views.fingers.map((finger) => finger.folded) })
    if (!key || seen.has(key)) continue
    seen.add(key)
    if (decided.agree > agree) agree = decided.agree
    const track = ensureTrack(key, hand.handedness)
    track.handedness = hand.handedness
    track.coordSpace = hand.coordSpace
    track.lastSeenAt = now
    track.lastLandmarks = geometry
    pushFrame(track, safeFeature(geometry), now)
    track.match = matchRolling(track, state.templates, { tMs: now })
    const card = cards.get(key)
    if (card) {
      card.update({
        present: true,
        fingers: views.fingers,
        folded: views.folded,
        match: matchView(track.match),
        certain: fold.certain,
        gestureName: fold.gestureName,
      })
    }
    summary.push(handSummary(key, views, track.match, fold))
  }
  renderOverlay(overlay, drawList)
  for (const key of HAND_KEYS) {
    if (seen.has(key)) continue
    // 手丢失 → 投票历史必须清空，重新出现时从零累计。
    state.votes.delete(key)
    const track = state.tracks.get(key)
    // 缓冲与触发记录在手丢失满 LOST_RESET_MS（300ms）后才复位，抖动掉帧不打断采样窗。
    if (track && resetIfLost(track, now)) delete track.lastLandmarks
    const card = cards.get(key)
    if (card) card.update({ present: false })
  }
  summary.sort((a, b) => (a.side < b.side ? -1 : a.side > b.side ? 1 : 0))
  return { summary, agree }
}

function finishRecording(key, recorder) {
  state.recorders.delete(key)
  const card = cards.get(key)
  if (!card) return
  card.setRecording(false)
  state.prompts.add(key)
  const defaultName = `动作 ${state.templates.length + 1}`
  card.setNotice('采样完成，请输入名称')
  card.promptName(defaultName).then((name) => {
    state.prompts.delete(key)
    card.setBusy(false)
    if (!name) {
      card.setNotice(null)
      return
    }
    if (!recorder.frames.length) {
      card.setNotice('未采集到帧')
      return
    }
    let template = null
    try {
      template = createTemplate({
        name,
        handedness: recorder.handedness,
        sequence: recorder.frames.slice(),
        durationMs: recorder.durationMs,
      })
    } catch {
      reportProbe({ event: 'error', message: '模板创建失败' })
      card.setNotice('模板创建失败')
      return
    }
    state.templates = addTemplate(template)
    refreshTemplates()
    card.setNotice(null)
  })
}

function tickRecorders(now) {
  for (const [key, recorder] of Array.from(state.recorders)) {
    const track = state.tracks.get(key)
    const fresh = Boolean(track) && now - track.lastSeenAt < STALE_MS
    const step = recorderStep(recorder, now, fresh ? track.lastLandmarks : null)
    const card = cards.get(key)
    if (step.done) {
      finishRecording(key, recorder)
      continue
    }
    if (!card) continue
    if (step.phase === 'countdown') card.setNotice(`倒计时 ${step.countdown}`)
    else card.setNotice(`录制中 采样 ${step.frames} 帧`)
  }
}

function startRecording(key) {
  if (state.recorders.has(key) || state.prompts.has(key)) return
  const track = state.tracks.get(key)
  const now = performance.now()
  if (!track || now - track.lastSeenAt > STALE_MS) return
  state.recorders.set(key, createRecorder(track.handedness, now))
  const card = cards.get(key)
  if (!card) return
  card.setRecording(true)
  card.setBusy(true)
  card.setNotice('倒计时 3')
}

function updateStatus(now) {
  if (!state.ready) return
  if (now - state.lastHandSeenAt >= MISSING_HAND_MS) {
    setStatus(MISSING_HAND_TEXT)
    return
  }
  let best = null
  for (const track of state.tracks.values()) {
    const match = track.match
    if (!match || match.status !== 'matched') continue
    if (!best || match.score > best.score) best = match
  }
  const name = typeof best?.template?.name === 'string' ? best.template.name : ''
  setStatus(name ? `识别：${name}` : '等待手势')
}

/** #fps = 真实推理次数/秒（1 秒滑窗），不是渲染帧率。 */
function countInference(now) {
  inferStamps.push(now)
  const floor = now - FPS_WINDOW_MS
  let dropped = 0
  while (dropped < inferStamps.length && inferStamps[dropped] <= floor) dropped += 1
  if (dropped > 0) inferStamps = inferStamps.slice(dropped)
  if (!fpsEl) return
  if (dropped > 0 || now - fpsPaintedAt >= FPS_PAINT_MS) {
    fpsPaintedAt = now
    fpsEl.textContent = `${inferStamps.length} FPS`
  }
}

function stateHands(summary, withMatch, digits = 2) {
  return summary.map((hand) => ({
    side: hand.side,
    curls: hand.curls.map((curl) => roundN(curl, digits)),
    sig: hand.sig,
    gesture: hand.gesture,
    src: hand.src,
    match: withMatch && hand.match ? String(hand.match).slice(0, 12) : null,
    score: hand.score,
  }))
}

/** 被动遥测：状态变化或距上条 ≥1000ms 时上报一行（≤400 字节）；超限先降 curls 精度，再丢匹配名。 */
function reportHandState(now, summary) {
  const sig = JSON.stringify(summary)
  const due = now - lastStateAt >= STATE_MIN_GAP_MS
  if (sig === lastStateSig && !due) return
  lastStateSig = sig
  lastStateAt = now
  const t = Math.round(now)
  if (postProbeState(JSON.stringify({ event: 'state', t, hands: stateHands(summary, true) }))) return
  if (postProbeState(JSON.stringify({ event: 'state', t, hands: stateHands(summary, true, 1) }))) return
  postProbeState(JSON.stringify({ event: 'state', t, hands: stateHands(summary, false, 1) }))
}

function canInfer() {
  return Boolean(state.videoLandmarker) && Boolean(state.imageLandmarker) && video.readyState >= 2 && video.videoWidth > 0
}

/**
 * 重捕获限流：最近 5 次 IMAGE 检测耗时中位数 >120ms（拖不动主循环）→ 降到 2 次/秒，否则 6 次/秒。
 * IMAGE 被跳过的那次空档不空转，仍走 VIDEO 跟踪，主循环推理次数不变。
 */
function imageIntervalMs() {
  if (imageDurations.length === 0) return IMAGE_LIMIT_INTERVAL_MS
  const sorted = imageDurations.slice().sort((a, b) => a - b)
  const mid = sorted.length >> 1
  const median = sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
  return median > IMAGE_SLOW_MS ? IMAGE_SLOW_INTERVAL_MS : IMAGE_LIMIT_INTERVAL_MS
}

function recordImageMs(imgMs) {
  imageDurations.push(Number.isFinite(imgMs) ? imgMs : 0)
  if (imageDurations.length > IMAGE_DURATION_WINDOW) imageDurations.shift()
}

/** VIDEO 连续 ≥800ms 无手 → IMAGE 重捕获，间隔受 imageIntervalMs() 限流；重捕获成功后下一帧回到 VIDEO。 */
function inferOnce(now) {
  if (!canInfer()) return
  if (lastInferAt && now - lastInferAt < MIN_INFER_GAP_MS) return
  lastInferAt = now
  syncCanvas()
  const reacquiring = now - state.lastHandAt >= IMAGE_REACQUIRE_MS
  const useImage = reacquiring && now - lastImageAt >= imageIntervalMs()
  if (useImage) lastImageAt = now
  // 两阶段：ROI 优先（跟手裁剪 + 局部亮度归一），ROI 内 0 检出才回退整帧；IMAGE 重捕获同样走 ROI 优先。
  let shot = null
  try {
    if (useImage) {
      shot = detectHandsImage(state.imageLandmarker, video, state.lastBox)
      recordImageMs(shot.imgMs)
    } else {
      shot = detectHandsVideo(state.videoLandmarker, video, timestamp, state.lastBox)
      if (Number.isFinite(shot.timestamp)) timestamp = shot.timestamp
    }
  } catch (e) {
    console.error('[detect-error]', e?.message)
    lastInferAt = 0
    if (!state.detected) {
      failInit('模型加载失败')
      return
    }
    reportProbe({ event: 'error', message: '推理失败' })
    return
  }
  const hands = Array.isArray(shot?.hands) ? shot.hands : []
  state.lastBox = shot?.lastBox ?? null
  if (!state.detected) {
    state.detected = true
    state.lastHandSeenAt = now
    markReady()
  }
  if (hands.length > 0) {
    state.lastHandSeenAt = now
    state.lastHandAt = now
    // 切回 VIDEO：用严格递增时间戳重置 VIDEO 时间基，避免 IMAGE 期间时间基回退导致报错。
    if (useImage) timestamp = nextVideoTimestamp(timestamp, now)
  }
  countInference(now)
  const applied = applyHands(hands, now)
  logDetect({
    src: shot?.src,
    hands: hands.length,
    result: shot?.raw,
    roiMs: shot?.roiMs,
    luma: shot?.luma,
    imgMs: shot?.imgMs,
    roiSize: shot?.roiSize,
    fullSize: shot?.fullSize,
    agree: applied.agree,
  })
  tickRecorders(now)
  updateStatus(now)
  reportHandState(now, applied.summary)
}

/** 唯一驱动：requestAnimationFrame；节流 + 就绪判定都在 inferOnce 内。 */
function loop() {
  requestAnimationFrame(loop)
  inferOnce(performance.now())
}

/** requestVideoFrameCallback 只作补充触发，绝不作为唯一驱动。 */
function armFrameCallback() {
  if (typeof video.requestVideoFrameCallback !== 'function') return
  video.requestVideoFrameCallback(() => {
    armFrameCallback()
    inferOnce(performance.now())
  })
}

async function start() {
  if (!navigator.mediaDevices?.getUserMedia) {
    failInit('浏览器不支持摄像头')
    return
  }
  setStatus('正在请求摄像头…')
  let stream = null
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: false,
    })
  } catch (error) {
    failInit(cameraErrorText(error))
    return
  }
  video.srcObject = stream
  try {
    await video.play()
  } catch {
    failInit('摄像头启动失败')
    return
  }
  setStatus('正在加载手势模型…')
  let tracker = null
  try {
    tracker = await createHandTracker({ numHands: 2 })
  } catch {
    failInit('模型加载失败')
    return
  }
  state.videoLandmarker = tracker.videoLandmarker
  state.imageLandmarker = tracker.imageLandmarker
  state.delegate = tracker.delegate
  requestAnimationFrame(loop)
  armFrameCallback()
}

installErrorHooks(() => {
  if (app.dataset.ready === '0') failInit('初始化失败')
})

refreshTemplates()
start()
