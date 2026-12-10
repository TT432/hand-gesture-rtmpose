import { FilesetResolver, GestureRecognizer } from '/vendor/vision_bundle.mjs'
import { lm_pick_geometry, resolveHandedness } from '/src/core/landmarks.mjs'
import { chooseRoi, expandBox, mapBoxToFrame } from './roi.mjs'

const WASM_DIR = '/vendor/wasm'
const MODEL_PATH = '/assets/gesture_recognizer.task'
// 两阶段：跟手 ROI 裁剪 → 局部亮度归一 → GestureRecognizer → 坐标映射回全帧。
const ROI_WIDTH = 640
const ROI_MAX_HEIGHT = 1440
// 整帧回退：与 ROI 同规格的缩放 canvas（长边 FULL_LONG_SIDE、保持比例、偶数边长），不再直接吃原始 video。
const FULL_LONG_SIDE = 960
const LUMA_SIZE = 16
const LUMA_DARK = 95
const DARK_FILTER = 'brightness(1.45) contrast(1.12)'
const BOX_MARGIN = 0.35
const MERGE_DIST = 0.06

function buildOptions(delegate, numHands, runningMode) {
  return {
    baseOptions: { modelAssetPath: MODEL_PATH, delegate },
    runningMode,
    numHands,
    minHandDetectionConfidence: 0.3,
    minHandPresenceConfidence: 0.3,
    minTrackingConfidence: 0.3,
  }
}

async function createRecognizer(vision, numHands, runningMode) {
  try {
    const recognizer = await GestureRecognizer.createFromOptions(vision, buildOptions('GPU', numHands, runningMode))
    return { recognizer, delegate: 'GPU' }
  } catch {
    const recognizer = await GestureRecognizer.createFromOptions(vision, buildOptions('CPU', numHands, runningMode))
    return { recognizer, delegate: 'CPU' }
  }
}

/**
 * 双路 GestureRecognizer（同一 gesture_recognizer.task 模型）：
 * video 走 VIDEO 持续跟踪，image 走 IMAGE 单帧重捕获（同 numHands、同三条 0.3 阈值）。
 * VIDEO 模式必须先检出掌部才能跟踪，掌部检出失败后整段永久无手；IMAGE 模式每帧重新做全图掌部检测。
 */
export async function createHandTracker({ numHands = 2 } = {}) {
  const vision = await FilesetResolver.forVisionTasks(WASM_DIR)
  const videoRoute = await createRecognizer(vision, numHands, 'VIDEO')
  const imageRoute = await createRecognizer(vision, numHands, 'IMAGE')
  return {
    videoLandmarker: videoRoute.recognizer,
    imageLandmarker: imageRoute.recognizer,
    delegate: videoRoute.delegate,
    imageDelegate: imageRoute.delegate,
  }
}

function readHandednessLists(result) {
  if (Array.isArray(result?.handedness)) return result.handedness
  if (Array.isArray(result?.handednesses)) return result.handednesses
  return []
}

const NO_GESTURE = { name: 'None', score: 0 }

/** 类别缺失/异常一律降级为 {name:'None',score:0}，不抛错。 */
export function readGesture(lists, index) {
  const categories = Array.isArray(lists?.[index]) ? lists[index] : []
  const category = categories[0] ?? {}
  const name = typeof category.categoryName === 'string' && category.categoryName ? category.categoryName : NO_GESTURE.name
  const raw = Number(category.score)
  return { name, score: Number.isFinite(raw) ? raw : 0 }
}

function nowMs() {
  return typeof performance !== 'undefined' ? performance.now() : Date.now()
}

function frameAspectOf(video) {
  const w = Number(video?.videoWidth)
  const h = Number(video?.videoHeight)
  return w > 0 && h > 0 ? w / h : 1
}

/** 全局 1 条/秒节流：每次只打一行，带 src/hands/roiMs/luma/agree（agree 由调用方投票后回填）。 */
let detectLogAt = -Infinity
let detectKeysLogged = false

export function logDetect(sample) {
  const now = nowMs()
  if (now - detectLogAt < 1000) return
  detectLogAt = now
  const result = sample?.result ?? null
  if (!detectKeysLogged) {
    detectKeysLogged = true
    console.debug('[detect] keys=', Object.keys(result ?? {}).join(','))
  }
  const count = (list) => (Array.isArray(list) ? list.length : -1)
  const roiMs = Number(sample?.roiMs ?? sample?.imgMs)
  const luma = Number(sample?.luma)
  const agree = Number(sample?.agree)
  const parts = [
    '[detect] src=' + (sample?.src ?? 'full'),
    'hands=' + (Number.isFinite(Number(sample?.hands)) ? Number(sample.hands) : count(result?.landmarks)),
    'world=' + count(result?.worldLandmarks),
    'handedness=' + count(result?.handednesses),
    'gestures=' + count(result?.gestures),
    'roiMs=' + (Number.isFinite(roiMs) ? roiMs.toFixed(1) : '-1'),
    'luma=' + (Number.isFinite(luma) ? luma.toFixed(1) : '-1'),
    'agree=' + (Number.isFinite(agree) ? agree : 0),
  ]
  if (sample?.src === 'image') {
    parts.push('imgMs=' + (Number.isFinite(Number(sample?.imgMs)) ? Number(sample.imgMs).toFixed(1) : '-1'))
  }
  const size = (info) => (info && Number(info.width) > 0 ? `${Number(info.width)}x${Number(info.height)}` : '-')
  parts.push('roiPx=' + size(sample?.roiSize), 'fullPx=' + size(sample?.fullSize))
  console.debug(parts.join(' '))
}

let frameLogAt = -Infinity
let frameCanvas = null

function frameCtx() {
  if (!frameCanvas) {
    frameCanvas = document.createElement('canvas')
    frameCanvas.width = 8
    frameCanvas.height = 8
  }
  return frameCanvas.getContext('2d', { willReadFrequently: true })
}

/** 临时诊断：把送进模型的同一帧缩成 8×8 摘要，量平均亮度判断是否黑帧。每秒最多 1 条。 */
function logFrame(video, handCount) {
  const now = typeof performance !== 'undefined' ? performance.now() : Date.now()
  if (now - frameLogAt < 1000) return
  frameLogAt = now
  let luma = -1
  let r = -1
  let g = -1
  let b = -1
  try {
    const ctx = frameCtx()
    if (ctx && video.videoWidth > 0 && video.videoHeight > 0) {
      ctx.drawImage(video, 0, 0, 8, 8)
      const data = ctx.getImageData(0, 0, 8, 8).data
      const pixels = data.length / 4
      let sr = 0
      let sg = 0
      let sb = 0
      for (let i = 0; i < data.length; i += 4) {
        sr += data[i]
        sg += data[i + 1]
        sb += data[i + 2]
      }
      r = sr / pixels
      g = sg / pixels
      b = sb / pixels
      luma = 0.299 * r + 0.587 * g + 0.114 * b
    }
  } catch {
    /* 取帧失败时 luma=-1，本身即证据 */
  }
  const t = Number(video.currentTime)
  console.debug(
    '[frame]',
    'luma=',
    luma.toFixed(1),
    'rgb=',
    Math.round(r),
    Math.round(g),
    Math.round(b),
    'vw=',
    video.videoWidth,
    'vh=',
    video.videoHeight,
    't=',
    (Number.isFinite(t) ? t : 0).toFixed(2),
    'hands=',
    handCount,
  )
}

/** 离屏 ROI canvas：宽固定 640px（2024 升级点：480 → 640），高按 ROI 像素比例取偶数。 */
let roiCanvas = null
let roiCtx = null
let lumaCanvas = null
let lumaCtx = null

function roiSurface(width, height) {
  if (!roiCanvas) roiCanvas = document.createElement('canvas')
  if (roiCanvas.width !== width || roiCanvas.height !== height) {
    roiCanvas.width = width
    roiCanvas.height = height
  }
  if (!roiCtx) roiCtx = roiCanvas.getContext('2d')
  return roiCtx
}

/** 把 ROI canvas 缩到 16×16 求平均亮度（0..255）；失败返回 -1。 */
function roiLuma(canvas) {
  if (!lumaCanvas) {
    lumaCanvas = document.createElement('canvas')
    lumaCanvas.width = LUMA_SIZE
    lumaCanvas.height = LUMA_SIZE
  }
  if (!lumaCtx) lumaCtx = lumaCanvas.getContext('2d', { willReadFrequently: true })
  lumaCtx.clearRect(0, 0, LUMA_SIZE, LUMA_SIZE)
  lumaCtx.drawImage(canvas, 0, 0, LUMA_SIZE, LUMA_SIZE)
  const data = lumaCtx.getImageData(0, 0, LUMA_SIZE, LUMA_SIZE).data
  const pixels = data.length / 4
  if (!pixels) return -1
  let sum = 0
  for (let i = 0; i < data.length; i += 4) {
    sum += 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
  }
  const value = sum / pixels
  return Number.isFinite(value) ? value : -1
}

function drawRoi(ctx, video, source, outW, outH, filter) {
  ctx.imageSmoothingEnabled = true
  ctx.imageSmoothingQuality = 'high'
  ctx.filter = filter || 'none'
  ctx.drawImage(video, source.x, source.y, source.w, source.h, 0, 0, outW, outH)
  ctx.filter = 'none'
}

/** 裁 ROI → 测平均亮度 → 偏暗则用 canvas filter 重绘一次（不动像素数组）。 */
function cropRoi(video, roi) {
  const vw = Number(video?.videoWidth)
  const vh = Number(video?.videoHeight)
  if (!(vw > 0 && vh > 0)) return null
  const outW = ROI_WIDTH
  const source = { x: roi.x * vw, y: roi.y * vh, w: Math.max(1, roi.w * vw), h: Math.max(1, roi.h * vh) }
  let outH = Math.round((outW * source.h) / source.w)
  if (!Number.isFinite(outH)) outH = outW
  outH = Math.max(2, Math.min(ROI_MAX_HEIGHT, outH))
  if (outH % 2) outH += 1
  const ctx = roiSurface(outW, outH)
  drawRoi(ctx, video, source, outW, outH, null)
  const luma = roiLuma(roiCanvas)
  const darkened = luma >= 0 && luma < LUMA_DARK
  if (darkened) drawRoi(ctx, video, source, outW, outH, DARK_FILTER)
  return { canvas: roiCanvas, luma, darkened, width: outW, height: outH }
}

let fullCanvas = null
let fullCtx = null

/**
 * 整帧回退源：与 ROI 同规格的缩放 canvas —— 长边 FULL_LONG_SIDE(960)、保持比例、偶数边长、
 * imageSmoothingQuality 'high'。不再把原始 video 直接喂给模型（1280×720 的像素量对 hand 检测是浪费）。
 */
function fullFrameSurface(video) {
  const vw = Number(video?.videoWidth)
  const vh = Number(video?.videoHeight)
  if (!(vw > 0 && vh > 0)) return null
  let outW
  let outH
  if (vw >= vh) {
    outW = FULL_LONG_SIDE
    outH = Math.round((FULL_LONG_SIDE * vh) / vw)
  } else {
    outH = FULL_LONG_SIDE
    outW = Math.round((FULL_LONG_SIDE * vw) / vh)
  }
  outW = Math.max(2, outW)
  outH = Math.max(2, outH)
  if (outW % 2) outW += 1
  if (outH % 2) outH += 1
  if (!fullCanvas) fullCanvas = document.createElement('canvas')
  if (fullCanvas.width !== outW || fullCanvas.height !== outH) {
    fullCanvas.width = outW
    fullCanvas.height = outH
  }
  if (!fullCtx) fullCtx = fullCanvas.getContext('2d')
  fullCtx.imageSmoothingEnabled = true
  fullCtx.imageSmoothingQuality = 'high'
  fullCtx.drawImage(video, 0, 0, vw, vh, 0, 0, outW, outH)
  return { canvas: fullCanvas, width: outW, height: outH }
}

function pointOf(point) {
  if (Array.isArray(point)) return { x: point[0], y: point[1], z: point[2] }
  return { x: point?.x, y: point?.y, z: point?.z }
}

/** ROI 局部关键点 → 全帧归一化坐标（z 原样保留）。 */
function mapLandmarks(landmarks, roi) {
  if (!Array.isArray(landmarks)) return landmarks
  return landmarks.map((point) => {
    const local = pointOf(point)
    const framed = mapBoxToFrame({ x: local.x, y: local.y }, roi)
    if (Array.isArray(point)) return [framed.x, framed.y, Number.isFinite(local.z) ? local.z : 0]
    return { x: framed.x, y: framed.y, z: Number.isFinite(local.z) ? local.z : 0 }
  })
}

/**
 * 提取手：landmarks 先按 roi 映射回全帧（roi 为 null 即整帧不变），
 * worldLandmarks 原样保留，几何量优先用 world。
 */
function extractHands(result, roi) {
  const landmarkLists = Array.isArray(result?.landmarks) ? result.landmarks : []
  const worldLists = Array.isArray(result?.worldLandmarks) ? result.worldLandmarks : []
  const handednessLists = readHandednessLists(result)
  const gestureLists = Array.isArray(result?.gestures) ? result.gestures : []
  const hands = []
  for (let i = 0; i < landmarkLists.length; i += 1) {
    const categories = Array.isArray(handednessLists[i]) ? handednessLists[i] : []
    const category = categories[0] ?? {}
    const mediapipeLabel = typeof category.categoryName === 'string' ? category.categoryName : ''
    const handednessScore = Number(category.score ?? 0)
    const landmarks = roi ? mapLandmarks(landmarkLists[i], roi) : landmarkLists[i]
    const geometry = lm_pick_geometry(worldLists[i], landmarks)
    hands.push({
      handedness: resolveHandedness(mediapipeLabel, { inputMirrored: false }),
      mediapipeLabel,
      handednessScore: Number.isFinite(handednessScore) ? handednessScore : 0,
      landmarks,
      worldLandmarks: worldLists[i] ?? null,
      gesture: readGesture(gestureLists, i),
      geometryLandmarks: geometry.landmarks,
      coordSpace: geometry.coordSpace,
    })
  }
  return hands
}

/** 同一只手的判据：手性一致且 21 点平均位移 < MERGE_DIST（合并两路结果时用）。 */
function sameHand(a, b) {
  if (!a?.handedness || !b?.handedness || a.handedness !== b.handedness) return false
  const pa = Array.isArray(a.landmarks) ? a.landmarks : []
  const pb = Array.isArray(b.landmarks) ? b.landmarks : []
  if (pa.length === 0 || pa.length !== pb.length) return false
  let sum = 0
  for (let i = 0; i < pa.length; i += 1) {
    const p = pointOf(pa[i])
    const q = pointOf(pb[i])
    const dx = Number(p.x) - Number(q.x)
    const dy = Number(p.y) - Number(q.y)
    if (!Number.isFinite(dx) || !Number.isFinite(dy)) return false
    sum += Math.sqrt(dx * dx + dy * dy)
  }
  return sum / pa.length < MERGE_DIST
}

/** ROI 结果优先：全帧结果里与 ROI 手重复的条目丢弃。 */
function mergeHands(roiHands, fullHands) {
  const kept = Array.isArray(roiHands) ? roiHands.slice() : []
  for (const hand of Array.isArray(fullHands) ? fullHands : []) {
    if (kept.some((other) => sameHand(other, hand))) continue
    kept.push(hand)
  }
  return kept
}

function handBox(hand) {
  const list = Array.isArray(hand?.landmarks) ? hand.landmarks : []
  let minX = Infinity
  let minY = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  for (const point of list) {
    const p = pointOf(point)
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) continue
    if (p.x < minX) minX = p.x
    if (p.y < minY) minY = p.y
    if (p.x > maxX) maxX = p.x
    if (p.y > maxY) maxY = p.y
  }
  if (!Number.isFinite(minX) || !Number.isFinite(minY)) return null
  if (maxX - minX <= 0 || maxY - minY <= 0) return null
  return { x: minX, y: minY, w: maxX - minX, h: maxY - minY }
}

/** 跟手基准：取面积最大的那只手的包围盒，外扩后存（下一帧 ROI 用它）。 */
function nextLastBox(hands) {
  let best = null
  for (const hand of Array.isArray(hands) ? hands : []) {
    const box = handBox(hand)
    if (!box) continue
    if (!best || box.w * box.h > best.w * best.h) best = box
  }
  return best ? expandBox(best, BOX_MARGIN) : null
}

/** VIDEO 时间基：严格递增，切路 / 跳帧 / 回退时都不会把 ts 变回旧值。 */
export function nextVideoTimestamp(prevTs, nowMs) {
  const base = Math.floor(Number.isFinite(nowMs) ? nowMs : 0)
  const prev = Number.isFinite(prevTs) ? prevTs : 0
  return Math.max(base, prev + 1)
}

/**
 * VIDEO 两阶段：先在跟手 ROI canvas 上跟踪，ROI 内 0 检出再对整帧检测一次（时间戳严格递增）。
 * 返回 { hands, src:'roi'|'full', roiMs, luma, roi, raw, timestamp, lastBox }。
 */
export function detectHandsVideo(recognizer, video, timestampMs, lastBox) {
  const startedAt = nowMs()
  const roi = chooseRoi(lastBox, { frameAspect: frameAspectOf(video) })
  const crop = cropRoi(video, roi)
  let timestamp = nextVideoTimestamp(timestampMs, nowMs())
  let roiHands = []
  let roiRaw = null
  let roiError = null
  if (crop) {
    try {
      roiRaw = recognizer.recognizeForVideo(crop.canvas, timestamp)
      roiHands = extractHands(roiRaw, roi)
    } catch (error) {
      roiError = error
      console.debug('[detect] roi-error=', error?.message)
    }
  }
  const roiMs = nowMs() - startedAt
  let fullRaw = null
  let fullHands = []
  let fullSize = null
  if (roiHands.length === 0) {
    timestamp = nextVideoTimestamp(timestamp, nowMs())
    const full = fullFrameSurface(video)
    if (full) {
      fullSize = { width: full.width, height: full.height }
      fullRaw = recognizer.recognizeForVideo(full.canvas, timestamp)
      fullHands = extractHands(fullRaw, null)
    }
  }
  const hands = mergeHands(roiHands, fullHands)
  logFrame(video, hands.length)
  return {
    hands,
    src: roiHands.length > 0 ? 'roi' : 'full',
    roiMs,
    luma: crop ? crop.luma : -1,
    roi,
    roiSize: crop ? { width: crop.width, height: crop.height } : null,
    fullSize,
    raw: roiHands.length > 0 ? roiRaw : fullRaw,
    timestamp,
    lastBox: nextLastBox(hands),
    roiError,
  }
}

/**
 * IMAGE 重捕获同样走 ROI 优先流程：ROI canvas → 0 检出再整帧。
 * 整帧那路与 VIDEO 回退同规格（fullFrameSurface：长边 960 缩放 canvas）。
 * 返回 { hands, src:'image', imgMs, luma, roi, roiSize, fullSize, raw, lastBox }。
 */
export function detectHandsImage(recognizer, video, lastBox) {
  const startedAt = nowMs()
  const roi = chooseRoi(lastBox, { frameAspect: frameAspectOf(video) })
  const crop = cropRoi(video, roi)
  let roiHands = []
  let roiRaw = null
  if (crop) {
    try {
      roiRaw = recognizer.recognize(crop.canvas)
      roiHands = extractHands(roiRaw, roi)
    } catch (error) {
      console.debug('[detect] roi-error=', error?.message)
    }
  }
  let fullRaw = null
  let fullHands = []
  let fullSize = null
  if (roiHands.length === 0) {
    const full = fullFrameSurface(video)
    if (full) {
      fullSize = { width: full.width, height: full.height }
      fullRaw = recognizer.recognize(full.canvas)
      fullHands = extractHands(fullRaw, null)
    }
  }
  const imgMs = nowMs() - startedAt
  const hands = mergeHands(roiHands, fullHands)
  logFrame(video, hands.length)
  return {
    hands,
    src: 'image',
    imgMs,
    luma: crop ? crop.luma : -1,
    roi,
    roiSize: crop ? { width: crop.width, height: crop.height } : null,
    fullSize,
    raw: roiHands.length > 0 ? roiRaw : fullRaw,
    lastBox: nextLastBox(hands),
  }
}
