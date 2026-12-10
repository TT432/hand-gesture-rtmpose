const PALM_LINKS = [
  [0, 5],
  [0, 17],
  [5, 9],
  [9, 13],
  [13, 17],
]

const FINGER_CHAINS = [
  { start: 0, end: 4, finger: 0 },
  { start: 5, end: 8, finger: 1 },
  { start: 9, end: 12, finger: 2 },
  { start: 13, end: 16, finger: 3 },
  { start: 17, end: 20, finger: 4 },
]

const FOLDED_COLOR = '#ff9f45'
const OPEN_COLOR = '#5ad2ff'
const PALM_COLOR = '#8194b4'

function fingerOf(index) {
  if (index >= 0 && index <= 4) return 0
  if (index >= 5 && index <= 8) return 1
  if (index >= 9 && index <= 12) return 2
  if (index >= 13 && index <= 16) return 3
  if (index >= 17 && index <= 20) return 4
  return -1
}

function toPoints(landmarks, canvas) {
  if (!Array.isArray(landmarks) || landmarks.length < 21) return null
  const points = []
  for (let i = 0; i < 21; i += 1) {
    const raw = landmarks[i] ?? {}
    const x = Number(raw.x)
    const y = Number(raw.y)
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null
    points.push({ x: x * canvas.width, y: y * canvas.height })
  }
  return points
}

export function renderOverlay(canvas, hands) {
  if (!canvas) return
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.clearRect(0, 0, canvas.width, canvas.height)
  if (!Array.isArray(hands) || hands.length === 0) return
  const unit = Math.min(canvas.width, canvas.height)
  if (!unit) return
  const lineWidth = Math.max(1.5, unit * 0.006)
  const radius = Math.max(2, unit * 0.008)
  ctx.lineCap = 'round'
  ctx.lineJoin = 'round'
  for (const hand of hands) {
    const points = toPoints(hand?.landmarks, canvas)
    if (!points) continue
    const folded = Array.isArray(hand?.folded) ? hand.folded : []
    ctx.lineWidth = lineWidth
    ctx.strokeStyle = PALM_COLOR
    ctx.beginPath()
    for (const [from, to] of PALM_LINKS) {
      ctx.moveTo(points[from].x, points[from].y)
      ctx.lineTo(points[to].x, points[to].y)
    }
    ctx.stroke()
    for (const chain of FINGER_CHAINS) {
      ctx.strokeStyle = folded[chain.finger] ? FOLDED_COLOR : OPEN_COLOR
      ctx.beginPath()
      for (let i = chain.start; i < chain.end; i += 1) {
        ctx.moveTo(points[i].x, points[i].y)
        ctx.lineTo(points[i + 1].x, points[i + 1].y)
      }
      ctx.stroke()
    }
    for (let i = 0; i < points.length; i += 1) {
      const finger = fingerOf(i)
      ctx.fillStyle = finger < 0 ? PALM_COLOR : folded[finger] ? FOLDED_COLOR : OPEN_COLOR
      ctx.beginPath()
      ctx.arc(points[i].x, points[i].y, radius, 0, Math.PI * 2)
      ctx.fill()
    }
  }
}
