import { FINGERS, FINGERS_ZH, computeFingerStates, foldedCount } from '/src/core/fingers.mjs'

const FALLBACK_ZH = ['拇指', '食指', '中指', '无名指', '小指']
const FALLBACK_KEYS = ['thumb', 'index', 'middle', 'ring', 'pinky']

function pickFolded(entry) {
  if (typeof entry === 'boolean') return entry
  if (!entry || typeof entry !== 'object') return false
  return Boolean(entry.folded ?? entry.isFolded ?? entry.bent ?? entry.fold)
}

function pickCurl(entry) {
  if (!entry || typeof entry !== 'object') return NaN
  return Number(entry.curl ?? entry.ratio ?? entry.value ?? entry.amount)
}

function stateList(states) {
  if (Array.isArray(states)) return states
  if (states && typeof states === 'object') {
    const keys = Array.isArray(FINGERS) ? FINGERS : FALLBACK_KEYS
    const listed = keys.map((key) => states[key]).filter((value) => value !== undefined)
    if (listed.length) return listed
    return Object.values(states)
  }
  return []
}

export function fingerNamesZh() {
  if (Array.isArray(FINGERS_ZH) && FINGERS_ZH.length === 5) return FINGERS_ZH.slice(0, 5)
  return FALLBACK_ZH.slice()
}

export function fingerViews(landmarks) {
  let states = []
  try {
    states = computeFingerStates(landmarks)
  } catch {
    states = []
  }
  const list = stateList(states)
  const names = fingerNamesZh()
  const fingers = names.map((name, index) => {
    const entry = list[index]
    return { name, folded: pickFolded(entry), curl: pickCurl(entry) }
  })
  let folded = NaN
  try {
    folded = Number(foldedCount(states))
  } catch {
    folded = NaN
  }
  if (!Number.isFinite(folded)) folded = fingers.filter((finger) => finger.folded).length
  return { fingers, folded }
}

/** 最终五指状态（类别优先 / 几何兜底）→ 卡片视图；缺字段按未折叠、curl=0 展示。 */
export function fingerViewsFromStates(states) {
  const names = fingerNamesZh()
  const fingers = names.map((name, index) => {
    const entry = states ? states[FINGERS[index]] : undefined
    const curl = pickCurl(entry)
    return { name, folded: pickFolded(entry), curl: Number.isFinite(curl) ? curl : 0 }
  })
  return { fingers, folded: fingers.filter((finger) => finger.folded).length }
}
