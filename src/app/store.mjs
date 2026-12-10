import { normalizeTemplates } from '/src/core/motion.mjs'

export const STORAGE_KEY = 'gesture-demo.templates.v1'

function readRaw() {
  try {
    return window.localStorage.getItem(STORAGE_KEY)
  } catch {
    return null
  }
}

export function loadTemplates() {
  const raw = readRaw()
  if (!raw) return []
  let parsed
  try {
    parsed = JSON.parse(raw)
  } catch {
    return []
  }
  try {
    const normalized = normalizeTemplates(parsed)
    return Array.isArray(normalized) ? normalized : []
  } catch {
    return []
  }
}

export function saveTemplates(list) {
  const payload = Array.isArray(list) ? list : []
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload))
  } catch {
    /* 存储不可用时保持内存态 */
  }
  return payload
}

export function addTemplate(template) {
  const list = loadTemplates()
  list.push(template)
  return saveTemplates(list)
}

export function removeTemplate(index) {
  const list = loadTemplates()
  if (Number.isInteger(index) && index >= 0 && index < list.length) list.splice(index, 1)
  return saveTemplates(list)
}
