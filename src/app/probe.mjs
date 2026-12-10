const PROBE_URL = '/__probe'
const STATE_MAX_BYTES = 400
const reported = new Set()
const encoder = typeof TextEncoder === 'function' ? new TextEncoder() : null

export function reportProbe(payload) {
  let body = ''
  try {
    body = JSON.stringify(payload)
  } catch {
    body = String(payload?.event ?? '')
  }
  if (reported.has(body)) return
  reported.add(body)
  try {
    fetch(PROBE_URL, { method: 'POST', body }).catch(() => {})
  } catch {
    /* 探针仅用于自证，失败不影响识别 */
  }
}

/** 状态遥测：逐条上报（不去重），单条超 400 字节或发送失败一律静默丢弃。 */
export function postProbeState(line) {
  if (typeof line !== 'string' || !line) return false
  const bytes = encoder ? encoder.encode(line).length : line.length
  if (bytes > STATE_MAX_BYTES) return false
  try {
    fetch(PROBE_URL, { method: 'POST', body: line }).catch(() => {})
  } catch {
    return false
  }
  return true
}

export function installErrorHooks(onScriptError) {
  window.onerror = (message) => {
    const text = typeof message === 'string' && message ? message : '脚本错误'
    reportProbe({ event: 'error', message: text })
    if (typeof onScriptError === 'function') onScriptError(text)
    return false
  }
  window.addEventListener('unhandledrejection', (event) => {
    const reason = event?.reason
    const text = typeof reason === 'string' ? reason : reason?.message || '未处理的异步错误'
    reportProbe({ event: 'error', message: text })
    if (typeof onScriptError === 'function') onScriptError(text)
  })
}
