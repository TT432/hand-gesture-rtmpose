import { handLabelZh } from '/src/core/landmarks.mjs'
import { gestureZh } from '/src/core/gesture_fold.mjs'

const FALLBACK_LABEL = { left: '左手', right: '右手' }
const HAND_KEYS = ['left', 'right']

export function handKey(handedness) {
  const text = String(handedness ?? '').trim().toLowerCase()
  if (!text) return ''
  if (text.startsWith('l')) return 'left'
  if (text.startsWith('r')) return 'right'
  return ''
}

export function handLabel(key) {
  try {
    const label = handLabelZh(key)
    if (typeof label === 'string' && label.trim()) return label.trim()
  } catch {
    /* 回落到内置中文名 */
  }
  return FALLBACK_LABEL[key] ?? '未知'
}

function el(tag, className, text) {
  const node = document.createElement(tag)
  if (className) node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

function fmt2(value) {
  const number = Number(value)
  return Number.isFinite(number) ? number.toFixed(2) : '0.00'
}

function createPill(index) {
  const pill = el('li', 'hs_pill')
  pill.dataset.folded = '0'
  pill.dataset.index = String(index)
  const name = el('span', 'hs_pill_name', '—')
  const state = el('span', 'hs_pill_state', '未检测')
  const curl = el('span', 'hs_pill_curl', '—')
  pill.append(name, state, curl)
  return { pill, name, state, curl }
}

function createCard(key, onRecord) {
  const card = el('article', 'hs_card hs_idle')
  card.dataset.hand = key
  const head = el('header', 'hs_head')
  const title = el('h3', 'hs_title', handLabel(key))
  const tag = el('span', 'hs_tag', '未检测到')
  head.append(title, tag)

  const pills = el('ul', 'hs_pills')
  const pillParts = []
  for (let i = 0; i < 5; i += 1) {
    const parts = createPill(i)
    pillParts.push(parts)
    pills.append(parts.pill)
  }

  const summary = el('p', 'hs_summary', '折叠 — / 5')
  const matchLine = el('p', 'hs_match', '采集中')
  const notice = el('p', 'hs_notice', '')
  notice.hidden = true
  const actions = el('div', 'hs_actions')
  const recordButton = el('button', 'hs_record', '● 录制 2 秒')
  recordButton.type = 'button'
  actions.append(recordButton)

  const form = el('form', 'hs_name')
  form.hidden = true
  const input = el('input', 'hs_name_input')
  input.type = 'text'
  input.maxLength = 24
  input.autocomplete = 'off'
  input.spellcheck = false
  const confirmButton = el('button', 'hs_name_ok', '确定')
  confirmButton.type = 'submit'
  form.append(input, confirmButton)

  card.append(head, pills, summary, matchLine, notice, actions, form)

  let present = false
  let busy = false
  let recording = false
  let pending = null

  function syncButton() {
    recordButton.disabled = !present || busy || recording
  }

  function applyMatch(match) {
    if (!present || !match || match.collecting || !match.name) {
      matchLine.textContent = match && match.collecting && present ? '采集中' : '无匹配'
      card.classList.remove('matched')
      return
    }
    matchLine.textContent = `最佳匹配：${match.name} · ${fmt2(match.score)}`
    card.classList.toggle('matched', Boolean(match.matched))
  }

  function renderEmpty() {
    for (const parts of pillParts) {
      parts.pill.dataset.folded = '0'
      parts.name.textContent = '—'
      parts.state.textContent = '未检测'
      parts.curl.textContent = '—'
    }
    summary.textContent = '折叠 — / 5'
  }

  function detachSubmit() {
    form.removeEventListener('submit', onSubmit)
  }

  function finish(value) {
    if (!pending) return
    const resolve = pending
    pending = null
    form.hidden = true
    detachSubmit()
    busy = false
    syncButton()
    resolve(value)
  }

  function onSubmit(event) {
    event.preventDefault()
    const typed = input.value.trim()
    finish(typed || input.dataset.defaultName || '动作')
  }

  recordButton.addEventListener('click', () => {
    if (recordButton.disabled) return
    onRecord?.(key)
  })

  renderEmpty()

  return {
    key,
    el: card,
    update(view) {
      present = Boolean(view?.present)
      card.classList.toggle('hs_idle', !present)
      if (!present) {
        tag.textContent = '未检测到'
        renderEmpty()
        applyMatch(null)
        syncButton()
        return
      }
      tag.textContent = view?.certain === false ? '追踪中 · 折叠不确定' : `追踪中 · ${gestureZh(view?.gestureName)}`
      const fingers = Array.isArray(view.fingers) ? view.fingers : []
      pillParts.forEach((parts, index) => {
        const finger = fingers[index]
        if (!finger) {
          parts.pill.dataset.folded = '0'
          parts.name.textContent = '—'
          parts.state.textContent = '—'
          parts.curl.textContent = '—'
          return
        }
        parts.name.textContent = finger.name
        parts.state.textContent = finger.folded ? '折叠' : '伸直'
        parts.curl.textContent = fmt2(finger.curl)
        parts.pill.dataset.folded = finger.folded ? '1' : '0'
      })
      const folded = Number(view.folded)
      summary.textContent = `折叠 ${Number.isFinite(folded) ? folded : 0} / 5`
      applyMatch(view.match)
      syncButton()
    },
    setRecording(value) {
      recording = Boolean(value)
      card.classList.toggle('recording', recording)
      syncButton()
    },
    setBusy(value) {
      busy = Boolean(value)
      syncButton()
    },
    setNotice(text) {
      notice.textContent = text ? String(text) : ''
      notice.hidden = !text
    },
    promptName(defaultName) {
      if (pending) finish(null)
      input.dataset.defaultName = defaultName
      input.value = defaultName
      form.hidden = false
      busy = true
      syncButton()
      const promise = new Promise((resolve) => {
        pending = resolve
        form.addEventListener('submit', onSubmit)
      })
      input.focus()
      input.select?.()
      return promise
    },
  }
}

export function createHandCards(root, options = {}) {
  const onRecord = options.onRecord
  const cards = new Map()
  if (!root) return cards
  for (const key of HAND_KEYS) {
    const card = createCard(key, onRecord)
    cards.set(key, card)
    root.append(card.el)
  }
  return cards
}

function frameCount(template) {
  if (Array.isArray(template?.sequence)) return template.sequence.length
  if (Array.isArray(template?.frames)) return template.frames.length
  const declared = Number(template?.len ?? template?.frameCount ?? template?.length)
  return Number.isFinite(declared) ? declared : 0
}

export function renderTemplateList(listEl, templates, onDelete) {
  if (!listEl) return
  listEl.textContent = ''
  const list = Array.isArray(templates) ? templates : []
  if (list.length === 0) {
    listEl.append(el('li', 'hs_empty', '还没有录制动作'))
    return
  }
  list.forEach((template, index) => {
    const row = el('li', 'hs_tpl_row')
    const name = el('span', 'hs_tpl_name', String(template?.name ?? '未命名'))
    const side = el('span', 'hs_tpl_side', handLabel(handKey(template?.handedness)))
    const frames = el('span', 'hs_tpl_frames', `${frameCount(template)} 帧`)
    const remove = el('button', 'hs_tpl_del', '删除')
    remove.type = 'button'
    remove.addEventListener('click', () => onDelete?.(index))
    row.append(name, side, frames, remove)
    listEl.append(row)
  })
}
