// 核对归档截图是否真的含有三个对照素材各自的画面：解码 _shots/ctrl-ctrl_*.png，
// 报蓝色骨架像素数与两两差异像素数 / 差异外接框，用于判断伪摄像头帧是否真的送到了页面。
// 仅依赖 node:fs / node:zlib。
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const SHOTS = path.join(path.dirname(path.dirname(HERE)), '_shots')
const NAMES = ['ctrl_raw', 'ctrl_up', 'ctrl_clean']
const SRC_PNG =
  'C:\\Users\\q2437\\.dsh\\attachments\\v1\\objects\\6f\\6fb0f915380a3805f873db57dc13429020267230b3724b2bcadb917c1cff3d2a'
const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

function fail(message) {
  throw new Error(message)
}

function chunksOf(buf) {
  if (!buf.subarray(0, 8).equals(PNG_SIG)) fail('不是 PNG')
  const out = []
  let offset = 8
  while (offset + 8 <= buf.length) {
    const length = buf.readUInt32BE(offset)
    const type = buf.toString('latin1', offset + 4, offset + 8)
    out.push({ type, data: buf.subarray(offset + 8, offset + 8 + length) })
    offset += 12 + length
    if (type === 'IEND') break
  }
  return out
}

function paeth(a, b, c) {
  const p = a + b - c
  const pa = Math.abs(p - a)
  const pb = Math.abs(p - b)
  const pc = Math.abs(p - c)
  if (pa <= pb && pa <= pc) return a
  if (pb <= pc) return b
  return c
}

function decodePng(file) {
  const chunks = chunksOf(fs.readFileSync(file))
  const ihdr = chunks.find((c) => c.type === 'IHDR').data
  const width = ihdr.readUInt32BE(0)
  const height = ihdr.readUInt32BE(4)
  const colorType = ihdr[9]
  const bpp = colorType === 6 ? 4 : 3
  const raw = zlib.inflateSync(Buffer.concat(chunks.filter((c) => c.type === 'IDAT').map((c) => c.data)))
  const stride = width * bpp
  const pixels = Buffer.allocUnsafe(height * stride)
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)]
    const inStart = y * (stride + 1) + 1
    const outStart = y * stride
    for (let x = 0; x < stride; x += 1) {
      const v = raw[inStart + x]
      const left = x >= bpp ? pixels[outStart + x - bpp] : 0
      const up = y > 0 ? pixels[outStart - stride + x] : 0
      const upLeft = y > 0 && x >= bpp ? pixels[outStart - stride + x - bpp] : 0
      let r
      switch (filter) {
        case 0: r = v; break
        case 1: r = v + left; break
        case 2: r = v + up; break
        case 3: r = v + ((left + up) >> 1); break
        case 4: r = v + paeth(left, up, upLeft); break
        default: fail(`filter=${filter}`)
      }
      pixels[outStart + x] = r & 0xff
    }
  }
  let blue = 0
  let sum = 0
  let n = 0
  let bx0 = Infinity
  let by0 = Infinity
  let bx1 = -1
  let by1 = -1
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const at = (y * width + x) * bpp
      const r = pixels[at]
      const g = pixels[at + 1]
      const b = pixels[at + 2]
      if (b > r + 30 && b > g + 20) {
        blue += 1
        if (x < bx0) bx0 = x
        if (y < by0) by0 = y
        if (x > bx1) bx1 = x
        if (y > by1) by1 = y
      }
      sum += (r + g + b) / 3
      n += 1
    }
  }
  const box = blue ? [bx0, by0, bx1, by1] : null
  return {
    width,
    height,
    bpp,
    pixels,
    blue,
    box,
    boxSpan: box
      ? `${box[2] - box[0] + 1}x${box[3] - box[1] + 1}`
      : null,
    mean: Math.round((sum / n) * 10) / 10,
  }
}

function diff(a, b) {
  if (a.width !== b.width || a.height !== b.height) return { comparable: false }
  let count = 0
  let x0 = Infinity
  let y0 = Infinity
  let x1 = -1
  let y1 = -1
  for (let y = 0; y < a.height; y += 1) {
    for (let x = 0; x < a.width; x += 1) {
      const at = (y * a.width + x) * a.bpp
      const d =
        Math.abs(a.pixels[at] - b.pixels[at]) +
        Math.abs(a.pixels[at + 1] - b.pixels[at + 1]) +
        Math.abs(a.pixels[at + 2] - b.pixels[at + 2])
      if (d > 12) {
        count += 1
        if (x < x0) x0 = x
        if (y < y0) y0 = y
        if (x > x1) x1 = x
        if (y > y1) y1 = y
      }
    }
  }
  return { comparable: true, count, ratio: Math.round((count / (a.width * a.height)) * 1000) / 1000, box: count ? [x0, y0, x1, y1] : null }
}

function main() {
  const images = {}
  const lines = []
  for (const name of NAMES) {
    const file = path.join(SHOTS, `ctrl-${name}.png`)
    if (!fs.existsSync(file)) fail(`缺少归档截图：${file}`)
    images[name] = decodePng(file)
    lines.push({ name, file: path.posix.join('_shots', `ctrl-${name}.png`), w: images[name].width, h: images[name].height, meanRgb: images[name].mean, bluePx: images[name].blue })
  }
  for (const item of lines) process.stdout.write(`${JSON.stringify(item)}\n`)
  const src = decodePng(SRC_PNG)
  process.stdout.write(
    `${JSON.stringify({
      src: 'attachment-6fb0f915',
      w: src.width,
      h: src.height,
      bluePx: src.blue,
      skeletonBox: src.box,
      skeletonSpan: src.boxSpan,
      spanRatioOfFrame: src.box
        ? Math.round(((src.box[2] - src.box[0] + 1) / src.width) * 1000) / 1000
        : null,
      meanRgb: src.mean,
    })}\n`,
  )
  const pairs = [
    ['raw_vs_up', 'ctrl_raw', 'ctrl_up'],
    ['raw_vs_clean', 'ctrl_raw', 'ctrl_clean'],
    ['up_vs_clean', 'ctrl_up', 'ctrl_clean'],
  ]
  for (const [label, a, b] of pairs) {
    process.stdout.write(`${JSON.stringify({ pair: label, ...diff(images[a], images[b]) })}\n`)
  }
}

main()
