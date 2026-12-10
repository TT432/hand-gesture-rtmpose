// 伪摄像头夹具生成：把用户真实举手照片（本机附件对象，无扩展名的 PNG）转成 y4m 供
// chrome --use-file-for-fake-video-capture 使用。仅依赖 node:fs / node:zlib。
// 源图出处：C:\Users\q2437\.dsh\attachments\v1\objects\bf\bf5ca9690a663d69a52c2c891c025b3992883cd297a0f05481ae73c1205ea7c1
// （DeepSeek Harness 会话附件对象，用户上传的「举手」画面，PNG 二进制、无扩展名）。
// 受控对照实验：除原图 hand.y4m 外，额外产出 gamma 提亮 / 自适应对比拉伸 / 手部裁剪缩放
// 三种单因素变体与「gamma+裁剪」叠加变体，用于判定零检出是否由逆光剪影导致。
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'

const SRC_PNG =
  'C:\\Users\\q2437\\.dsh\\attachments\\v1\\objects\\bf\\bf5ca9690a663d69a52c2c891c025b3992883cd297a0f05481ae73c1205ea7c1'
const FRAMES = 150
const FPS = '30:1'
const GAMMA = 0.55
const CROP = { x0: 0.18, x1: 0.62, y0: 0.06, y1: 0.92 }
const CROP_WIDTH = 480
const MIN_BYTES = 50000

const HERE = path.dirname(fileURLToPath(import.meta.url))
const OUT_Y4M = path.join(HERE, 'hand.y4m')
const OUT_PNG = path.join(HERE, 'hand.png')

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

function fail(message) {
  throw new Error(message)
}

function readChunks(buf) {
  if (buf.length < 8 || !buf.subarray(0, 8).equals(PNG_SIG)) fail('不是 PNG：签名不匹配')
  const chunks = []
  let offset = 8
  while (offset + 8 <= buf.length) {
    const length = buf.readUInt32BE(offset)
    const type = buf.toString('latin1', offset + 4, offset + 8)
    const dataStart = offset + 8
    const dataEnd = dataStart + length
    if (dataEnd + 4 > buf.length) fail(`PNG chunk ${type} 越界`)
    chunks.push({ type, data: buf.subarray(dataStart, dataEnd) })
    offset = dataEnd + 4
    if (type === 'IEND') break
  }
  return chunks
}

function parseHeader(chunks) {
  const ihdr = chunks.find((chunk) => chunk.type === 'IHDR')
  if (!ihdr || ihdr.data.length < 13) fail('缺少 IHDR')
  const d = ihdr.data
  const header = {
    width: d.readUInt32BE(0),
    height: d.readUInt32BE(4),
    bitDepth: d[8],
    colorType: d[9],
    compression: d[10],
    filter: d[11],
    interlace: d[12],
  }
  if (header.bitDepth !== 8) fail(`不支持的 bitDepth=${header.bitDepth}（只接受 8）`)
  if (header.interlace !== 0) fail(`不支持的 interlace=${header.interlace}（只接受 0）`)
  if (header.colorType !== 2 && header.colorType !== 6) {
    fail(`不支持的 colorType=${header.colorType}（只接受 2=RGB / 6=RGBA）`)
  }
  if (header.width <= 1 || header.height <= 1) fail(`图像尺寸异常 ${header.width}x${header.height}`)
  return header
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

function unfilter(raw, width, height, bpp) {
  const stride = width * bpp
  if (raw.length < height * (stride + 1)) {
    fail(`IDAT 解压后长度不足：${raw.length} < ${height * (stride + 1)}`)
  }
  const out = Buffer.allocUnsafe(height * stride)
  for (let y = 0; y < height; y += 1) {
    const filter = raw[y * (stride + 1)]
    const inStart = y * (stride + 1) + 1
    const outStart = y * stride
    const prevStart = outStart - stride
    for (let x = 0; x < stride; x += 1) {
      const value = raw[inStart + x]
      const left = x >= bpp ? out[outStart + x - bpp] : 0
      const up = y > 0 ? out[prevStart + x] : 0
      const upLeft = y > 0 && x >= bpp ? out[prevStart + x - bpp] : 0
      let result
      switch (filter) {
        case 0:
          result = value
          break
        case 1:
          result = value + left
          break
        case 2:
          result = value + up
          break
        case 3:
          result = value + ((left + up) >> 1)
          break
        case 4:
          result = value + paeth(left, up, upLeft)
          break
        default:
          fail(`未知扫描线 filter=${filter}（行 ${y}）`)
      }
      out[outStart + x] = result & 0xff
    }
  }
  return out
}

function decodePng(buf) {
  const chunks = readChunks(buf)
  const header = parseHeader(chunks)
  const idatParts = chunks.filter((chunk) => chunk.type === 'IDAT').map((chunk) => chunk.data)
  if (idatParts.length === 0) fail('缺少 IDAT')
  const raw = zlib.inflateSync(Buffer.concat(idatParts))
  const bpp = header.colorType === 6 ? 4 : 3
  const pixels = unfilter(raw, header.width, header.height, bpp)
  return { ...header, bpp, pixels }
}

function clamp255(value) {
  const rounded = Math.round(value)
  if (rounded < 0) return 0
  if (rounded > 255) return 255
  return rounded
}

function evenAtLeast2(n) {
  const even = Math.round(n)
  return even < 2 ? 2 : even - (even & 1)
}

function mapRgb(image, lut) {
  const { bpp, pixels } = image
  const out = Buffer.allocUnsafe(pixels.length)
  for (let at = 0; at < pixels.length; at += bpp) {
    out[at] = lut[pixels[at]]
    out[at + 1] = lut[pixels[at + 1]]
    out[at + 2] = lut[pixels[at + 2]]
    if (bpp === 4) out[at + 3] = pixels[at + 3]
  }
  return { ...image, pixels: out }
}

// 逐像素 gamma 提亮暗部：v' = 255 * (v/255)^0.55，R/G/B 各自查表。
function applyGamma(image) {
  const lut = new Uint8Array(256)
  for (let v = 0; v < 256; v += 1) lut[v] = clamp255(255 * Math.pow(v / 255, GAMMA))
  const out = mapRgb(image, lut)
  return { ...out, gamma: GAMMA }
}

// 自适应对比拉伸：亮度直方图（R/G/B 平均）取 2% / 98% 分位为 lo/hi，线性拉伸到 [0,255]。
function applyAutoLevels(image) {
  const { bpp, pixels } = image
  const hist = new Uint32Array(256)
  let total = 0
  for (let at = 0; at < pixels.length; at += bpp) {
    hist[Math.round((pixels[at] + pixels[at + 1] + pixels[at + 2]) / 3)] += 1
    total += 1
  }
  const percentile = (p) => {
    const target = total * p
    let acc = 0
    for (let v = 0; v < 256; v += 1) {
      acc += hist[v]
      if (acc >= target) return v
    }
    return 255
  }
  const lo = percentile(0.02)
  const hi = percentile(0.98)
  if (hi - lo < 16) return { ...image, lo, hi, levelsApplied: false }
  const lut = new Uint8Array(256)
  for (let v = 0; v < 256; v += 1) lut[v] = clamp255(((v - lo) * 255) / (hi - lo))
  const out = mapRgb(image, lut)
  return { ...out, lo, hi, levelsApplied: true }
}

// 裁出中央偏左的手部区域（相对坐标），保持原始像素。
function cropRegion(image, box) {
  const { width, height, bpp, pixels } = image
  const x0 = Math.max(0, Math.min(width - 2, Math.round(box.x0 * width)))
  const x1 = Math.max(x0 + 2, Math.min(width, Math.round(box.x1 * width)))
  const y0 = Math.max(0, Math.min(height - 2, Math.round(box.y0 * height)))
  const y1 = Math.max(y0 + 2, Math.min(height, Math.round(box.y1 * height)))
  const cw = evenAtLeast2(x1 - x0)
  const ch = evenAtLeast2(y1 - y0)
  const out = Buffer.allocUnsafe(cw * ch * bpp)
  for (let y = 0; y < ch; y += 1) {
    const srcRow = ((y0 + y) * width + x0) * bpp
    pixels.copy(out, y * cw * bpp, srcRow, srcRow + cw * bpp)
  }
  return { ...image, width: cw, height: ch, pixels: out }
}

// 最近邻缩放到目标宽度，高度按比例取偶数，宽高都保持偶数。
function resizeToWidth(image, targetWidth) {
  const w = evenAtLeast2(targetWidth)
  const h = evenAtLeast2((image.height * w) / image.width)
  const { width, height, bpp, pixels } = image
  const out = Buffer.allocUnsafe(w * h * bpp)
  const cols = new Int32Array(w)
  for (let x = 0; x < w; x += 1) cols[x] = Math.min(width - 1, Math.floor((x * width) / w))
  for (let y = 0; y < h; y += 1) {
    const srcBase = Math.min(height - 1, Math.floor((y * height) / h)) * width * bpp
    const rowBase = y * w * bpp
    for (let x = 0; x < w; x += 1) {
      const from = srcBase + cols[x] * bpp
      const to = rowBase + x * bpp
      for (let c = 0; c < bpp; c += 1) out[to + c] = pixels[from + c]
    }
  }
  return { width: w, height: h, bpp, pixels: out, colorType: image.colorType }
}

function buildFrame(image) {
  const w = image.width - (image.width & 1)
  const h = image.height - (image.height & 1)
  const { bpp, pixels, width } = image
  const ySize = w * h
  const cw = w >> 1
  const ch = h >> 1
  const cSize = cw * ch
  const frame = Buffer.allocUnsafe(ySize + cSize * 2)
  const uPlane = ySize
  const vPlane = ySize + cSize
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const at = (y * width + x) * bpp
      const r = pixels[at]
      const g = pixels[at + 1]
      const b = pixels[at + 2]
      frame[y * w + x] = clamp255(0.299 * r + 0.587 * g + 0.114 * b)
    }
  }
  for (let cy = 0; cy < ch; cy += 1) {
    for (let cx = 0; cx < cw; cx += 1) {
      let sr = 0
      let sg = 0
      let sb = 0
      for (let dy = 0; dy < 2; dy += 1) {
        for (let dx = 0; dx < 2; dx += 1) {
          const at = ((cy * 2 + dy) * width + (cx * 2 + dx)) * bpp
          sr += pixels[at]
          sg += pixels[at + 1]
          sb += pixels[at + 2]
        }
      }
      const r = sr / 4
      const g = sg / 4
      const b = sb / 4
      const idx = cy * cw + cx
      uPlaneWrite(frame, uPlane + idx, -0.168736 * r - 0.331264 * g + 0.5 * b + 128)
      uPlaneWrite(frame, vPlane + idx, 0.5 * r - 0.418688 * g - 0.081312 * b + 128)
    }
  }
  return { frame, w, h }
}

function uPlaneWrite(buffer, index, value) {
  buffer[index] = clamp255(value)
}

function writeY4m(file, image) {
  const { frame, w, h } = buildFrame(image)
  const header = Buffer.from(`YUV4MPEG2 W${w} H${h} F${FPS} Ip A1:1 C420jpeg\n`, 'latin1')
  const frameTag = Buffer.from('FRAME\n', 'latin1')
  const fd = fs.openSync(file, 'w')
  try {
    fs.writeSync(fd, header)
    for (let i = 0; i < FRAMES; i += 1) {
      fs.writeSync(fd, frameTag)
      fs.writeSync(fd, frame)
    }
  } finally {
    fs.closeSync(fd)
  }
  return { w, h, frames: FRAMES, y4mBytes: fs.statSync(file).size }
}

function lumaStats(image) {
  const { bpp, pixels } = image
  let sum = 0
  let dark = 0
  let bright = 0
  let n = 0
  const hist = new Uint32Array(256)
  for (let at = 0; at < pixels.length; at += bpp) {
    const y = Math.round(0.299 * pixels[at] + 0.587 * pixels[at + 1] + 0.114 * pixels[at + 2])
    hist[y] += 1
    sum += y
    if (y < 40) dark += 1
    if (y > 200) bright += 1
    n += 1
  }
  const pct = (p) => {
    const target = n * p
    let acc = 0
    for (let v = 0; v < 256; v += 1) {
      acc += hist[v]
      if (acc >= target) return v
    }
    return 255
  }
  return {
    meanLuma: Math.round((sum / n) * 10) / 10,
    p2: pct(0.02),
    p98: pct(0.98),
    darkRatio: Math.round((dark / n) * 1000) / 1000,
    brightRatio: Math.round((bright / n) * 1000) / 1000,
  }
}

// 低分辨率亮度指纹：用于核对裁剪框是否真的落在手（暗部剪影）上。
function asciiMap(image, cols = 24, rows = 18) {
  const { bpp, pixels, width, height } = image
  const ramp = ' .:-=+*#%@'
  const out = []
  for (let r = 0; r < rows; r += 1) {
    let line = ''
    for (let c = 0; c < cols; c += 1) {
      let sum = 0
      let count = 0
      const x0 = Math.floor((c * width) / cols)
      const x1 = Math.max(x0 + 1, Math.floor(((c + 1) * width) / cols))
      const y0 = Math.floor((r * height) / rows)
      const y1 = Math.max(y0 + 1, Math.floor(((r + 1) * height) / rows))
      for (let y = y0; y < y1; y += 2) {
        for (let x = x0; x < x1; x += 2) {
          const at = (y * width + x) * bpp
          sum += 0.299 * pixels[at] + 0.587 * pixels[at + 1] + 0.114 * pixels[at + 2]
          count += 1
        }
      }
      const luma = sum / Math.max(1, count)
      line += ramp[Math.min(9, Math.floor((luma / 256) * 10))]
    }
    out.push(line)
  }
  return out
}

function report(name, info, extra, image) {
  const stats = image ? { stats: lumaStats(image) } : {}
  process.stdout.write(`${JSON.stringify({ name, ...info, ...extra, ...stats })}\n`)
  return info
}

function main() {
  const pngBytes = fs.readFileSync(SRC_PNG)
  const base = decodePng(pngBytes)
  const gamma = applyGamma(base)
  const auto = applyAutoLevels(base)
  const crop = resizeToWidth(cropRegion(base, CROP), CROP_WIDTH)
  const gammaCrop = resizeToWidth(cropRegion(gamma, CROP), CROP_WIDTH)

  const baseInfo = writeY4m(OUT_Y4M, base)
  fs.writeFileSync(OUT_PNG, pngBytes)
  report('hand', baseInfo, { pngBytes: fs.statSync(OUT_PNG).size, sourceColorType: base.colorType }, base)

  const variants = [
    ['hand_gamma', writeY4m(path.join(HERE, 'hand_gamma.y4m'), gamma), { gamma: GAMMA }, gamma],
    ['hand_auto', writeY4m(path.join(HERE, 'hand_auto.y4m'), auto), {
      lo: auto.lo,
      hi: auto.hi,
      levelsApplied: auto.levelsApplied,
    }, auto],
    ['hand_crop', writeY4m(path.join(HERE, 'hand_crop.y4m'), crop), {
      crop: CROP,
      srcW: base.width,
      srcH: base.height,
    }, crop],
    ['hand_gamma_crop', writeY4m(path.join(HERE, 'hand_gamma_crop.y4m'), gammaCrop), {
      crop: CROP,
      gamma: GAMMA,
    }, gammaCrop],
  ]
  const small = []
  for (const [name, info, extra, image] of variants) {
    report(name, info, extra, image)
    if (!(info.y4mBytes > MIN_BYTES)) small.push(`${name}=${info.y4mBytes}`)
  }
  if (small.length > 0) fail(`y4m 体积未达 >${MIN_BYTES}：${small.join(', ')}`)
  process.stdout.write(`${JSON.stringify({ ascii: asciiMap(base), asciiCrop: asciiMap(crop) }, null, 0)}\n`)
}

main()
