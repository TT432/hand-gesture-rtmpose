// 阳性对照夹具：从用户「已成功检测」那张带 21 点骨架的页面截图（本机附件对象，PNG 无扩展名）
// 生成 3 个 Y4M 伪摄像头素材，用于判定「零检出」是画面不可检出还是验收链路恒不检出。
// 仅依赖 node:fs / node:zlib。150 帧、BT.601 420、宽高偶数。
// 源图出处：C:\Users\q2437\.dsh\attachments\v1\objects\6f\6fb0f915380a3805f873db57dc13429020267230b3724b2bcadb917c1cff3d2a
import fs from 'node:fs'
import path from 'node:path'
import zlib from 'node:zlib'
import { fileURLToPath } from 'node:url'

const SRC_PNG =
  'C:\\Users\\q2437\\.dsh\\attachments\\v1\\objects\\6f\\6fb0f915380a3805f873db57dc13429020267230b3724b2bcadb917c1cff3d2a'
const FRAMES = 150
const FPS = '30:1'
const MIN_BYTES = 50000
const BLUE = { rGap: 30, gGap: 20 }

const HERE = path.dirname(fileURLToPath(import.meta.url))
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
  return { ...header, bpp, pixels: unfilter(raw, header.width, header.height, bpp) }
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

// 裁到偶数宽高，保证 Y4M 420 采样的色度平面整块可取样。
function cropEven(image) {
  const { width, height, bpp, pixels } = image
  const w = evenAtLeast2(width)
  const h = evenAtLeast2(height)
  if (w === width && h === height) return image
  const out = Buffer.allocUnsafe(w * h * bpp)
  for (let y = 0; y < h; y += 1) {
    const row = y * width * bpp
    pixels.copy(out, y * w * bpp, row, row + w * bpp)
  }
  return { ...image, width: w, height: h, pixels: out }
}

// 最近邻整数倍放大（保留骨架像素锐度，不做插值）。
function upscaleNearest(image, factor) {
  const { width, height, bpp, pixels } = image
  const w = evenAtLeast2(width * factor)
  const h = evenAtLeast2(height * factor)
  const out = Buffer.allocUnsafe(w * h * bpp)
  const cols = new Int32Array(w)
  for (let x = 0; x < w; x += 1) cols[x] = Math.min(width - 1, Math.floor(x / factor)) * bpp
  for (let y = 0; y < h; y += 1) {
    const srcRow = Math.min(height - 1, Math.floor(y / factor)) * width * bpp
    const rowBase = y * w * bpp
    for (let x = 0; x < w; x += 1) {
      const from = srcRow + cols[x]
      const to = rowBase + x * bpp
      for (let c = 0; c < bpp; c += 1) out[to + c] = pixels[from + c]
    }
  }
  return { ...image, width: w, height: h, pixels: out }
}

function isBlue(pixels, at) {
  const r = pixels[at]
  const g = pixels[at + 1]
  const b = pixels[at + 2]
  return b > r + BLUE.rGap && b > g + BLUE.gGap
}

function blueMask(image) {
  const { width, height, bpp, pixels } = image
  const mask = new Uint8Array(width * height)
  let count = 0
  for (let i = 0; i < width * height; i += 1) {
    if (isBlue(pixels, i * bpp)) {
      mask[i] = 1
      count += 1
    }
  }
  return { mask, count }
}

// 近似去骨架线：蓝色像素用 3x3 邻域内非蓝像素的均值替换，其余像素原样保留。
function removeSkeleton(image) {
  const { width, height, bpp, pixels } = image
  const { mask, count } = blueMask(image)
  const out = Buffer.from(pixels)
  let replaced = 0
  let unfilled = 0
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = y * width + x
      if (!mask[idx]) continue
      let sr = 0
      let sg = 0
      let sb = 0
      let n = 0
      for (let dy = -1; dy <= 1; dy += 1) {
        const ny = y + dy
        if (ny < 0 || ny >= height) continue
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx
          if (nx < 0 || nx >= width) continue
          const nidx = ny * width + nx
          if (mask[nidx]) continue
          const at = nidx * bpp
          sr += pixels[at]
          sg += pixels[at + 1]
          sb += pixels[at + 2]
          n += 1
        }
      }
      if (n === 0) {
        unfilled += 1
        continue
      }
      const to = idx * bpp
      out[to] = Math.round(sr / n)
      out[to + 1] = Math.round(sg / n)
      out[to + 2] = Math.round(sb / n)
      replaced += 1
    }
  }
  const after = blueMask({ ...image, pixels: out }).count
  return { image: { ...image, pixels: out }, replaced, unfilled, blueBefore: count, blueAfter: after }
}

function buildFrame(image) {
  const w = evenAtLeast2(image.width)
  const h = evenAtLeast2(image.height)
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
      frame[y * w + x] = clamp255(
        0.299 * pixels[at] + 0.587 * pixels[at + 1] + 0.114 * pixels[at + 2],
      )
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
      frame[uPlane + idx] = clamp255(-0.168736 * r - 0.331264 * g + 0.5 * b + 128)
      frame[vPlane + idx] = clamp255(0.5 * r - 0.418688 * g - 0.081312 * b + 128)
    }
  }
  return { frame, w, h }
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
  return { path: path.relative(path.dirname(path.dirname(HERE)), file), w, h, frames: FRAMES, bytes: fs.statSync(file).size }
}

function lumaOf(pixels, at) {
  return 0.299 * pixels[at] + 0.587 * pixels[at + 1] + 0.114 * pixels[at + 2]
}

function lumaStats(image) {
  const { bpp, pixels } = image
  let sum = 0
  let n = 0
  for (let at = 0; at < pixels.length; at += bpp) {
    sum += lumaOf(pixels, at)
    n += 1
  }
  return { meanLuma: Math.round((sum / n) * 10) / 10 }
}

// 低分辨率亮度指纹：确认画面里确有手形轮廓（而非全屏灰）。
function asciiMap(image, cols = 20, rows = 14) {
  const { bpp, pixels, width, height } = image
  const ramp = ' .:-=+*#%@'
  const out = []
  for (let r = 0; r < rows; r += 1) {
    let line = ''
    for (let c = 0; c < cols; c += 1) {
      const x0 = Math.floor((c * width) / cols)
      const x1 = Math.max(x0 + 1, Math.floor(((c + 1) * width) / cols))
      const y0 = Math.floor((r * height) / rows)
      const y1 = Math.max(y0 + 1, Math.floor(((r + 1) * height) / rows))
      let sum = 0
      let count = 0
      for (let y = y0; y < y1; y += 2) {
        for (let x = x0; x < x1; x += 2) {
          sum += lumaOf(pixels, (y * width + x) * bpp)
          count += 1
        }
      }
      line += ramp[Math.min(9, Math.floor((sum / Math.max(1, count) / 256) * 10))]
    }
    out.push(line)
  }
  return out
}

function main() {
  if (!fs.existsSync(SRC_PNG)) fail(`源图不存在：${SRC_PNG}`)
  const base = cropEven(decodePng(fs.readFileSync(SRC_PNG)))
  const up = upscaleNearest(base, 2)
  const cleaned = removeSkeleton(up)

  const rawInfo = writeY4m(path.join(HERE, 'ctrl_raw.y4m'), base)
  const upInfo = writeY4m(path.join(HERE, 'ctrl_up.y4m'), up)
  const cleanInfo = writeY4m(path.join(HERE, 'ctrl_clean.y4m'), cleaned.image)

  const controls = [
    { name: 'ctrl_raw', ...rawInfo, ...lumaStats(base) },
    { name: 'ctrl_up', ...upInfo, ...lumaStats(up) },
    {
      name: 'ctrl_clean',
      ...cleanInfo,
      ...lumaStats(cleaned.image),
      blueBefore: cleaned.blueBefore,
      blueAfter: cleaned.blueAfter,
      replaced: cleaned.replaced,
      unfilled: cleaned.unfilled,
    },
  ]
  for (const item of controls) process.stdout.write(`${JSON.stringify(item)}\n`)
  const small = controls.filter((item) => !(item.bytes > MIN_BYTES))
  if (small.length > 0) {
    fail(`y4m 体积未达 >${MIN_BYTES}：${small.map((i) => `${i.name}=${i.bytes}`).join(', ')}`)
  }
  process.stdout.write(
    `${JSON.stringify({
      srcSize: `${base.width}x${base.height}`,
      upSize: `${up.width}x${up.height}`,
      asciiRaw: asciiMap(base),
      asciiClean: asciiMap(cleaned.image),
      minBytes: MIN_BYTES,
      ok: true,
    })}\n`,
  )
}

main()
