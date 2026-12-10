// 每轮 web_drive 截图都会覆盖 _shots/drive-4.png；本脚本把它改名归档为
// _shots/ctrl-<name>.png（按 ctrl_raw → ctrl_up → ctrl_clean 顺序取第一个缺失项）。
// 只新增 ctrl-*.png，绝不删除既有 _shots 文件。
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ROOT = path.dirname(path.dirname(HERE))
const SHOTS = path.join(ROOT, '_shots')
const SRC = path.join(SHOTS, 'drive-4.png')
const NAMES = ['ctrl_raw', 'ctrl_up', 'ctrl_clean']

function fail(message) {
  throw new Error(message)
}

function main() {
  if (!fs.existsSync(SRC)) fail(`缺少截图源：${SRC}`)
  const target = NAMES.find((name) => !fs.existsSync(path.join(SHOTS, `ctrl-${name}.png`)))
  if (!target) fail('三个归档名已存在，先清理再跑')
  const dest = path.join(SHOTS, `ctrl-${target}.png`)
  fs.copyFileSync(SRC, dest)
  const stat = fs.statSync(dest)
  process.stdout.write(
    `${JSON.stringify({ name: target, shot: path.posix.join('_shots', `ctrl-${target}.png`), bytes: stat.size, mtime: stat.mtime.toISOString() })}\n`,
  )
}

main()
