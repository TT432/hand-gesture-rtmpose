// 仅供 Node 单测使用：把浏览器根绝对路径（'/src/...'）解析到项目根下的真实文件。
// src/app/ 的模块按浏览器 ESM 语义用根路径 import，Node 默认解析不到，这里补一层映射，
// 从而不改动被测试模块结构也能直接 import 其真身。

import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = fileURLToPath(new URL('../../', import.meta.url));

export async function resolve(specifier, context, nextResolve) {
  if (specifier.startsWith('/src/')) {
    return { url: pathToFileURL(path.join(ROOT, specifier)).href, shortCircuit: true };
  }
  return nextResolve(specifier, context);
}
