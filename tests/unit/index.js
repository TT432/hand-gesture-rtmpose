// Node 24 的 `node --test tests/unit/` 会把这个目录当成待执行入口而不是检索目录，
// 这里按 CJS 目录解析顺序被命中，逐个载入真正的测试文件，由 node:test 自行注册与上报。
// 单独跑某个 *.test.mjs 时不会经过本文件。
'use strict';

(async () => {
  await import('./landmarks.test.mjs');
  await import('./fingers.test.mjs');
  await import('./motion.test.mjs');
  await import('./rolling.test.mjs');
  await import('./matcher.test.mjs');
  await import('./gesture_fold.test.mjs');
  await import('./roi.test.mjs');
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
