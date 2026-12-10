// 滚动窗口 + 子序列 DTW：开口端对齐、触发不应期、reset 语义。纯逻辑测试，不引入 DOM。

import test from 'node:test';
import assert from 'node:assert/strict';

import { createTemplate, frameFeature, resample, dtwSubsequence } from '../../src/core/motion.mjs';
import {
  RollingMatcher,
  DEFAULT_WINDOW_MS,
  DEFAULT_REFRACTORY_MS,
  templateDurationMs,
  templateQueryLen,
} from '../../src/core/rolling.mjs';
import { makeHand, makeMoveFrames, jitterFrames, seededRng } from './_fixtures.mjs';

const FRAME_MS = 33;
const IDLE_BEFORE = 10;
const ACTION_FRAMES = 40;
const IDLE_AFTER = 10;
const ACTION_START = IDLE_BEFORE;
const ACTION_END = IDLE_BEFORE + ACTION_FRAMES; // 动作帧占据 [10, 50)，末帧索引 49

const idlePose = makeHand('open');
const actionLms = makeMoveFrames('open', 'fist', ACTION_FRAMES);
const actionSeq = actionLms.map((lm) => frameFeature(lm));
const idleSeq = Array.from({ length: IDLE_BEFORE + IDLE_AFTER }, () => frameFeature(idlePose));

/** 10 帧静息 + 40 帧动作 + 10 帧静息。 */
const streamSeq = [
  ...idleSeq.slice(0, IDLE_BEFORE),
  ...actionSeq,
  ...idleSeq.slice(IDLE_BEFORE),
];
const streamTimes = streamSeq.map((_, i) => i * FRAME_MS);
const LAST_MS = streamTimes[streamTimes.length - 1];

const TEMPLATE = createTemplate({ name: '张开到握拳', handedness: 'right', sequence: actionSeq });
const QUERY = resample(TEMPLATE.sequence, templateQueryLen(TEMPLATE));

test('dtwSubsequence：查询命中流中动作区间，score > 0.9', () => {
  assert.equal(streamSeq.length, IDLE_BEFORE + ACTION_FRAMES + IDLE_AFTER);
  assert.equal(templateDurationMs(TEMPLATE), ACTION_FRAMES * 33, '缺 durationMs 时按 sequence.length * 33 估算');
  assert.equal(QUERY.length, 13, `query 帧数应为 round(${ACTION_FRAMES * 33}/100)=13`);

  const hit = dtwSubsequence(QUERY, streamSeq);
  assert.ok(hit.score > 0.9, `score 应 > 0.9，实际 ${hit.score}（distance=${hit.distance}）`);
  assert.ok(hit.distance >= 0 && Number.isFinite(hit.distance));
  assert.ok(hit.startIndex >= 0 && hit.startIndex <= ACTION_START + 2, `startIndex=${hit.startIndex} 应落在动作起点附近`);
  assert.ok(
    hit.endIndex >= ACTION_END - 2 && hit.endIndex <= ACTION_END - 1,
    `endIndex=${hit.endIndex} 应落在动作区间 [${ACTION_START}, ${ACTION_END - 1}] 内`,
  );
  assert.ok(hit.endIndex < streamSeq.length - 1, '结束位置不该被顶到流末尾（open-end）');
});

test('dtwSubsequence：流里没有该动作时 score < 0.72', () => {
  const hit = dtwSubsequence(QUERY, idleSeq);
  assert.ok(hit.score < 0.72, `无动作流 score 应 < 0.72，实际 ${hit.score}（distance=${hit.distance}）`);

  const rng = seededRng(20240607);
  const noisy = jitterFrames(Array.from({ length: 60 }, () => idlePose), 0.0008, rng).map((lm) => frameFeature(lm));
  const noisyHit = dtwSubsequence(QUERY, noisy);
  assert.ok(noisyHit.score < 0.72, `加噪静息流 score 应 < 0.72，实际 ${noisyHit.score}`);
});

test('RollingMatcher：窗口按时间裁剪，旧帧被丢弃', () => {
  assert.equal(DEFAULT_WINDOW_MS, 3000);
  const matcher = new RollingMatcher();
  matcher.push(streamSeq[0], 1_000);
  matcher.push(streamSeq[1], 5_000);
  assert.equal(matcher.size, 1, '早于 tMs - 3000 的帧应被丢弃');
  assert.equal(matcher.times[0], 5_000);
});

test('RollingMatcher：同一动作连续调用只触发一次，过了 refractoryMs 可再触发', () => {
  const matcher = new RollingMatcher();
  assert.equal(DEFAULT_REFRACTORY_MS, 500);
  streamSeq.forEach((feature, i) => matcher.push(feature, streamTimes[i]));
  assert.equal(matcher.size, streamSeq.length);

  const first = matcher.match([TEMPLATE], { handedness: 'right', tMs: LAST_MS });
  assert.ok(first, '动作完成时应命中');
  assert.equal(first.template.name, '张开到握拳');
  assert.ok(first.score >= 0.72, `命中 score 应 ≥ 0.72，实际 ${first.score}`);
  assert.ok(first.endIndex < streamSeq.length - 1);

  const second = matcher.match([TEMPLATE], { handedness: 'right', tMs: LAST_MS + 10 });
  assert.equal(second, null, '不应期内同一模板不应重复触发');

  const third = matcher.match([TEMPLATE], { handedness: 'right', tMs: LAST_MS - 10 });
  assert.equal(third, null, '时间回退同样落在不应期内');

  const later = matcher.match([TEMPLATE], { handedness: 'right', tMs: LAST_MS + DEFAULT_REFRACTORY_MS });
  assert.ok(later, '过了 refractoryMs 应可再次触发');
});

test('RollingMatcher：只在同手性模板里比', () => {
  const matcher = new RollingMatcher();
  streamSeq.forEach((feature, i) => matcher.push(feature, streamTimes[i]));
  assert.equal(matcher.match([TEMPLATE], { handedness: 'left', tMs: LAST_MS }), null);
  assert.equal(matcher.match([], { handedness: 'right', tMs: LAST_MS }), null);
});

test('RollingMatcher：无动作流不触发', () => {
  const matcher = new RollingMatcher();
  idleSeq.forEach((feature, i) => matcher.push(feature, i * FRAME_MS));
  assert.equal(matcher.match([TEMPLATE], { handedness: 'right', tMs: (idleSeq.length - 1) * FRAME_MS }), null);
});

test('RollingMatcher：reset() 清空缓冲与触发记录', () => {
  const matcher = new RollingMatcher();
  streamSeq.forEach((feature, i) => matcher.push(feature, streamTimes[i]));
  assert.ok(matcher.match([TEMPLATE], { handedness: 'right', tMs: LAST_MS }));

  matcher.reset();
  assert.equal(matcher.size, 0, 'reset 后缓冲应为空');
  assert.equal(matcher.match([TEMPLATE], { handedness: 'right', tMs: LAST_MS }), null);

  // 复位后重新采满窗口，同一模板应立刻可再次触发（触发记录也被清空）
  streamSeq.forEach((feature, i) => matcher.push(feature, streamTimes[i]));
  const again = matcher.match([TEMPLATE], { handedness: 'right', tMs: LAST_MS + 1 });
  assert.ok(again, 'reset 后触发记录应已清空');
});

test('模板 durationMs：createTemplate 可写入，按 100ms 折算查询帧数', () => {
  const fast = createTemplate({ name: '快', handedness: 'right', sequence: actionSeq, durationMs: 800 });
  assert.equal(fast.durationMs, 800);
  assert.equal(templateDurationMs(fast), 800);
  assert.equal(templateQueryLen(fast), 8);

  const legacy = { ...TEMPLATE, durationMs: undefined };
  assert.equal(templateDurationMs(legacy), ACTION_FRAMES * 33);
  assert.equal(templateQueryLen(legacy), 13);
  assert.equal(templateQueryLen({ sequence: [] }), 2, '极短模板至少 2 帧');
});
