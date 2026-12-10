// src/app/matcher.mjs 的时间窗与匹配占槽逻辑：纯逻辑测试，不引入 DOM。
// 该模块以浏览器根绝对路径 import '/src/core/motion.mjs'，Node 无法直接解析，
// 故先注册解析钩子再动态 import 真身；不改被测试模块的结构。

import test from 'node:test';
import assert from 'node:assert/strict';
import { register } from 'node:module';

import { makeMoveFrames } from './_fixtures.mjs';
import { createTemplate, frameFeature, MATCH_THRESHOLD } from '../../src/core/motion.mjs';

register('./_root_resolve.mjs', import.meta.url);

const {
  MATCH_WINDOW_MS,
  MIN_WINDOW_MS,
  MATCH_SCORE_MIN,
  COLLECT_MIN_FRAMES,
  MATCH_HOLD_MS,
  LOST_RESET_MS,
  createHandTrack,
  pushFrame,
  clearBuffer,
  matchHand,
  matchRolling,
  resetIfLost,
} = await import('../../src/app/matcher.mjs');

const MOVES = makeMoveFrames('open', 'fist', 24).map((lm) => frameFeature(lm));
const TEMPLATE = createTemplate({ name: '张开到握拳', handedness: 'right', sequence: MOVES });

/** 按 0..2000ms 均匀推入同一段 24 帧，返回覆盖 2 秒的 track。 */
function fillTwoSeconds(handedness) {
  const track = createHandTrack(handedness);
  const step = MATCH_WINDOW_MS / (MOVES.length - 1);
  MOVES.forEach((feature, i) => pushFrame(track, feature, Math.round(i * step)));
  return track;
}

test('pushFrame：窗口 2000ms，12.5s 推入新帧后 10s 那帧被裁掉', () => {
  assert.equal(MATCH_WINDOW_MS, 2000);
  const track = createHandTrack('right');
  pushFrame(track, MOVES[0], 10_000);
  assert.equal(track.frames.length, 1);
  pushFrame(track, MOVES[1], 12_500);
  assert.equal(track.frames.length, 1);
  assert.equal(track.times.length, 1);
  assert.equal(track.times[0], 12_500);
  assert.equal(track.frames[0], MOVES[1]);
});

test('matchHand：窗口覆盖 < MIN_WINDOW_MS 时返回 collecting', () => {
  assert.equal(MIN_WINDOW_MS, 1200);
  const track = createHandTrack('right');
  pushFrame(track, MOVES[0], 5_000);
  pushFrame(track, MOVES[1], 5_000 + MIN_WINDOW_MS - 1);
  const match = matchHand(track, [TEMPLATE]);
  assert.equal(match.status, 'collecting');
  assert.equal(match.template, null);
  assert.equal(match.score, 0);
});

test('matchHand：覆盖 ≥ MIN_WINDOW_MS 且同手性时命中并给出 score ≥ MATCH_THRESHOLD', () => {
  const track = fillTwoSeconds('right');
  const span = track.times[track.times.length - 1] - track.times[0];
  assert.ok(span >= MIN_WINDOW_MS, `覆盖时长应 ≥ ${MIN_WINDOW_MS}，实际 ${span}`);
  const match = matchHand(track, [TEMPLATE]);
  assert.equal(match.status, 'matched');
  assert.equal(match.template.name, '张开到握拳');
  assert.ok(Number.isFinite(match.score));
  assert.ok(match.score >= MATCH_THRESHOLD, `score 应 ≥ ${MATCH_THRESHOLD}，实际 ${match.score}`);
  assert.ok(match.score >= MATCH_SCORE_MIN);
});

test('matchHand：手性不一致时不命中（status 非 matched 且 score 为 0）', () => {
  const track = fillTwoSeconds('left');
  const match = matchHand(track, [TEMPLATE]);
  assert.notEqual(match.status, 'matched');
  assert.equal(match.score, 0);
});

test('clearBuffer：清空帧与时间戳后回到 collecting', () => {
  const track = fillTwoSeconds('right');
  clearBuffer(track);
  assert.equal(track.frames.length, 0);
  assert.equal(track.times.length, 0);
  assert.equal(matchHand(track, [TEMPLATE]).status, 'collecting');
});

/** 以 33ms 间隔推入整段动作，返回覆盖录制的 track 与末帧时刻。 */
function fillRecording(handedness) {
  const track = createHandTrack(handedness);
  MOVES.forEach((feature, i) => pushFrame(track, feature, i * 33));
  return { track, tEnd: (MOVES.length - 1) * 33 };
}

test('matchRolling：窗口帧数 < COLLECT_MIN_FRAMES 时返回 collecting', () => {
  assert.equal(COLLECT_MIN_FRAMES, 15);
  const track = createHandTrack('right');
  MOVES.slice(0, 10).forEach((feature, i) => pushFrame(track, feature, i * 33));
  const view = matchRolling(track, [TEMPLATE], { tMs: 9 * 33 });
  assert.equal(view.status, 'collecting');
  assert.equal(view.template, null);
});

test('matchRolling：动作完成命中，随后在不应期 + 保持窗口内继续显示，过期后回 none', () => {
  const { track, tEnd } = fillRecording('right');
  const hit = matchRolling(track, [TEMPLATE], { tMs: tEnd });
  assert.equal(hit.status, 'matched');
  assert.equal(hit.template.name, '张开到握拳');
  assert.ok(hit.score >= MATCH_SCORE_MIN, `score=${hit.score}`);

  const held = matchRolling(track, [TEMPLATE], { tMs: tEnd + 33 });
  assert.equal(held.status, 'matched', '不应期内不重复触发但保持显示');
  assert.equal(held.score, hit.score);
  assert.equal(held.matchedAt, hit.matchedAt);

  // 动作滑出 3s 滚动窗口后只剩静止姿态 → 回到 none
  const finalPose = MOVES[MOVES.length - 1];
  let last = tEnd;
  for (let i = 1; i <= 100; i += 1) {
    last = tEnd + i * 33;
    pushFrame(track, finalPose, last);
  }
  const expired = matchRolling(track, [TEMPLATE], { tMs: last });
  assert.ok(last - tEnd > MATCH_HOLD_MS, '已超出保持显示窗口');
  assert.equal(expired.status, 'none');
  assert.equal(expired.template, null);

  // 手性不同 → 不命中
  const left = fillRecording('left');
  assert.equal(matchRolling(left.track, [TEMPLATE], { tMs: left.tEnd }).status, 'none');
});

test('resetIfLost：手丢失不足 300ms 保留缓冲，满 300ms 才 reset', () => {
  assert.equal(LOST_RESET_MS, 300);
  const { track, tEnd } = fillRecording('right');
  track.lastSeenAt = tEnd;
  matchRolling(track, [TEMPLATE], { tMs: tEnd });
  assert.ok(track.rolling.size > 0);

  assert.equal(resetIfLost(track, tEnd + LOST_RESET_MS - 1), false);
  assert.ok(track.rolling.size > 0, '抖动掉帧不该清缓冲');

  assert.equal(resetIfLost(track, tEnd + LOST_RESET_MS), true);
  assert.equal(track.rolling.size, 0);
  assert.equal(track.frames.length, 0);
  assert.equal(track.match, null);
});
