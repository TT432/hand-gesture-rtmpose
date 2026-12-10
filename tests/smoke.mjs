// 端到端纯逻辑冒烟：合成手 → 手指状态 → 帧特征 → 录制 → 加噪/变速匹配。
// 不用 node:test，直接 assert；失败即非 0 退出码。

import assert from 'node:assert/strict';

import { resolveHandedness, handLabelZh } from '../src/core/landmarks.mjs';
import {
  computeFingerStates,
  foldedCount,
  fingerSignature,
  statesToVector,
} from '../src/core/fingers.mjs';
import {
  frameFeature,
  createTemplate,
  bestMatch,
  normalizeTemplates,
  distanceToScore,
  MATCH_THRESHOLD,
  FEATURE_DIM,
} from '../src/core/motion.mjs';
import { makeHand, makeMoveFrames, jitterFrames, seededRng } from './unit/_fixtures.mjs';

const RECORD_LEN = 24;

// 1) 合成手 + 手指状态
const openStates = computeFingerStates(makeHand('open'));
assert.equal(foldedCount(openStates), 0, '张开手 foldedCount 应为 0');
assert.equal(fingerSignature(openStates), '11111');
const fistStates = computeFingerStates(makeHand('fist'));
assert.equal(foldedCount(fistStates), 5, '握拳 foldedCount 应为 5');
const indexStates = computeFingerStates(makeHand('index'));
assert.equal(fingerSignature(indexStates), '01000', '只伸食指签名应为 01000');
assert.equal(foldedCount(indexStates), 4);
assert.equal(statesToVector(indexStates).length, 5);

// 2) 手性解析（原始未镜像帧 → MediaPipe 标签翻转）
const handedness = resolveHandedness('Left', { inputMirrored: false });
assert.equal(handedness, 'right');
assert.equal(handLabelZh(handedness), '右手');

// 3) 录制：24 帧缓慢张开 → 握拳，逐帧取帧特征
const recordLms = makeMoveFrames('open', 'fist', RECORD_LEN);
assert.equal(recordLms.length, RECORD_LEN);
const recordFolds = recordLms.map((lm) => foldedCount(computeFingerStates(lm)));
assert.equal(recordFolds[0], 0, '首帧应是张开手');
assert.equal(recordFolds[RECORD_LEN - 1], 5, '末帧应是握拳');
assert.ok(recordFolds[RECORD_LEN - 1] > recordFolds[0], '过程中折叠数应单调上升');

const recordSeq = recordLms.map((lm) => frameFeature(lm));
assert.equal(recordSeq[0].length, FEATURE_DIM);

const template = createTemplate({ name: '张开到握拳', handedness, sequence: recordSeq });
assert.match(template.id, /^tpl_/);
assert.equal(template.sequence.length, RECORD_LEN);

const templates = normalizeTemplates([template, { ...template, id: 'broken', sequence: [] }]);
assert.equal(templates.length, 1, 'normalizeTemplates 应丢弃坏模板');

// 4) 查询：同动作 + 时间轴拉伸 1.5 倍（36 帧）+ 高斯噪声
const rng = seededRng(20240501);
const stretchedLms = makeMoveFrames('open', 'fist', Math.round(RECORD_LEN * 1.5));
assert.equal(stretchedLms.length, 36);
const querySeq = jitterFrames(stretchedLms, 0.001, rng).map((lm) => frameFeature(lm));

const matched = bestMatch(querySeq, templates, { handedness });
assert.ok(matched, '同动作 + 加噪 + 变速应命中');
assert.equal(matched.template.name, '张开到握拳', '命中的模板名应一致');
assert.ok(matched.score >= 0.72, `score 应 ≥ 0.72，实际 ${matched.score}`);
assert.ok(matched.score > MATCH_THRESHOLD - 1e-12);
assert.ok(Math.abs(distanceToScore(matched.distance) - matched.score) < 1e-12);

// 5) 反例：异动作不命中
const otherSeq = makeMoveFrames('index', 'index', RECORD_LEN).map((lm) => frameFeature(lm));
const otherMatch = bestMatch(otherSeq, templates, { handedness });
assert.ok(otherMatch, '异动作也应返回最佳候选（分数低）');
assert.equal(otherMatch.template.name, '张开到握拳');
assert.ok(otherMatch.score < MATCH_THRESHOLD, `异动作 score 应 < ${MATCH_THRESHOLD}，实际 ${otherMatch.score}`);
assert.ok(otherMatch.distance > matched.distance);

// 6) 手性隔离：右手模板不会被左手查询命中
assert.equal(bestMatch(querySeq, templates, { handedness: 'left' }), null);

console.log(
  JSON.stringify({
    ok: true,
    recordFrames: RECORD_LEN,
    queryFrames: querySeq.length,
    sameScore: Number(matched.score.toFixed(4)),
    sameDistance: Number(matched.distance.toFixed(4)),
    otherScore: Number(otherMatch.score.toFixed(4)),
    otherDistance: Number(otherMatch.distance.toFixed(4)),
    threshold: MATCH_THRESHOLD,
    handednessIsolated: true,
  }),
);
