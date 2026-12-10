import test from 'node:test';
import assert from 'node:assert/strict';

import {
  FEATURE_DIM,
  DEFAULT_SEQUENCE_LEN,
  SCORE_K,
  MATCH_THRESHOLD,
  frameFeature,
  resample,
  dtwDistance,
  dtwSubsequence,
  sequenceDistance,
  distanceToScore,
  createTemplate,
  normalizeTemplates,
  bestMatch,
} from '../../src/core/motion.mjs';
import { toLocalCoords } from '../../src/core/landmarks.mjs';
import { makeHand, makeMoveFrames, jitterFrames, seededRng } from './_fixtures.mjs';

const framesOf = (lms) => lms.map((lm) => frameFeature(lm));
const moveSeq = (a, b, n = 24) => framesOf(makeMoveFrames(a, b, n));
const IDLE = moveSeq('open', 'open', 24);
const OPEN_TO_FIST = moveSeq('open', 'fist', 24);
const INDEX_HOLD = moveSeq('index', 'index', 24);

test('常量与帧特征契约', () => {
  assert.equal(FEATURE_DIM, 63);
  assert.equal(DEFAULT_SEQUENCE_LEN, 32);
  assert.equal(SCORE_K, 0.42);
  assert.equal(MATCH_THRESHOLD, 0.72);
  const feat = frameFeature(makeHand('open'));
  assert.ok(feat instanceof Float32Array);
  assert.equal(feat.length, 63);
  assert.deepEqual(Array.from(feat), Array.from(toLocalCoords(makeHand('open'))));
});

test('resample 线性插值到 n 帧', () => {
  const out = resample(OPEN_TO_FIST, 32);
  assert.equal(out.length, 32);
  assert.ok(out.every((f) => f instanceof Float32Array && f.length === 63));
  assert.deepEqual(Array.from(out[0]), Array.from(OPEN_TO_FIST[0]));
  assert.deepEqual(Array.from(out[31]), Array.from(OPEN_TO_FIST[23]));

  const same = resample(OPEN_TO_FIST, 24);
  assert.equal(same.length, 24);
  for (let i = 0; i < 24; i++) {
    for (let k = 0; k < 63; k++) {
      assert.ok(Math.abs(same[i][k] - OPEN_TO_FIST[i][k]) < 1e-6, `帧 ${i} 维 ${k}`);
    }
  }

  // 线性插值：中点应为两端平均值
  const two = [new Float32Array(63), new Float32Array(63).fill(2)];
  const mid = resample(two, 3);
  assert.equal(mid.length, 3);
  assert.ok(Math.abs(mid[1][0] - 1) < 1e-6, `中点 ${mid[1][0]}`);
});

test('resample 长度 1 复制该帧，长度 0 与非法 n 抛错', () => {
  const single = [new Float32Array(63).fill(0.25)];
  const out = resample(single, 5);
  assert.equal(out.length, 5);
  for (const f of out) {
    assert.equal(f.length, 63);
    assert.ok(Math.abs(f[0] - 0.25) < 1e-6);
  }
  assert.throws(() => resample([], 8), RangeError);
  assert.throws(() => resample(single, 1), RangeError);
  assert.throws(() => resample(single, 0), RangeError);
});

test('dtwDistance：相同的等长序列距离为 0', () => {
  const a = resample(OPEN_TO_FIST, 32);
  assert.equal(dtwDistance(a, a), 0);
  assert.equal(dtwDistance(a, resample(OPEN_TO_FIST, 32)), 0);
});

test('dtwDistance：不同长度抛错、单帧退化为欧氏距离', () => {
  const a = resample(OPEN_TO_FIST, 32);
  const b = resample(OPEN_TO_FIST, 16);
  assert.throws(() => dtwDistance(a, b), RangeError);
  assert.throws(() => dtwDistance([], []), RangeError);

  const f0 = new Float32Array(63);
  const f1 = new Float32Array(63).fill(1);
  assert.ok(Math.abs(dtwDistance([f0], [f1]) - Math.sqrt(63)) < 1e-6);
});

test('dtwDistance：band=0 时等价于逐帧对角线平均代价', () => {
  const a = resample(OPEN_TO_FIST, 8);
  const b = resample(INDEX_HOLD, 8);
  let diag = 0;
  for (let i = 0; i < 8; i++) {
    let s = 0;
    for (let k = 0; k < 63; k++) {
      const d = a[i][k] - b[i][k];
      s += d * d;
    }
    diag += Math.sqrt(s);
  }
  const expect = diag / 8;
  assert.ok(Math.abs(dtwDistance(a, b, { band: 0 }) - expect) < 1e-6);
  // 允许带宽后不会比只走对角线更差
  assert.ok(dtwDistance(a, b, { band: 0.25 }) <= expect + 1e-9);
});

test('同一段序列 vs 同模板 score > 0.99', () => {
  const tpl = createTemplate({ name: '张握', handedness: 'left', sequence: OPEN_TO_FIST });
  const d = sequenceDistance(OPEN_TO_FIST, tpl.sequence);
  const score = distanceToScore(d);
  assert.ok(score > 0.99, `score=${score} d=${d}`);
  assert.ok(d < 1e-9, `同一动作距离应≈0，实际 ${d}`);
});

test('时间轴拉伸 1.6 倍后仍 score > 0.85（resample 抗速度差）', () => {
  const tpl = createTemplate({ name: '张握', handedness: 'left', sequence: OPEN_TO_FIST });

  // 同一动作按 1.6 倍时长重采样（24 帧 → 38 帧）后仍应命中
  const stretchedLms = makeMoveFrames('open', 'fist', Math.round(24 * 1.6));
  assert.equal(stretchedLms.length, 38);
  const rng = seededRng(7);
  const noisy = jitterFrames(stretchedLms, 0.0005, rng).map((lm) => frameFeature(lm));
  const d = sequenceDistance(noisy, tpl.sequence);
  const score = distanceToScore(d);
  assert.ok(score > 0.85, `1.6 倍时长采样 score=${score} d=${d}`);

  // 帧数本身不敏感：把已录的 24 帧序列重采样成 38 帧再比，仍几乎完全一致
  const restretched = resample(OPEN_TO_FIST, 38);
  assert.equal(restretched.length, 38);
  const score2 = distanceToScore(sequenceDistance(restretched, tpl.sequence));
  assert.ok(score2 > 0.99, `resample 帧数不变性 score=${score2}`);
});

test('换成另一姿态序列 score < MATCH_THRESHOLD', () => {
  const tpl = createTemplate({ name: '张握', handedness: 'left', sequence: OPEN_TO_FIST });
  const other = sequenceDistance(INDEX_HOLD, tpl.sequence);
  const score = distanceToScore(other);
  assert.ok(score < MATCH_THRESHOLD, `score=${score} d=${other}`);
  assert.equal(distanceToScore(other), score);
  assert.ok(score >= 0 && score <= 1);
});

test('distanceToScore 在 SCORE_K 处归零并夹紧', () => {
  assert.equal(distanceToScore(0), 1);
  assert.equal(distanceToScore(SCORE_K), 0);
  assert.equal(distanceToScore(SCORE_K * 2), 0);
  assert.equal(distanceToScore(-1), 1);
  assert.ok(Math.abs(distanceToScore(SCORE_K / 2) - 0.5) < 1e-12);
  assert.equal(distanceToScore(NaN), 0);
  assert.equal(distanceToScore(Infinity), 0);
});

test('createTemplate 产出可 JSON 化的纯模板', () => {
  const tpl = createTemplate({ name: '挥手', handedness: 'right', sequence: OPEN_TO_FIST });
  assert.match(tpl.id, /^tpl_[0-9a-z]+_[0-9a-z]{4}$/);
  assert.equal(tpl.name, '挥手');
  assert.equal(tpl.handedness, 'right');
  assert.equal(tpl.sequence.length, 24);
  for (const frame of tpl.sequence) {
    assert.ok(Array.isArray(frame), '帧必须是普通数组');
    assert.equal(frame.length, 63);
    assert.ok(frame.every((v) => Number.isFinite(v)));
  }
  assert.ok(!Number.isNaN(Date.parse(tpl.createdAt)), `createdAt=${tpl.createdAt}`);
  assert.deepEqual(JSON.parse(JSON.stringify(tpl)), tpl);

  const custom = createTemplate({ name: 'a', handedness: 'left', sequence: IDLE, createdAt: '2024-01-02T03:04:05.000Z' });
  assert.equal(custom.createdAt, '2024-01-02T03:04:05.000Z');
  assert.notEqual(createTemplate({ name: 'a', handedness: 'left', sequence: IDLE }).id, custom.id);

  assert.throws(() => createTemplate({ name: '', handedness: 'left', sequence: IDLE }), TypeError);
  assert.throws(() => createTemplate({ name: 'x', handedness: 'both', sequence: IDLE }), TypeError);
  assert.throws(() => createTemplate({ name: 'x', handedness: 'left', sequence: [] }), TypeError);
  assert.throws(
    () => createTemplate({ name: 'x', handedness: 'left', sequence: [new Float32Array(62)] }),
    TypeError,
  );
});

test('normalizeTemplates 丢弃坏数据、保留合法条目', () => {
  const good = createTemplate({ name: 'ok', handedness: 'left', sequence: IDLE });
  const badFrameLen = { ...good, id: 'b1', sequence: [[...good.sequence[0]].slice(0, 62)] };
  const badNaN = { ...good, id: 'b2', sequence: [[...good.sequence[0]].fill(NaN)] };
  const badInf = { ...good, id: 'b3', sequence: [[...good.sequence[0]].fill(Infinity)] };
  const badHand = { ...good, id: 'b4', handedness: 'up' };
  const badEmpty = { ...good, id: 'b5', sequence: [] };
  const badName = { ...good, id: 'b6', name: '' };
  const badId = { ...good, id: 42 };
  const notArrayFrames = { ...good, id: 'b8', sequence: 'nope' };

  const raw = [good, null, undefined, 123, 'x', badFrameLen, badNaN, badInf, badHand, badEmpty, badName, badId, notArrayFrames];
  const clean = normalizeTemplates(raw);
  assert.equal(clean.length, 1);
  assert.equal(clean[0].id, good.id);
  assert.equal(clean[0].sequence.length, good.sequence.length);
  assert.deepEqual(clean[0].sequence[0], good.sequence[0]);
  assert.deepEqual(normalizeTemplates(null), []);
  assert.deepEqual(normalizeTemplates([]), []);
  // 过滤不会原地修改输入
  assert.equal(raw.length, 13);
});

test('bestMatch 只在同一手性的模板里比，左右手绝不互相匹配', () => {
  const tplLeft = createTemplate({ name: '左张握', handedness: 'left', sequence: OPEN_TO_FIST });
  const tplRight = createTemplate({ name: '右张握', handedness: 'right', sequence: OPEN_TO_FIST });

  const asLeft = bestMatch(OPEN_TO_FIST, [tplRight, tplLeft], { handedness: 'left' });
  assert.ok(asLeft);
  assert.equal(asLeft.template.handedness, 'left');
  assert.equal(asLeft.template.id, tplLeft.id);
  assert.ok(asLeft.score > 0.99, `score=${asLeft.score}`);

  const asRight = bestMatch(OPEN_TO_FIST, [tplRight, tplLeft], { handedness: 'right' });
  assert.ok(asRight);
  assert.equal(asRight.template.handedness, 'right');
  assert.equal(asRight.template.id, tplRight.id);

  assert.equal(bestMatch(OPEN_TO_FIST, [tplRight], { handedness: 'left' }), null);
  assert.equal(bestMatch(OPEN_TO_FIST, [tplLeft], { handedness: 'right' }), null);
  assert.equal(bestMatch(OPEN_TO_FIST, [], { handedness: 'left' }), null);
  assert.equal(bestMatch(OPEN_TO_FIST, [tplLeft]), null);
});

test('dtwSubsequence：开口端定位动作起点，非对齐结束不顶到流末尾', () => {
  const PAD = 8;
  const action = moveSeq('open', 'fist', 24);
  const padded = [...IDLE.slice(0, PAD), ...action, ...IDLE.slice(0, PAD)];
  const query = resample(action, 12);

  const hit = dtwSubsequence(query, padded);
  assert.ok(hit.score > 0.9, `score=${hit.score} distance=${hit.distance}`);
  assert.ok(hit.distance < 0.05, `同一动作重采样后距离应很小，实际 ${hit.distance}`);
  assert.ok(hit.startIndex >= 0 && hit.startIndex <= PAD, `startIndex=${hit.startIndex} 应落在动作起点附近`);
  assert.ok(
    hit.endIndex >= PAD + action.length - 2 && hit.endIndex <= PAD + action.length - 1,
    `endIndex=${hit.endIndex} 应落在动作末段（open-end 而非贴边）`,
  );
  assert.ok(hit.endIndex < padded.length - 1, '结束位置早于流末尾');
  assert.ok(Math.abs(distanceToScore(hit.distance) - hit.score) < 1e-12);

  // 起点不同、内容相同 → 起点跟着平移
  const shifted = [...IDLE.slice(0, 20), ...action, ...IDLE.slice(0, 4)];
  const moved = dtwSubsequence(query, shifted);
  assert.ok(moved.score > 0.9, `平移后 score=${moved.score}`);
  assert.ok(moved.startIndex > hit.startIndex, `平移后 startIndex 应变大：${moved.startIndex} vs ${hit.startIndex}`);
});

test('dtwSubsequence：流里没有该动作时分数低', () => {
  const query = resample(OPEN_TO_FIST, 12);
  const quiet = dtwSubsequence(query, IDLE);
  assert.ok(quiet.score < MATCH_THRESHOLD, `score=${quiet.score} distance=${quiet.distance}`);
});

test('dtwSubsequence：空流 / 流不足 2 帧 / 空查询返回哨兵', () => {
  const query = resample(OPEN_TO_FIST, 8);
  const miss = { score: 0, distance: Infinity, endIndex: -1, startIndex: -1 };
  assert.deepEqual(dtwSubsequence(query, []), miss);
  assert.deepEqual(dtwSubsequence(query, [IDLE[0]]), miss);
  assert.deepEqual(dtwSubsequence([], OPEN_TO_FIST), miss);
  // band 只影响对齐带宽，不改变返回结构；同一段序列自比距离为 0
  const identical = dtwSubsequence(OPEN_TO_FIST, OPEN_TO_FIST, { band: 0.5 });
  assert.equal(identical.score, 1);
  assert.equal(identical.distance, 0);
  assert.ok(Number.isFinite(dtwSubsequence(query, OPEN_TO_FIST, { band: 0 }).distance));
});

test('createTemplate 可选 durationMs：合法值写入，缺省不出现该字段', () => {
  const withDuration = createTemplate({ name: '两秒', handedness: 'left', sequence: IDLE, durationMs: 2000 });
  assert.equal(withDuration.durationMs, 2000);
  assert.deepEqual(JSON.parse(JSON.stringify(withDuration)), withDuration);
  const noDuration = createTemplate({ name: '两秒', handedness: 'left', sequence: IDLE });
  assert.ok(!('durationMs' in noDuration), '未提供时不应写入 durationMs');
  assert.ok(!('durationMs' in normalizeTemplates([noDuration])[0]));
  assert.equal(normalizeTemplates([withDuration])[0].durationMs, 2000, 'round-trip 保留 durationMs');
});

test('bestMatch 取最高分模板并返回对应 distance', () => {
  const tplMove = createTemplate({ name: '张握', handedness: 'left', sequence: OPEN_TO_FIST });
  const tplIdle = createTemplate({ name: '张手', handedness: 'left', sequence: IDLE });
  const res = bestMatch(OPEN_TO_FIST, [tplIdle, tplMove], { handedness: 'left' });
  assert.ok(res);
  assert.equal(res.template.name, '张握');
  assert.ok(res.score > 0.99, `score=${res.score}`);
  assert.ok(Math.abs(distanceToScore(res.distance) - res.score) < 1e-12);

  const idleRes = bestMatch(IDLE, [tplMove, tplIdle], { handedness: 'left' });
  assert.ok(idleRes);
  assert.equal(idleRes.template.name, '张手');
});
