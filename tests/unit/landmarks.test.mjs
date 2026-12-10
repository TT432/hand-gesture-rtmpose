import test from 'node:test';
import assert from 'node:assert/strict';

import {
  LM,
  handScale,
  toLocalCoords,
  resolveHandedness,
  handLabelZh,
  lm_is_usable,
  lm_pick_geometry,
} from '../../src/core/landmarks.mjs';
import { computeFingerStates, fingerSignature } from '../../src/core/fingers.mjs';
import { frameFeature } from '../../src/core/motion.mjs';
import { makeHand } from './_fixtures.mjs';

test('LM 索引表与 MediaPipe 21 点一致', () => {
  assert.equal(LM.WRIST, 0);
  assert.equal(LM.THUMB_CMC, 1);
  assert.equal(LM.THUMB_TIP, 4);
  assert.equal(LM.INDEX_MCP, 5);
  assert.equal(LM.MIDDLE_MCP, 9);
  assert.equal(LM.MIDDLE_TIP, 12);
  assert.equal(LM.RING_TIP, 16);
  assert.equal(LM.PINKY_TIP, 20);
  assert.equal(Object.keys(LM).length, 21);
});

test('handScale 为腕到中指 MCP 的三维距离且明显 > 0', () => {
  const lm = makeHand('open');
  const s = handScale(lm);
  assert.ok(Number.isFinite(s));
  assert.ok(s > 0.25 && s < 0.31, `handScale 期望 ~0.28，实际 ${s}`);
  assert.ok(Math.abs(s - 0.28) < 1e-9);
});

test('handScale 退化时用腕到中指指尖兜底且恒 > 0', () => {
  const lm = makeHand('fist').map((p) => ({ ...p }));
  lm[LM.MIDDLE_MCP] = { ...lm[LM.WRIST] };
  const s = handScale(lm);
  assert.ok(s > 0, `退化兜底必须 > 0，实际 ${s}`);
  const tipDist = Math.hypot(
    lm[LM.MIDDLE_TIP].x - lm[LM.WRIST].x,
    lm[LM.MIDDLE_TIP].y - lm[LM.WRIST].y,
    lm[LM.MIDDLE_TIP].z - lm[LM.WRIST].z,
  );
  assert.ok(Math.abs(s - tipDist) < 1e-9);

  const collapsed = makeHand('open').map(() => ({ x: 0.5, y: 0.5, z: 0 }));
  assert.ok(handScale(collapsed) > 0);
});

test('toLocalCoords 返回 63 维 Float32Array，腕为原点、中指 MCP 归一化为 (0,-1,0)', () => {
  const lm = makeHand('open');
  const out = toLocalCoords(lm);
  assert.ok(out instanceof Float32Array);
  assert.equal(out.length, 63);

  assert.ok(Math.abs(out[0]) < 1e-6);
  assert.ok(Math.abs(out[1]) < 1e-6);
  assert.ok(Math.abs(out[2]) < 1e-6);

  const o = LM.MIDDLE_MCP * 3;
  assert.ok(Math.abs(out[o]) < 1e-6, `x=${out[o]}`);
  assert.ok(Math.abs(out[o + 1] + 1) < 1e-6, `y=${out[o + 1]}`);
  assert.ok(Math.abs(out[o + 2]) < 1e-6, `z=${out[o + 2]}`);
});

test('toLocalCoords 对整体平移与尺度缩放不变（未做镜像翻转）', () => {
  const base = makeHand('fist');
  const moved = base.map((p) => ({ x: p.x * 0.6 + 0.13, y: p.y * 0.6 + 0.07, z: p.z * 0.6 - 0.02 }));
  const a = toLocalCoords(base);
  const b = toLocalCoords(moved);
  for (let i = 0; i < a.length; i++) {
    assert.ok(Math.abs(a[i] - b[i]) < 1e-4, `索引 ${i}: ${a[i]} vs ${b[i]}`);
  }
});

test('resolveHandedness 在未镜像输入下翻转标签', () => {
  assert.equal(resolveHandedness('Left', { inputMirrored: false }), 'right');
  assert.equal(resolveHandedness('Left', { inputMirrored: true }), 'left');
  assert.equal(resolveHandedness('Right'), 'left');
  assert.equal(resolveHandedness('Right', { inputMirrored: true }), 'right');
  // 默认 opts 等价于 inputMirrored:false
  assert.equal(resolveHandedness('Left'), 'right');
});

test('resolveHandedness 大小写不敏感并拒绝未知标签', () => {
  assert.equal(resolveHandedness('LEFT'), 'right');
  assert.equal(resolveHandedness('left'), 'right');
  assert.equal(resolveHandedness('  Left  '), 'right');
  assert.equal(resolveHandedness('RIGHT', { inputMirrored: true }), 'right');
  assert.equal(resolveHandedness('right', { inputMirrored: true }), 'right');
  assert.equal(resolveHandedness('Right', { inputMirrored: false }), 'left');
  assert.throws(() => resolveHandedness('unknown'), TypeError);
  assert.throws(() => resolveHandedness(''), TypeError);
});

test('handLabelZh 输出中文手性', () => {
  assert.equal(handLabelZh('left'), '左手');
  assert.equal(handLabelZh('right'), '右手');
  assert.throws(() => handLabelZh('both'), TypeError);
});

test('lm_is_usable 要求 21 点 x/y/z 全为有限数', () => {
  const lm = makeHand('open');
  assert.equal(lm_is_usable(lm), true);
  assert.equal(lm_is_usable(lm.slice(0, 20)), false);
  assert.equal(lm_is_usable(null), false);
  assert.equal(lm_is_usable(undefined), false);
  const broken = lm.map((p) => ({ ...p }));
  broken[LM.INDEX_TIP] = { x: NaN, y: 0.4, z: 0 };
  assert.equal(lm_is_usable(broken), false);
  const arrayStyle = lm.map((p) => [p.x, p.y, p.z]);
  assert.equal(lm_is_usable(arrayStyle), true);
});

test('lm_pick_geometry 优先 world 坐标并标记 coordSpace=world', () => {
  const image = makeHand('open');
  const world = image.map((p) => ({ x: p.x * 0.25, y: p.y * 0.25, z: p.z * 0.25 }));
  const picked = lm_pick_geometry(world, image);
  assert.equal(picked.coordSpace, 'world');
  assert.equal(picked.landmarks, world);
});

test('lm_pick_geometry 缺 worldLandmarks 时回退图像坐标并标记 coordSpace=image', () => {
  const image = makeHand('fist');
  for (const missing of [undefined, null, [], image.slice(0, 5)]) {
    const picked = lm_pick_geometry(missing, image);
    assert.equal(picked.coordSpace, 'image');
    assert.equal(picked.landmarks, image);
  }
  const nanWorld = image.map(() => ({ x: NaN, y: NaN, z: NaN }));
  const picked = lm_pick_geometry(nanWorld, image);
  assert.equal(picked.coordSpace, 'image');
  assert.equal(lm_pick_geometry(undefined, null).coordSpace, 'none');
  assert.equal(lm_pick_geometry(undefined, null).landmarks, null);
});

test('world 米制坐标（整体缩放+平移）下折叠判定与帧特征与图像坐标一致', () => {
  // MediaPipe worldLandmarks 以米为单位、原点在手掌附近；几何量应只依赖比值，与尺度/平移无关。
  for (const pose of ['open', 'fist', 'index']) {
    const image = makeHand(pose);
    const world = image.map((p) => ({ x: p.x * 0.25 + 0.31, y: p.y * 0.25 - 0.12, z: p.z * 0.25 + 0.05 }));
    const picked = lm_pick_geometry(world, image);
    assert.equal(picked.coordSpace, 'world');
    assert.ok(Math.abs(handScale(world) - 0.28 * 0.25) < 1e-9);

    const a = computeFingerStates(image);
    const b = computeFingerStates(picked.landmarks);
    assert.equal(fingerSignature(a), fingerSignature(b), `${pose} 折叠签名应一致`);
    for (const finger of ['thumb', 'index', 'middle', 'ring', 'pinky']) {
      assert.ok(Math.abs(a[finger].curl - b[finger].curl) < 1e-6, `${pose}.${finger} curl 偏差过大`);
    }

    const fa = frameFeature(image);
    const fb = frameFeature(picked.landmarks);
    for (let i = 0; i < fa.length; i += 1) {
      assert.ok(Math.abs(fa[i] - fb[i]) < 1e-4, `${pose} 帧特征索引 ${i} 偏差过大`);
    }
  }
});
