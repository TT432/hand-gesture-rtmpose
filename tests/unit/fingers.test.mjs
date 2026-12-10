import test from 'node:test';
import assert from 'node:assert/strict';

import {
  FINGERS,
  FINGERS_ZH,
  DEFAULT_FOLD_THRESHOLD,
  computeFingerStates,
  foldedCount,
  fingerSignature,
  statesToVector,
  calibrate,
  resetCalibration,
} from '../../src/core/fingers.mjs';
import { LM } from '../../src/core/landmarks.mjs';
import { makeHand } from './_fixtures.mjs';

const FOUR = ['index', 'middle', 'ring', 'pinky'];

test('常量形状正确', () => {
  assert.deepEqual([...FINGERS], ['thumb', 'index', 'middle', 'ring', 'pinky']);
  assert.deepEqual({ ...FINGERS_ZH }, {
    thumb: '拇指',
    index: '食指',
    middle: '中指',
    ring: '无名指',
    pinky: '小指',
  });
  assert.equal(DEFAULT_FOLD_THRESHOLD, 0.5);
});

test('张开手：四指 curl < 0.35、拇指 curl < 0.5、foldedCount 0', () => {
  const states = computeFingerStates(makeHand('open'));
  for (const finger of FOUR) {
    assert.ok(states[finger].curl < 0.35, `${finger} curl=${states[finger].curl}`);
    assert.equal(states[finger].folded, false, `${finger} 不应 folded`);
  }
  assert.ok(states.thumb.curl < 0.5, `thumb curl=${states.thumb.curl}`);
  assert.equal(foldedCount(states), 0);
  assert.equal(fingerSignature(states), '11111');

  for (const finger of FINGERS) {
    assert.ok(states[finger].curl >= 0 && states[finger].curl <= 1, `${finger} curl 越界`);
  }
});

test('握拳：五指全部 folded 且 curl > 0.6、foldedCount 5', () => {
  const states = computeFingerStates(makeHand('fist'));
  for (const finger of FINGERS) {
    assert.equal(states[finger].folded, true, `${finger} 应 folded（curl=${states[finger].curl}）`);
    assert.ok(states[finger].curl > 0.6, `${finger} curl=${states[finger].curl}`);
  }
  assert.equal(foldedCount(states), 5);
  assert.equal(fingerSignature(states), '00000');
});

test('只伸食指：签名 01000、foldedCount 4', () => {
  const states = computeFingerStates(makeHand('index'));
  const sig = fingerSignature(states);
  // 契约的编码是「顺序 thumb→pinky、伸直=1、折叠=0」，故只伸食指为 01000
  assert.equal(sig, '01000');
  assert.equal(sig.indexOf('1'), 1);
  assert.equal(states.index.folded, false);
  for (const finger of ['thumb', 'middle', 'ring', 'pinky']) {
    assert.equal(states[finger].folded, true, `${finger} 应 folded`);
  }
  assert.equal(foldedCount(states), 4);
});

test('张开/握拳/只伸食指 的 foldedCount 分别为 0/5/4', () => {
  assert.equal(foldedCount(computeFingerStates(makeHand('open'))), 0);
  assert.equal(foldedCount(computeFingerStates(makeHand('fist'))), 5);
  assert.equal(foldedCount(computeFingerStates(makeHand('index'))), 4);
});

test('foldThreshold 选项参与 folded 判决', () => {
  const fist = makeHand('fist');
  const loose = computeFingerStates(fist, { foldThreshold: 0.9 });
  assert.equal(loose.index.folded, false, 'curl≈0.88 < 0.9 不应 folded');
  assert.equal(loose.thumb.folded, false);
  const strict = computeFingerStates(makeHand('open'), { foldThreshold: 0 });
  assert.equal(foldedCount(strict), 5, '阈值 0 时所有手指都算折叠');
});

test('statesToVector 输出 thumb→pinky 的 Float32Array(5)', () => {
  const states = computeFingerStates(makeHand('index'));
  const v = statesToVector(states);
  assert.ok(v instanceof Float32Array);
  assert.equal(v.length, 5);
  FINGERS.forEach((finger, i) => {
    assert.ok(Math.abs(v[i] - states[finger].curl) < 1e-6, `${finger} 索引 ${i}`);
  });
});

test('指尖对准摄像头（z 方向折叠）时判定仍稳定', () => {
  // 四指主要沿 z 轴折回：外张角仍在三维下被正确度量
  const lm = makeHand('open');
  const foldInZ = (chain) => {
    const [mcp, pip, dip, tip] = chain;
    lm[pip] = { x: lm[mcp].x, y: lm[mcp].y - 0.02, z: lm[mcp].z - 0.09 };
    lm[dip] = { x: lm[pip].x, y: lm[pip].y - 0.01, z: lm[pip].z + 0.05 };
    lm[tip] = { x: lm[dip].x, y: lm[dip].y - 0.005, z: lm[dip].z - 0.04 };
  };
  foldInZ([LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP]);
  const states = computeFingerStates(lm);
  assert.equal(states.index.folded, true, `index curl=${states.index.curl}`);
  assert.ok(states.index.curl > 0.6, `index curl=${states.index.curl}`);
});

test('computeFingerStates 拒绝非法关键点数组', () => {
  assert.throws(() => computeFingerStates([]), TypeError);
  assert.throws(() => calibrate([]), TypeError);
});

test('张开手五指（含拇指）curl 全部 < 0.35', () => {
  resetCalibration();
  const states = computeFingerStates(makeHand('open'));
  for (const finger of FINGERS) {
    assert.ok(states[finger].curl < 0.35, `${finger} curl=${states[finger].curl}`);
    assert.equal(states[finger].folded, false, `${finger} 不应 folded`);
  }
  assert.equal(fingerSignature(states), '11111');
});

test('关键点塌缩型遮挡：食指 PIP/DIP/TIP 塌到 MCP 3mm 内仍判 folded', () => {
  resetCalibration();
  const lm = makeHand('open');
  const mcp = lm[LM.INDEX_MCP];
  lm[LM.INDEX_PIP] = { x: mcp.x + 0.0015, y: mcp.y - 0.001, z: mcp.z + 0.0012 };
  lm[LM.INDEX_DIP] = { x: mcp.x - 0.0012, y: mcp.y - 0.002, z: mcp.z - 0.001 };
  lm[LM.INDEX_TIP] = { x: mcp.x + 0.0018, y: mcp.y - 0.0018, z: mcp.z - 0.0014 };
  for (const tip of [LM.INDEX_PIP, LM.INDEX_DIP, LM.INDEX_TIP]) {
    const d = Math.hypot(lm[tip].x - mcp.x, lm[tip].y - mcp.y, lm[tip].z - mcp.z);
    assert.ok(d <= 0.003, `塌缩点距 MCP 应 ≤ 3mm，实际 ${d}`);
  }
  const states = computeFingerStates(lm);
  assert.equal(states.index.folded, true, `index curl=${states.index.curl}`);
  assert.ok(states.index.curl >= DEFAULT_FOLD_THRESHOLD, `index curl=${states.index.curl}`);
  // 顺序 thumb→pinky、折叠=0：只有食指折叠即 10111
  assert.equal(fingerSignature(states), '10111');
});

test('遮挡沿可见方向排开（关节夹角≈0）时靠链长塌缩判 folded', () => {
  resetCalibration();
  const lm = makeHand('open');
  const mcp = lm[LM.INDEX_MCP];
  // 指尖被预测成沿可见方向排开：三点共线（关节外张角为 0），只有关节链长度显著变短。
  lm[LM.INDEX_PIP] = { x: mcp.x, y: mcp.y - 0.02, z: mcp.z };
  lm[LM.INDEX_DIP] = { x: mcp.x, y: mcp.y - 0.04, z: mcp.z };
  lm[LM.INDEX_TIP] = { x: mcp.x, y: mcp.y - 0.06, z: mcp.z };
  const states = computeFingerStates(lm);
  assert.equal(states.index.folded, true, `index curl=${states.index.curl}`);
  assert.equal(fingerSignature(states), '10111');
});

test('会话内标定：30 帧张开手不会把张开的手判成折叠', () => {
  resetCalibration();
  try {
    const open = makeHand('open');
    for (let i = 0; i < 30; i += 1) {
      calibrate(open);
      const states = computeFingerStates(open);
      assert.equal(foldedCount(states), 0, `第 ${i} 帧张开手不应有折叠指`);
    }
    const states = computeFingerStates(open);
    assert.equal(fingerSignature(states), '11111');
    for (const finger of FINGERS) {
      assert.ok(states[finger].curl < 0.35, `${finger} 标定后 curl=${states[finger].curl}`);
    }
    // 标定后握拳仍须判折叠（学习值不掩盖真实折叠）
    assert.equal(foldedCount(computeFingerStates(makeHand('fist'))), 5);
  } finally {
    resetCalibration();
  }
});
