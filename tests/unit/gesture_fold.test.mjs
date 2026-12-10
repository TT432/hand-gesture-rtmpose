import test from 'node:test';
import assert from 'node:assert/strict';

import {
  GESTURE_ZH,
  GESTURE_EXT,
  DEFAULT_MIN_SCORE,
  gestureFoldStates,
  gestureZh,
  foldFromGesture,
} from '../../src/core/gesture_fold.mjs';
import { FINGERS, computeFingerStates, fingerSignature, resetCalibration } from '../../src/core/fingers.mjs';
import { makeHand } from './_fixtures.mjs';

// 表驱动：编码顺序 thumb→pinky、'1' = 伸直（与 fingers.mjs 的 fingerSignature 同口径）。
const CASES = [
  { name: 'Closed_Fist', ext: '00000', extended: [], sig: '00000' },
  { name: 'Open_Palm', ext: '11111', extended: ['thumb', 'index', 'middle', 'ring', 'pinky'], sig: '11111' },
  { name: 'Pointing_Up', ext: '01000', extended: ['index'], sig: '01000' },
  { name: 'Victory', ext: '01100', extended: ['index', 'middle'], sig: '01100' },
  { name: 'Thumb_Up', ext: '10000', extended: ['thumb'], sig: '10000' },
  { name: 'Thumb_Down', ext: '10000', extended: ['thumb'], sig: '10000' },
  { name: 'ILoveYou', ext: '11001', extended: ['thumb', 'index', 'pinky'], sig: '11001' },
];

const ALL_FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'];

function geometricIndex() {
  resetCalibration();
  return computeFingerStates(makeHand('index'));
}

test('常量：GESTURE_ZH 七类中文名 + None，GESTURE_EXT 五位伸直角编码', () => {
  assert.deepEqual({ ...GESTURE_ZH }, {
    Closed_Fist: '握拳',
    Open_Palm: '张掌',
    Pointing_Up: '比 1',
    Victory: '比 V',
    Thumb_Up: '拇指竖',
    Thumb_Down: '拇指下',
    ILoveYou: '我爱你',
    None: '未知',
  });
  assert.deepEqual({ ...GESTURE_EXT }, {
    Closed_Fist: '00000',
    Open_Palm: '11111',
    Pointing_Up: '01000',
    Victory: '01100',
    Thumb_Up: '10000',
    Thumb_Down: '10000',
    ILoveYou: '11001',
  });
  for (const code of Object.values(GESTURE_EXT)) {
    assert.equal(code.length, 5, `编码 ${code} 应覆盖五指`);
    assert.match(code, /^[01]{5}$/);
  }
  assert.equal(DEFAULT_MIN_SCORE, 0.5);
  assert.equal(gestureZh('Thumb_Down'), '拇指下');
  assert.equal(gestureZh('None'), '未知');
  assert.equal(gestureZh('Finger_Gun'), '未知');
});

for (const item of CASES) {
  test(`类别 ${item.name}：五指 folded 与 fingerSignature=${item.sig}`, () => {
    const result = foldFromGesture(item.name, 0.9, geometricIndex());
    assert.equal(result.source, 'gesture');
    assert.equal(result.certain, true);
    assert.equal(result.gestureName, item.name);
    assert.equal(result.gestureScore, 0.9);
    for (const finger of FINGERS) {
      const shouldFold = !item.extended.includes(finger);
      assert.equal(result.states[finger].folded, shouldFold, `${item.name} ${finger} 应 folded=${shouldFold}`);
      // curl 只能是 0/1，不臆造中间态
      assert.equal(result.states[finger].curl, shouldFold ? 1 : 0, `${item.name} ${finger} curl`);
    }
    assert.equal(fingerSignature(result.states), item.sig);
  });
}

test('Thumb_Up：拇指伸直、其余四指全部折叠', () => {
  const result = foldFromGesture('Thumb_Up', 0.87, geometricIndex());
  assert.equal(result.source, 'gesture');
  assert.equal(result.certain, true);
  assert.equal(result.states.thumb.folded, false);
  assert.equal(result.states.thumb.curl, 0);
  for (const finger of ['index', 'middle', 'ring', 'pinky']) {
    assert.equal(result.states[finger].folded, true, `${finger} 应折叠`);
    assert.equal(result.states[finger].curl, 1, `${finger} curl 应为 1`);
  }
  assert.equal(fingerSignature(result.states), '10000');
});

test('Victory：食指+中指伸直、拇指/无名指/小指折叠', () => {
  const result = foldFromGesture('Victory', 0.91, geometricIndex());
  assert.equal(result.source, 'gesture');
  assert.equal(result.certain, true);
  for (const finger of ['index', 'middle']) {
    assert.equal(result.states[finger].folded, false, `${finger} 应伸直`);
    assert.equal(result.states[finger].curl, 0, `${finger} curl 应为 0`);
  }
  for (const finger of ['thumb', 'ring', 'pinky']) {
    assert.equal(result.states[finger].folded, true, `${finger} 应折叠`);
    assert.equal(result.states[finger].curl, 1, `${finger} curl 应为 1`);
  }
  assert.equal(fingerSignature(result.states), '01100');
});

test('大小写/前后空白不影响类别映射', () => {
  for (const variant of ['closed_fist', 'CLOSED_FIST', ' Closed_Fist ']) {
    const result = foldFromGesture(variant, 0.8, geometricIndex());
    assert.equal(result.source, 'gesture', variant);
    assert.equal(result.certain, true, variant);
    assert.equal(result.gestureName, 'Closed_Fist', variant);
    assert.equal(fingerSignature(result.states), '00000', variant);
  }
});

test('score=0.3 低于默认阈值 → 回退几何、certain:false', () => {
  const geo = geometricIndex();
  const result = foldFromGesture('Closed_Fist', 0.3, geo);
  assert.equal(result.source, 'landmarks');
  assert.equal(result.certain, false);
  assert.equal(result.gestureScore, 0.3);
  assert.equal(result.gestureName, 'Closed_Fist');
  assert.equal(result.states, geo, 'states 应原样沿用几何对象');
  for (const finger of FINGERS) {
    assert.equal(result.states[finger].folded, geo[finger].folded, `${finger} folded 应沿用几何`);
    assert.equal(result.states[finger].curl, geo[finger].curl, `${finger} curl 应沿用几何`);
  }
  assert.equal(fingerSignature(result.states), fingerSignature(geo));
});

test('None 类别回退几何且 certain:false（即使 score 很高）', () => {
  const geo = geometricIndex();
  for (const score of [0.99, 0.5, 0]) {
    const result = foldFromGesture('None', score, geo);
    assert.equal(result.source, 'landmarks');
    assert.equal(result.certain, false);
    assert.equal(fingerSignature(result.states), fingerSignature(geo));
  }
});

test('未知类别 / 非法入参不抛错', () => {
  const geo = geometricIndex();
  const unknown = foldFromGesture('Finger_Gun', 0.95, geo);
  assert.equal(unknown.source, 'landmarks');
  assert.equal(unknown.certain, false);
  assert.equal(fingerSignature(unknown.states), fingerSignature(geo));

  for (const bad of [undefined, null, '', 42, {}, 'None']) {
    const result = foldFromGesture(bad, NaN, geo);
    assert.equal(result.source, 'landmarks');
    assert.equal(result.certain, false);
    assert.equal(result.gestureScore, 0);
    assert.equal(fingerSignature(result.states), fingerSignature(geo));
  }
  const empty = foldFromGesture('Victory', 0.9, null);
  assert.equal(empty.source, 'gesture');
  assert.equal(empty.certain, true);
  assert.equal(fingerSignature(empty.states), '01100');
});

test('minScore 选项可放宽/收紧阈值', () => {
  const geo = geometricIndex();
  const loose = foldFromGesture('Victory', 0.3, geo, { minScore: 0.2 });
  assert.equal(loose.source, 'gesture');
  assert.equal(loose.certain, true);
  const tight = foldFromGesture('Victory', 0.9, geo, { minScore: 0.95 });
  assert.equal(tight.source, 'landmarks');
  assert.equal(tight.certain, false);
});

test('不修改传入的几何状态对象', () => {
  const geo = geometricIndex();
  const before = JSON.stringify(geo);
  foldFromGesture('Closed_Fist', 0.9, geo);
  foldFromGesture('Unknown', 0.9, geo);
  assert.equal(JSON.stringify(geo), before);
  assert.equal(geo.source, undefined);
});

test('gestureFoldStates：已知类别给五指、None/未知给 null', () => {
  const fist = gestureFoldStates('Closed_Fist');
  assert.deepEqual(Object.keys(fist), [...FINGERS]);
  for (const finger of ALL_FINGERS) assert.equal(fist[finger].folded, true, `${finger} 握拳应折叠`);
  assert.equal(gestureFoldStates('None'), null);
  assert.equal(gestureFoldStates('nope'), null);
  assert.equal(gestureFoldStates(undefined), null);
});
