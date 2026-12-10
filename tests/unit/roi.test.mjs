import test from 'node:test';
import assert from 'node:assert/strict';

import { expandBox, mapBoxToFrame, chooseRoi, voteGesture } from '../../src/app/roi.mjs';

const FULL = { x: 0, y: 0, w: 1, h: 1 };

function near(actual, expected, eps = 1e-9) {
  assert.ok(Math.abs(actual - expected) <= eps, `${actual} 应≈ ${expected}`);
}

function nearBox(actual, expected, eps = 1e-9) {
  for (const key of ['x', 'y', 'w', 'h']) near(actual[key], expected[key], eps);
}

function inUnit(box) {
  for (const key of ['x', 'y', 'w', 'h']) {
    assert.ok(Number.isFinite(box[key]), `${key} 应有限`);
    assert.ok(box[key] >= 0 && box[key] <= 1, `${key}=${box[key]} 应落在 [0,1]`);
  }
  assert.ok(box.x + box.w <= 1 + 1e-9, '右边不应越界');
  assert.ok(box.y + box.h <= 1 + 1e-9, '下边不应越界');
}

test('expandBox：按 margin 外扩且不改变中心', () => {
  const box = { x: 0.4, y: 0.4, w: 0.2, h: 0.2 };
  nearBox(expandBox(box, 0.35), { x: 0.33, y: 0.33, w: 0.34, h: 0.34 });
  nearBox(expandBox(box), { x: 0.33, y: 0.33, w: 0.34, h: 0.34 }, 1e-12);
  nearBox(expandBox(box, 0), box);
  nearBox(expandBox(box, -0.5), box, 1e-12);
  const grown = expandBox({ x: 0.3, y: 0.2, w: 0.4, h: 0.2 }, 0.5);
  nearBox(grown, { x: 0.1, y: 0.1, w: 0.8, h: 0.4 });
  near(grown.x + grown.w / 2, 0.5);
  near(grown.y + grown.h / 2, 0.3);
});

test('expandBox：越界夹紧到 [0,1]，四角都不溢出', () => {
  const corner = expandBox({ x: 0.02, y: 0.9, w: 0.1, h: 0.08 });
  nearBox(corner, { x: 0, y: 0.872, w: 0.155, h: 0.128 });
  inUnit(corner);
  for (const box of [
    { x: 0, y: 0, w: 0.05, h: 0.05 },
    { x: 0.95, y: 0, w: 0.05, h: 0.1 },
    { x: 0, y: 0.95, w: 0.1, h: 0.05 },
    { x: 0.95, y: 0.95, w: 0.05, h: 0.05 },
    { x: 0.4, y: 0.4, w: 0.9, h: 0.9 },
  ]) {
    inUnit(expandBox(box, 0.35));
  }
});

test('expandBox：非法框回退整帧，不抛错', () => {
  for (const bad of [null, undefined, {}, { x: NaN, y: 0, w: 1, h: 1 }, { x: 0.5, y: 0.5, w: 0, h: 0.2 }, 'nope', 42]) {
    assert.deepEqual(expandBox(bad), FULL, JSON.stringify(bad));
  }
});

test('chooseRoi：三种回退（无 lastBox / 过小 / 过大）都给整帧', () => {
  assert.deepEqual(chooseRoi(null), FULL);
  assert.deepEqual(chooseRoi(undefined), FULL);
  assert.deepEqual(chooseRoi({}), FULL);
  // 过小：短边 0.2 < minSide 0.28
  assert.deepEqual(chooseRoi({ x: 0.4, y: 0.4, w: 0.2, h: 0.2 }), FULL);
  // 放宽 minSide 后同一个框就不再回退
  assert.notDeepEqual(chooseRoi({ x: 0.4, y: 0.4, w: 0.2, h: 0.2 }, { minSide: 0.1 }), FULL);
  // 过大：短边 0.96 > maxSide 0.9
  assert.deepEqual(chooseRoi({ x: 0.02, y: 0.02, w: 0.96, h: 0.96 }), FULL);
});

test('chooseRoi：合法 lastBox 用 expandBox 外扩且短边 ≥ minSide', () => {
  const roi = chooseRoi({ x: 0.3, y: 0.3, w: 0.35, h: 0.4 });
  nearBox(roi, { x: 0.1775, y: 0.16, w: 0.595, h: 0.68 });
  assert.ok(Math.min(roi.w, roi.h) >= 0.28);
  inUnit(roi);
  assert.ok(roi.w >= 0.35 && roi.h >= 0.4, 'ROI 必须包住 lastBox');
  assert.ok(roi.x <= 0.3 && roi.y <= 0.3 && roi.x + roi.w >= 0.65 && roi.y + roi.h >= 0.7, 'ROI 必须覆盖 lastBox 四边');
  // 自定义 minSide 只影响回退判定与短边下限
  const loose = chooseRoi({ x: 0.4, y: 0.4, w: 0.2, h: 0.2 }, { minSide: 0.15 });
  nearBox(loose, expandBox({ x: 0.4, y: 0.4, w: 0.2, h: 0.2 }, 0.35));
  assert.ok(Math.min(loose.w, loose.h) >= 0.15);
});

test('chooseRoi：frameAspect 按像素短边口径判定过小', () => {
  const box = { x: 0.4, y: 0.4, w: 0.2, h: 0.3 };
  assert.deepEqual(chooseRoi(box), FULL, '方形帧下归一化短边 0.2 < 0.28');
  const wide = chooseRoi(box, { frameAspect: 16 / 9 });
  assert.notDeepEqual(wide, FULL, '16:9 帧下像素短边 0.3 ≥ 0.28');
  nearBox(wide, { x: 0.33, y: 0.295, w: 0.34, h: 0.51 });
  assert.ok(Math.min(wide.w * (16 / 9), wide.h) >= 0.28);
  assert.deepEqual(chooseRoi({ x: 0.45, y: 0.45, w: 0.3, h: 0.12 }, { frameAspect: 2 }), FULL);
});

test('mapBoxToFrame：ROI 局部坐标映射回全帧，与手工逆变换往返一致', () => {
  const roi = { x: 0.2, y: 0.1, w: 0.5, h: 0.6 };
  const points = [
    [0, 0],
    [0.5, 0.5],
    [1, 1],
    [0.25, 0.8],
    [0.9, 0.05],
  ];
  for (const [lx, ly] of points) {
    const full = mapBoxToFrame({ x: lx, y: ly }, roi);
    near(full.x, 0.2 + lx * 0.5);
    near(full.y, 0.1 + ly * 0.6);
    // 逆变换回 ROI 局部坐标应与原始点一致
    near((full.x - roi.x) / roi.w, lx);
    near((full.y - roi.y) / roi.h, ly);
  }
  const identity = mapBoxToFrame({ x: 0.3, y: 0.7 }, FULL);
  near(identity.x, 0.3);
  near(identity.y, 0.7);
  // 非法入参按整帧/原点兜底，不抛错
  assert.deepEqual(mapBoxToFrame({}, FULL), { x: 0, y: 0 });
  assert.deepEqual(mapBoxToFrame({ x: 0.5, y: 0.5 }, null), { x: 0.5, y: 0.5 });
  assert.deepEqual(mapBoxToFrame(null, roi), { x: 0.2, y: 0.1 });
});

test('mapBoxToFrame：chooseRoi 的 ROI 上往返保持一致', () => {
  const roi = chooseRoi({ x: 0.3, y: 0.3, w: 0.35, h: 0.4 });
  const local = { x: 0.1, y: 0.9 };
  const full = mapBoxToFrame(local, roi);
  near((full.x - roi.x) / roi.w, local.x);
  near((full.y - roi.y) / roi.h, local.y);
  assert.ok(full.x >= 0 && full.x <= 1 && full.y >= 0 && full.y <= 1, '映射结果仍在全帧内');
});

test('voteGesture：3/5 通过（certain:true）', () => {
  const recent = [
    { name: 'Open_Palm', score: 0.9 },
    { name: 'Open_Palm', score: 0.8 },
    { name: 'Closed_Fist', score: 0.7 },
    { name: 'Open_Palm', score: 0.6 },
    { name: 'Victory', score: 0.5 },
  ];
  assert.deepEqual(voteGesture(recent), { name: 'Open_Palm', score: 0.9, agree: 3, certain: true });
  // 类别分散在窗口里同样计数
  assert.deepEqual(voteGesture([recent[2], recent[0], recent[4], recent[1], recent[3]]), {
    name: 'Open_Palm',
    score: 0.9,
    agree: 3,
    certain: true,
  });
});

test('voteGesture：2/5 不通过（certain:false，取次数最多者）', () => {
  const recent = [
    { name: 'Open_Palm', score: 0.9 },
    { name: 'Closed_Fist', score: 0.7 },
    { name: 'Open_Palm', score: 0.55 },
    { name: 'Victory', score: 0.6 },
    { name: 'Thumb_Up', score: 0.5 },
  ];
  assert.deepEqual(voteGesture(recent), { name: 'Open_Palm', score: 0.9, agree: 2, certain: false });
  // minAgree=2 时同样的窗口就能通过
  assert.equal(voteGesture(recent, { minAgree: 2 }).certain, true);
  // agree 恰好等于 minAgree 才通过，少一次就不通过
  const five = [
    { name: 'Victory', score: 0.9 },
    { name: 'Victory', score: 0.8 },
    { name: 'Victory', score: 0.7 },
    { name: 'None', score: 0 },
    { name: 'None', score: 0 },
  ];
  assert.equal(voteGesture(five).certain, true);
  assert.equal(voteGesture(five, { minAgree: 4 }).certain, false);
});

test('voteGesture：空窗口给 None/0/0/false', () => {
  const empty = { name: 'None', score: 0, agree: 0, certain: false };
  assert.deepEqual(voteGesture([]), empty);
  assert.deepEqual(voteGesture(null), empty);
  assert.deepEqual(voteGesture(undefined), empty);
  assert.deepEqual(voteGesture([null, 'x', 3]), empty);
});

test('voteGesture：并列时取更新的那个', () => {
  const tie = [
    { name: 'Victory', score: 0.6 },
    { name: 'Closed_Fist', score: 0.9 },
  ];
  assert.deepEqual(voteGesture(tie, { minAgree: 2 }), { name: 'Victory', score: 0.6, agree: 1, certain: false });
  assert.equal(voteGesture(tie, { minAgree: 2 }).name, 'Victory');
  assert.equal(voteGesture([...tie].reverse(), { minAgree: 2 }).name, 'Closed_Fist');
  // 三分类并列同样取最新
  const three = [
    { name: 'Thumb_Up', score: 0.5 },
    { name: 'Victory', score: 0.5 },
    { name: 'Closed_Fist', score: 0.5 },
  ];
  assert.equal(voteGesture(three).name, 'Thumb_Up');
  assert.equal(voteGesture(three).certain, false);
  assert.equal(voteGesture(three).agree, 1);
});

test('voteGesture：窗口截断与分数归一', () => {
  const recent = [
    { name: 'Open_Palm', score: 1.4 },
    { name: 'Victory', score: 0.8 },
    { name: 'Open_Palm', score: 0.7 },
    { name: 'Closed_Fist', score: 0.6 },
    { name: 'Closed_Fist', score: 0.55 },
    { name: 'Closed_Fist', score: 0.5 },
    { name: 'Closed_Fist', score: 0.5 },
  ];
  const voted = voteGesture(recent);
  assert.deepEqual(voted, { name: 'Open_Palm', score: 1, agree: 2, certain: false });
  // window=7 时 Closed_Fist 4 次胜出
  assert.deepEqual(voteGesture(recent, { window: 7 }), { name: 'Closed_Fist', score: 0.6, agree: 4, certain: true });
  // 非法分数与空名归一
  assert.deepEqual(voteGesture([{ name: '  ', score: NaN }, { name: 'Open_Palm', score: '0.5' }], { minAgree: 1 }), {
    name: 'None',
    score: 0,
    agree: 1,
    certain: true,
  });
});
