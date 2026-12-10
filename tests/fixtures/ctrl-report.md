# 阳性对照实验（带骨架截图 → 伪摄像头）取证

任务：以「用户真实摄像头下已成功检测」的那张带 21 点骨架页面截图为素材，生成 3 个阳性对照 Y4M，
判定上一轮「四个变体全 0 检出」到底是画面不可检出，还是验收链路（伪摄像头→页面→detectForVideo）恒不检出。

## 1. 素材与生成

- 源图：`C:\Users\q2437\.dsh\attachments\v1\objects\6f\6fb0f915380a3805f873db57dc13429020267230b3724b2bcadb917c1cff3d2a`（PNG 360x503，带骨架页面截图）
- 生成器：`tests/fixtures/make_controls.mjs`（仅 node:fs / node:zlib；PNG 解码 + 最近邻放大 + 蓝色骨架近似填补 + BT.601 420 Y4M，150 帧 F30:1）
- 全部 `run_script` 执行，逐项断言 `bytes > 50000` 通过（exitCode 0，304ms）

| 对照 | 尺寸 | 帧 | 字节 | 平均亮度 | 备注 |
|---|---|---|---|---|---|
| ctrl_raw | 360x502 | 150 | 40,662,943 | 153.3 | 源图裁偶数 |
| ctrl_up | 720x1004 | 150 | 162,648,944 | 153.3 | 最近邻 2× |
| ctrl_clean | 720x1004 | 150 | 162,648,944 | 153.1 | ctrl_up 上做蓝像素 3×3 邻域均值填补 |

ctrl_clean 填补统计：蓝色像素 41,364 个，成功替换 9,472 个，**未填 31,892 个（77.1% 残线）**——蓝线芯部 3×3 邻域全蓝、无可用非蓝邻居，故「近似去骨架」只去掉了线缘约 23%。

## 2. 三轮 web_drive 结果（步骤：waitReady 45s → wait 2500 → dumpCards → read #status-text → screenshot）

| 对照 | ready | statusText | 左手卡 | 右手卡 | 检出 | 截图归档 |
|---|---|---|---|---|---|---|
| ctrl_raw | 1 | 未检测到手：请把手掌正对镜头（侧向时无法稳定识别） | 未检测到…折叠 —/5，无匹配 | 同左 | **否** | `_shots/ctrl-ctrl_raw.png` |
| ctrl_up | 1 | 同上 | 同上 | 同上 | **否** | `_shots/ctrl-ctrl_up.png` |
| ctrl_clean | 1 | 同上 | 同上 | 同上 | **否** | `_shots/ctrl-ctrl_clean.png` |

三轮均无「追踪中」、无 curl 数值、无「识别：」，卡片全部停在「未检测到」。

## 3. 佐证：链路是否断在取帧/渲染

第四轮补充（ctrl_raw，加读 `#fps`）：`#fps` = **137 FPS**（后续快照 131 FPS），`ready=1`，
console 无 error/异常，仅 MediaPipe 自身日志（`Graph successfully started running.`、
`landmark_projection_calculator ... NORM_RECT without IMAGE_DIMENSIONS`）与一条 `favicon.ico` 404。
`src/app/main.mjs:277-286` 的 rAF 循环每帧直接对 `<video>` 元素调用 detectForVideo，故 131–137 FPS
说明推理确实逐帧执行、未抛异常。

`tests/fixtures/inspect_shots.mjs` 解码三张归档截图（均 1258x646）：

- 蓝色像素：ctrl_raw 11,569 / ctrl_up 18,134 / ctrl_clean 16,252
- raw_vs_up 差异 184,716 px（22.7%），**差异外接框 [196,32,1193,500] 恰好是页面视频区**
- up_vs_clean 差异 8,144 px（1.0%），同为视频区，且蓝像素数下降

结论：三个素材的画面**确实被伪摄像头送入页面并渲染**（差异只出现在视频区域，且蓝像素数随素材内容变化），
模型输入就是同一个 `<video>`，因此不是「取流断开 / 画面恒黑 / 未渲染」型断点。

## 4. 结论

1. 三档阳性对照**全部 0 检出**，无任何一档出现「追踪中」+ curl 数值。
2. 因 ctrl_raw 也不检出，分辨率（ctrl_up）与骨架涂线（ctrl_clean）都无法被判为差异来源；
   且 ctrl_clean 有 77% 蓝像素未被填补，骨架涂线这一因素**未被公平排除**——要排除需更大半径
   / 迭代膨胀的填补，而不是 3×3 邻域。
3. 从而：本套伪摄像头验收链路**证明不了检测能力**，判定「链路不可信」。注意区分两种「不可信」：
   - 不是管线断点（fps 131–137、ready=1、帧已渲染到视频区、无异常）；
   - 是**缺乏阳性对照**——已知被真实摄像头检测成功的那只静止画面，经伪摄像头送入后 MediaPipe 仍不检出，
     所以「0 检出」无法区分「画面不可检出」与「链路/模型在此环境下不检出」。

## 5. 复现

    node tests/fixtures/make_controls.mjs     # 生成并断言 3 个 Y4M（bytes > 50000）
    # 每轮 web_drive(fakeVideo=tests/fixtures/ctrl_*.y4m, steps=[waitReady,wait,dumpCards,read #status-text,screenshot]) 后：
    node tests/fixtures/collect_shots.mjs     # 归档 _shots/drive-4.png → _shots/ctrl-ctrl_<名>.png
    node tests/fixtures/inspect_shots.mjs     # 解码归档截图，比对蓝像素与差异外接框

未改动：`index.html` / `styles.css` / `src/**` / `vendor/**` / `assets/**`；8848 服务 pid 50812 全程未停。
