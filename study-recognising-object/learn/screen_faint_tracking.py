"""
把 faint_tracking_demo 的追踪器用到真实屏幕上。

和 demo 的区别（demo 写死了很多合成数据才成立的假设，这里都改成了可配置）：
  - 画面尺寸：demo 写死 640x480，这里按截屏区域自动适配
  - 初始化：demo 用阈值 235 找白色图形；这里可以框选目标 (--select)，用 Otsu 阈值在框内找最大轮廓
  - 极性：demo 只能追"比背景亮"的图形；--dark 追"比背景暗"的图形
  - 背景模型：demo 是累计平均（假设背景永远不变）；这里先累计平均，之后转成指数滑动平均，
    能慢慢适应屏幕亮度、轻微内容变化（--bg-rate 控制适应速度）
  - 边界：demo 目标靠近画面边缘就放弃测量；这里搜索窗口越界部分补零，照样测量
  - 初始帧：被图形挡住的背景像素用 inpaint 估计，而不是直接当 0

边缘（轮廓）：每帧都输出目标的边，变透明后也一直有：
  - r["contour"]：初始轮廓 × 当前追踪到的位置/角度。不管多透明都有（完全看不见时靠预测，会慢慢漂）
  - r["edge"]   ：当前帧差分图上实测的边缘。阈值随对比度自适应，大约到 2~5% 不透明度都还能测到；
                  测不到或形状对不上时为 None
  预览窗口里：黄线 = 模型轮廓（橙色 = 正在滑行），绿线 = 实测边缘

两种模式（--mode，默认 auto 自动判断）：
  static：背景静止 —— 记住背景，当前帧减背景找淡目标（上面说的那些）
  motion：背景整体在平移（镜头在动，目标变"透明"后只剩一圈会动的轮廓，背景里还有很多相似的轮廓线干扰）——
          每帧估计背景平移，用上一帧预测当前帧，预测不准的地方 = 不跟着背景走的东西；
          用目标轮廓画成的"轮廓带"模板找它，并把检测分数按时间累积（目标在屏幕上动得慢会叠起来，
          跟着背景快速移动的干扰叠不起来）；转角用极坐标相关估计。准星（绿）和倒计时文字（蓝）按颜色排除。

隐私：截屏只在内存里处理，不写盘、不上传；预览窗口只显示在你自己的屏幕上。
     --selftest 完全不碰屏幕，用合成画面验证追踪器。

用法:
  python screen_faint_tracking.py --selftest                       不截屏，合成数据自检
  python screen_faint_tracking.py                                  自动在屏幕上找沙色背景区域，在里面追踪
  python screen_faint_tracking.py --detect-only                    只找沙色区域并打印坐标，不追踪
  python screen_faint_tracking.py --region X Y W H --select        截取屏幕区域，先框选目标再追踪
  python screen_faint_tracking.py --region X Y W H                 自动找区域内最大的亮色图形
  python screen_faint_tracking.py --region X Y W H --dark          目标比背景暗
  python screen_faint_tracking.py --video 录屏.mp4                 用视频文件代替截屏（离线测试）
  python screen_faint_tracking.py --video 录屏.mp4 --out-video 结果.mp4   存一份带标注的视频
  可选: --mode static|motion 强制模式；--scale 0.4 降低工作分辨率（更快）
  截屏模式默认不开窗口，鼠标会平滑地跟着识别到的图形走（只移动不点击；自己动鼠标暂停 2 秒）。
  --mouse-smooth 0.12 调平滑程度（秒，越大越平滑；0 = 直接跳）
  --show 打开预览窗口；--no-follow 不移动鼠标
  可选: --wait 3 截屏前等 3 秒；--fps 30 限制帧率；--frames N 只跑 N 帧
  在终端按 Ctrl+C 退出（开了 --show 时也可以在预览窗口按 q / Esc）。

注意:
  - 预览窗口不要放在截屏区域里，否则会截到自己（画面递归，背景模型也会被污染）
  - 区域尽量只框住目标活动的范围；里面有滚动、视频、闪烁光标等变化会被当成"信号"
  - 只追踪平移 + 旋转，不处理缩放和形状变化
  - 遮挡：区域里非沙色的大块（滑块条、提示栏等）自动当成遮挡物，预览里染成紫色。
    目标钻到它后面、或一半飘出区域边界时，只用看得到的部分匹配（可见 ≥30% 就能测），不会被拖偏；
    完全看不到时按预测滑行，出来后重新找回。检测不对就加 --no-occluder
  - 坐标输出为屏幕绝对坐标（物理像素）
  - 自动区域：不给 --region 时，整屏截一张，找最大的一块沙色（黄褐色、有一定饱和度）区域，
    取它的外接矩形。颜色范围可用 --sand-hue / --sand-min-sat / --sand-min-val 调；
    找错了就用 --detect-only 看结果，或直接给 --region
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

from faint_tracking_demo import render_mask, rotate_pts



def poly_area_centroid(pts):
    """多边形面积和重心（鞋带公式）。pts: (N,2)。返回 (面积, cx, cy)；面积为 0 时重心取点的平均。"""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    a = cr.sum() / 2.0
    if abs(a) < 1e-9:
        return 0.0, float(x.mean()), float(y.mean())
    return float(abs(a)), float(((x + x1) * cr).sum() / (6 * a)), float(((y + y1) * cr).sum() / (6 * a))

# ---------------------------------------------------------------- tracker
class ScreenFaintTracker:
    ANGLES = np.arange(-6, 7, 2)  # 每帧在预测角度附近尝试的偏移（度）
    RING = 10                     # 图形外圈参考环宽度
    COAST_DAMP = 0.85             # 滑行时每帧速度衰减
    MAX_GROW = 4                  # 丢失后搜索半径最多放大到 (1+MAX_GROW) 倍
    REACQ_AFTER = 3               # 连续丢失几帧后开始全区域重新搜索
    REACQ_EVERY = 3               # 全区域搜索的间隔（帧），省 CPU
    REACQ_SNR = 1.5               # 丢失状态下重新锁定要求的 SNR 倍数（防止锁到纹理上）
    MIN_VISIBLE = 0.3             # 图形可见部分（画面内且没被挡）少于这个比例的位置不参与匹配
    SNR_DROP = 0.4               # 本帧 SNR 掉到近期均值的这个比例以下 -> 怀疑锁到了残影，全区域复查
    COAST_BG = 0.25               # 滑行时预测位置处背景更新速度 = bg_rate × 这个系数

    def __init__(self, frame, box=None, dark=False, thresh=None, search=30,
                 min_snr=6.0, bg_rate=0.02, process_noise=0.05,
                 edge_blur=1.5, edge_min_contrast=0.6, edge_min_iou=0.6, edge_slack=4,
                 occluder=None):
        self.h, self.w = frame.shape
        self.edge_blur, self.edge_min_contrast, self.edge_min_iou = edge_blur, edge_min_contrast, edge_min_iou
        self.edge_slack = edge_slack  # 实测边缘最多偏离模型轮廓几个像素
        self.sign = -1.0 if dark else 1.0
        self.search, self.min_snr, self.bg_rate = search, min_snr, bg_rate

        # 1) 初始化：在框内（或全区域）找最大的亮/暗图形
        g = 255 - frame if dark else frame
        x0, y0, bw, bh = box if box else (0, 0, self.w, self.h)
        roi = g[y0:y0 + bh, x0:x0 + bw]
        if thresh is not None and dark:
            thresh = 255 - thresh  # 用户给的是原图亮度："比 thresh 更暗的算目标"
        if thresh is None:
            # 自动阈值：目标此时应是框内最亮(--dark 时最暗)的东西；
            # 取 "目标亮度" 和 "框边缘背景亮度" 之间、偏向目标的位置，避免把亮纹理并进轮廓
            # （Otsu 在纹理背景上常会把图形和亮斑连成一片）
            border = np.concatenate([roi[0], roi[-1], roi[:, 0], roi[:, -1]])
            lo, hi = np.median(border), np.percentile(roi, 99.5)
            thresh = hi - 0.25 * (hi - lo)
        _, th = cv2.threshold(roi, float(thresh), 255, cv2.THRESH_BINARY)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            raise RuntimeError("初始化失败：没找到目标图形（试试 --select 框选，或调 --thresh / --dark）")
        c = max(cs, key=cv2.contourArea)
        if cv2.contourArea(c) < 30:
            raise RuntimeError("初始化失败：找到的图形太小")
        M = cv2.moments(c)
        cx, cy = M["m10"] / M["m00"] + x0, M["m01"] / M["m00"] + y0
        self.shape = c.reshape(-1, 2).astype(np.float32) + (x0, y0) - (cx, cy)
        self.radius = int(np.linalg.norm(self.shape, axis=1).max()) + 2
        self.deg, self.omega = 0.0, 0.0
        self.lost = 0  # 连续滑行(没测到)的帧数
        self.snr_ema = None  # 近期测量 SNR 的滑动平均
        self._tpl_cache = {}
        self._pref = None    # 极坐标参考（估计转角用）
        self._rot_tpl = None  # 旋转不变模板（全区域重找用）

        # Kalman: 状态 [x, y, vx, vy]，测量 [x, y]
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.kf = kf

        # 背景模型：被图形挡住的部分先用 inpaint 估计，计数为 0（第一次真正看到时直接覆盖）
        f = frame.astype(np.float32)
        cover = self._cover(cx, cy, 0.0)
        self.bg = cv2.inpaint(f, cover.astype(np.uint8), 5, cv2.INPAINT_TELEA)
        self.cnt = np.where(cover, 0, 1).astype(np.float32)

        # 遮挡物（滑块条、提示栏等不透明的东西）：目标钻到它后面时，那部分像素不能当"看到了但没信号"，
        # 而要当"看不到"——否则匹配会被拖偏。和目标本身重叠的连通块剔除（目标自己也不是沙色）
        self.occ = None
        if occluder is not None and occluder.any():
            _, lab = cv2.connectedComponents(occluder.astype(np.uint8), connectivity=8)
            hit = np.unique(lab[cover & occluder])
            occ = occluder & ~np.isin(lab, hit[hit > 0])
            self.occ = occ if occ.any() else None
        # 有效像素：1 = 能看到目标的地方（画面外在 _crop 时自动补 0，也算看不到）
        self.valid = np.ones((self.h, self.w), np.float32)
        if self.occ is not None:
            self.valid[self.occ] = 0
        self._samp = (slice(None, None, 3), slice(None, None, 3))  # 估计整体亮度偏移时的抽样
        self._reacq_cand = None  # 全区域重找到的候选位置，要连续两次一致才认

    # -- helpers
    def _cover(self, cx, cy, deg):
        m = render_mask(self.shape, cx, cy, deg, (self.h, self.w)) > 0
        return cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    def _update_bg(self, frame, cx, cy, deg, exclude=True):
        # exclude=False（滑行时）：预测位置处也更新，否则被挡区域的背景会"过期"，
        # 留下一个图形形状的残影，追踪器会锁到自己的残影上。但只慢慢更新（COAST_BG），
        # 否则还在那里、只是暂时测不到的目标（半出画面、很淡）会很快被吸进背景，之后就找不回了
        cover = self._cover(cx, cy, deg)
        free = ~cover
        rate = np.maximum(1.0 / (self.cnt[free] + 1), self.bg_rate)  # 先累计平均，后指数滑动
        self.bg[free] += rate * (frame[free] - self.bg[free])
        self.cnt[free] += 1
        if not exclude:
            # 从没见过的像素（初始 inpaint 的）直接用当前帧；见过的慢慢更新
            c = self.cnt[cover]
            rate = np.where(c == 0, 1.0, self.bg_rate * self.COAST_BG)
            self.bg[cover] += rate * (frame[cover] - self.bg[cover])
            self.cnt[cover] += 1

    def _template(self, deg):
        key = round(deg % 360, 1)
        if key not in self._tpl_cache:
            if len(self._tpl_cache) > 2000:
                self._tpl_cache.clear()
            s = 2 * (self.radius + self.RING) + 1
            c = s // 2
            inner = render_mask(self.shape, c, c, deg, (s, s))
            outer = cv2.dilate(inner, np.ones((2 * self.RING + 1,) * 2, np.uint8))
            ring = outer - inner
            T = inner / inner.sum() - ring / ring.sum()
            self._tpl_cache[key] = (T.astype(np.float32), float(np.sqrt((T ** 2).sum())), dict(
                inner=inner.astype(np.float32), ring=ring.astype(np.float32),
                n_in=float(inner.sum()), n_ring=float(ring.sum()),
                q_in=float((inner ** 2).sum() / inner.sum()), q_ring=float((ring ** 2).sum() / ring.sum())))
        return self._tpl_cache[key]

    def _rot_template(self):
        """旋转不变模板：模板在 0~360° 上的平均（一个"模糊的圆"）。用来在不知道转角时先找位置。"""
        if self._rot_tpl is None:
            ks = [self._template(d)[2] for d in range(0, 360, 10)]
            inner = np.mean([k["inner"] for k in ks], axis=0)
            ring = np.mean([k["ring"] for k in ks], axis=0)
            T = inner / inner.sum() - ring / ring.sum()
            self._rot_tpl = (T.astype(np.float32), float(np.sqrt((T ** 2).sum())), dict(
                inner=inner.astype(np.float32), ring=ring.astype(np.float32),
                n_in=float(inner.sum()), n_ring=float(ring.sum()),
                q_in=float((inner ** 2).sum() / inner.sum()), q_ring=float((ring ** 2).sum() / ring.sum())))
        return self._rot_tpl

    def _estimate_angle(self, diff, cx, cy):
        """在 (cx,cy) 处估计目标转角（0~360°，相对初始轮廓），不受每帧转多少的限制。

        做法：把差分图和模板都转成极坐标（行 = 角度，列 = 半径），旋转就变成了沿角度方向的平移，
        用 FFT 做一次循环相关就得到 360 个角度各自的匹配度，取最大。每个半径先减均值（只看形状不看亮度），
        按半径加权（外圈像素多）；看不到的像素（画面外 / 遮挡物）不参与。可见太少时返回 None。
        """
        R = self.radius + 2
        flags = cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR
        if self._pref is None:
            s = 2 * R + 1
            m = render_mask(self.shape, s // 2, s // 2, 0.0, (s, s))
            P = cv2.warpPolar(m, (R, 360), (float(s // 2), float(s // 2)), R, flags)
            P = (P - P.mean(axis=0, keepdims=True)) * np.arange(R, dtype=np.float32)[None]
            self._pref = np.conj(np.fft.rfft(P, axis=0))
        Qv = polar(self.valid, cx, cy, R)
        if Qv.mean() < self.MIN_VISIBLE:
            return None
        Q = polar(diff, cx, cy, R)
        mean = (Q * Qv).sum(axis=0, keepdims=True) / np.maximum(Qv.sum(axis=0, keepdims=True), 1e-3)
        Qc = (Q - mean) * Qv
        corr = np.fft.irfft(np.fft.rfft(Qc, axis=0) * self._pref, n=360, axis=0).sum(axis=1)
        k = int(np.argmax(corr))
        y0, y1, y2 = corr[k - 1], corr[k], corr[(k + 1) % 360]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den < 0 else 0.0  # 抛物线插值到小数度
        return (k + off) % 360

    def _angle_set(self, pdeg, th, offsets=None):
        """要尝试的角度：预测角度附近 + 极坐标估计角度附近（两者差得远时）。"""
        offsets = self.ANGLES if offsets is None else offsets
        degs = list(pdeg + offsets)
        if th is not None:
            t = pdeg + ((th - pdeg + 180) % 360 - 180)  # 转到离 pdeg 最近的那一圈
            if abs(t - pdeg) > 4:
                degs += list(t + offsets)
        return degs

    def _snr_map(self, win, V, deg, sigma):
        return self._snr_map_k(win, V, self._template(deg), sigma)

    def _snr_map_k(self, win, V, tpl, sigma):
        """每个位置的匹配 SNR。

        窗口全部可见：和 demo 一样，一次卷积。
        有看不到的像素（画面外 / 遮挡物后面）：只用看得到的像素算
          对比度 = 图形内可见像素均值 - 外圈可见像素均值，噪声也按可见像素数算。
        这样图形被挡掉一半时，信号强度不会跟着掉一半（只是噪声略大），位置也不会被拖偏。
        可见部分少于 MIN_VISIBLE 的位置不算。
        """
        T, gain, k = tpl
        if V is None:
            return cv2.matchTemplate(win, T, cv2.TM_CCORR) / (sigma * gain + 1e-6)
        s_in = cv2.matchTemplate(win, k["inner"], cv2.TM_CCORR)
        s_r = cv2.matchTemplate(win, k["ring"], cv2.TM_CCORR)
        n_in = cv2.matchTemplate(V, k["inner"], cv2.TM_CCORR)
        n_r = cv2.matchTemplate(V, k["ring"], cv2.TM_CCORR)
        ok = (n_in > self.MIN_VISIBLE * k["n_in"]) & (n_r > self.MIN_VISIBLE * k["n_ring"])
        n_in, n_r = np.maximum(n_in, 1.0), np.maximum(n_r, 1.0)
        snr = (s_in / n_in - s_r / n_r) / (sigma * np.sqrt(k["q_in"] / n_in + k["q_ring"] / n_r))
        return np.where(ok, snr, -1e9).astype(np.float32)

    @staticmethod
    def _crop(img, x0, y0, x1, y1):
        """越界部分补 0 的裁剪。"""
        out = np.zeros((y1 - y0, x1 - x0), img.dtype)
        h, w = img.shape
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
        return out

    # -- outline
    def model_contour(self, cx, cy, deg):
        """初始轮廓按当前位姿摆放 -> 屏幕(区域)坐标的边缘点。完全透明时也有。"""
        return rotate_pts(self.shape, deg) + (cx, cy)

    def observe_edge(self, diff, cx, cy, deg, sigma):
        """在差分图上实测当前帧的边缘。

        做法：在目标附近取一块差分图，平滑后用 "环的均值 + 对比度/2" 做阈值
        （对比度 = 图形内均值 - 外圈均值，随透明度自动变小，所以阈值跟着变），
        取和模型轮廓重叠最多的连通块，它的外轮廓就是实测边缘。
        对比度太弱或者形状和模型对不上（IoU 太低）时返回 None，这时只用模型轮廓。
        """
        R = self.radius + self.RING + 4
        x0, y0 = int(round(cx)) - R, int(round(cy)) - R
        size = 2 * R + 1
        d = self._crop(diff, x0, y0, x0 + size, y0 + size)
        inner = render_mask(self.shape, cx - x0, cy - y0, deg, (size, size)) > 0.5
        outer = cv2.dilate(inner.astype(np.uint8), np.ones((2 * self.RING + 1,) * 2, np.uint8)) > 0
        vis = self._crop(self.valid, x0, y0, x0 + size, y0 + size) > 0  # 只比较看得到的部分
        ring = outer & ~inner & vis
        inner = inner & vis
        if inner.sum() < 10 or ring.sum() < 10:
            return None
        ds = cv2.GaussianBlur(d, (0, 0), self.edge_blur)
        ring_mean = float(np.median(ds[ring]))
        contrast = float(np.median(ds[inner])) - ring_mean
        if contrast < self.edge_min_contrast * sigma:
            return None
        # 只在模型轮廓外扩几个像素内找边，避免把旁边的亮纹理连进来
        near = cv2.dilate(inner.astype(np.uint8), np.ones((2 * self.edge_slack + 1,) * 2, np.uint8)) > 0
        bw = ((ds > ring_mean + 0.5 * contrast) & near).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab = cv2.connectedComponents(bw, connectivity=8)
        if n <= 1:
            return None
        overlap = np.bincount(lab[inner], minlength=n)
        overlap[0] = 0
        k = int(np.argmax(overlap))
        blob = lab == k
        iou = (blob & inner).sum() / max((blob | inner).sum(), 1)
        if iou < self.edge_min_iou:
            return None
        cs, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
        return c + (x0, y0)

    # -- main step
    def _window(self, diff, x0, y0, size):
        """取搜索窗口：返回 (win, V, med, sigma)。V=None 表示窗口全部可见（走快速路径）。"""
        V = self._crop(self.valid, x0, y0, x0 + size, y0 + size)
        d = self._crop(diff, x0, y0, x0 + size, y0 + size)
        vis = V > 0
        if vis.sum() < 100:
            return None
        real = d[vis]
        med = float(np.median(real))  # 减掉窗口内整体偏移
        sigma = max(1.4826 * float(np.median(np.abs(real - med))), 0.5)
        win = (d - med) * V
        return win, (None if vis.all() else V), med, sigma

    def _match(self, diff, x0, y0, size, degs):
        """在左上角 (x0,y0)、边长 size 的窗口里按若干角度匹配，返回 ((snr, x, y, deg), med, sigma)。"""
        w = self._window(diff, x0, y0, size)
        if w is None:
            return None, 0.0, 1.0
        win, V, med, sigma = w
        best = None
        for deg in degs:
            T = self._template(deg)[0]
            if win.shape[0] < T.shape[0] or win.shape[1] < T.shape[1]:
                continue
            _, mx, _, loc = cv2.minMaxLoc(self._snr_map(win, V, deg, sigma))
            if best is None or mx > best[0]:
                c = T.shape[0] // 2
                best = (mx, x0 + loc[0] + c, y0 + loc[1] + c, deg)
        return best, med, sigma

    def _global_search(self, diff, pdeg):
        """整个区域重新找，返回 ((snr,x,y,deg), med, sigma)。

        转角未知，所以分三步：旋转不变模板找位置 -> 极坐标估计转角 -> 在那附近用正常模板精确匹配。
        区域四周外扩半个模板，图形一半出画面也能找到。
        """
        P = self.radius + self.RING
        w = self._window(diff, -P, -P, max(self.w, self.h) + 2 * P)
        if w is None:
            return None
        win, V, _, sigma = w
        tpl = self._rot_template()
        _, _, _, loc = cv2.minMaxLoc(self._snr_map_k(win, V, tpl, sigma))
        c = tpl[0].shape[0] // 2
        gx, gy = loc[0] - P + c, loc[1] - P + c
        th = self._estimate_angle(diff, gx, gy)
        half = self.radius + self.RING + max(8, self.radius // 3)
        g, med, sigma = self._match(diff, gx - half, gy - half, 2 * half + 1, self._angle_set(pdeg, th))
        return None if g is None else (g, med, sigma)

    def step(self, frame):
        f = frame.astype(np.float32)
        # 整体亮度偏移（屏幕变暗/变亮）直接加到整幅背景上。只靠指数滑动的话，被目标盖住、
        # 不更新的那块背景会落后于整体亮度，留下一个和目标同形状的"残影"，追踪器会锁在上面
        s = self._samp
        self.bg += float(np.median((f[s] - self.bg[s])[self.valid[s] > 0]))
        diff = self.sign * (f - self.bg)

        px, py = self.kf.predict()[:2, 0]
        pdeg = self.deg + self.omega

        # 预测出了画面（典型：往下飘到底边停住，Kalman 的速度还带着它往外冲）：
        # 不再直接放弃，而是把预测夹回画面内、对应方向速度清零，照样在边上测量
        cpx, cpy = float(np.clip(px, 0, self.w - 1)), float(np.clip(py, 0, self.h - 1))
        if cpx != px or cpy != py:
            st = self.kf.statePre
            st[0, 0], st[1, 0] = cpx, cpy
            if cpx != px:
                st[2, 0] = 0
            if cpy != py:
                st[3, 0] = 0
            self.kf.statePre = st
            px, py = cpx, cpy

        # 丢了几帧后搜索窗口逐渐变大
        half = self.radius + self.RING + self.search * (1 + min(self.lost, self.MAX_GROW))
        # 窗口越界 / 被遮挡的像素算"看不到"，匹配只用看得到的像素（见 _snr_map）
        size = 2 * half + 1
        x0, y0 = int(round(px)) - half, int(round(py)) - half
        # 转角：除了预测角度附近，再用极坐标相关估计一次（一帧转很多度也跟得上）
        th = self._estimate_angle(diff, px, py)
        best, med, sigma = self._match(diff, x0, y0, size, self._angle_set(pdeg, th))
        need =self.min_snr if self.lost == 0 else self.min_snr * self.REACQ_SNR

        # 丢了 REACQ_AFTER 帧以上：每隔几帧在整个区域里重新找一次（角度范围放大）。
        # 全区域候选位置多，偶然高分的机会也多：要求连续两次全区域搜索都落在差不多的位置才认
        if (best is None or best[0] < need) and self.lost >= self.REACQ_AFTER \
                and self.lost % self.REACQ_EVERY == 0:
            g = self._global_search(diff, pdeg)
            if g is not None and g[0][0] >= need:
                c = self._reacq_cand
                gx, gy = g[0][1], g[0][2]
                if c is not None and np.hypot(gx - c[0], gy - c[1]) < 0.5 * self.radius + 3 * self.REACQ_EVERY:
                    if best is None or g[0][0] > best[0]:
                        best, med, sigma = g
                self._reacq_cand = (gx, gy)
            else:
                self._reacq_cand = None

        # SNR 突然大跌（典型：目标一下跳走，初始位置 inpaint 出来的背景和真实背景不一样，
        # 留下一个"残影"；本地窗口只看得到残影）：全区域复查，别处明显更强就跳过去
        if best is not None and best[0] >= need and self.lost == 0 and self.snr_ema is not None \
                and best[0] < self.SNR_DROP * self.snr_ema:
            g = self._global_search(diff, pdeg)
            if g is not None and g[0][0] > 2 * best[0]:
                best, med, sigma = g
                self.lost = 1  # 按"重新锁定"处理：直接跳过去、速度清零

        if best is None or best[0] < need:
            return self._coast(f, px, py, pdeg, best[0] if best else 0.0)

        snr, mx_, my_, mdeg = best
        if self.lost > 0:
            # 重新抓到：直接跳到测量位置，速度清零，不和跑偏的预测做加权平均
            self.kf.statePost = np.array([[mx_], [my_], [0], [0]], np.float32)
            self.kf.errorCovPost = np.eye(4, dtype=np.float32)
            self.omega = 0.0
        else:
            self.kf.correct(np.array([[mx_], [my_]], np.float32))
            d = (mdeg - self.deg + 180) % 360 - 180
            self.omega = 0.7 * self.omega + 0.3 * d
        self.lost = 0
        self._reacq_cand = None
        self.snr_ema = snr if self.snr_ema is None else 0.8 * self.snr_ema + 0.2 * snr
        x, y = self.kf.statePost[:2, 0]
        self.deg = mdeg
        edge = self.observe_edge((diff - med) * self.valid, x, y, self.deg, sigma)
        self._update_bg(f, x, y, self.deg)
        return dict(x=float(x), y=float(y), deg=self.deg, mode="measure", snr=float(snr),
                    contour=self.model_contour(x, y, self.deg), edge=edge)

    def _coast(self, f, px, py, pdeg, snr):
        self.lost += 1
        st = self.kf.statePre.copy()
        st[2:, 0] *= self.COAST_DAMP  # 滑行时速度逐渐衰减，预测不会一路冲出画面
        self.kf.statePost = st
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.omega *= self.COAST_DAMP
        self.deg = pdeg
        self._update_bg(f, px, py, pdeg, exclude=False)
        return dict(x=float(px), y=float(py), deg=pdeg, mode="coast", snr=float(snr),
                    contour=self.model_contour(px, py, pdeg), edge=None)


def polar(img, cx, cy, R):
    """以 (cx,cy) 为中心、半径 R 转极坐标（行 = 360 个角度，列 = 半径）。

    先裁出一块四周补 0 的方窗再转：cv2.warpPolar 在中心靠近图像边缘时会读到图像外面的内存（不是补 0），
    结果里会出现乱七八糟的大数。"""
    x0, y0 = int(np.floor(cx)) - R - 2, int(np.floor(cy)) - R - 2
    size = 2 * R + 5
    win = ScreenFaintTracker._crop(img.astype(np.float32, copy=False), x0, y0, x0 + size, y0 + size)
    return cv2.warpPolar(win, (R, 360), (float(cx - x0), float(cy - y0)), R,
                         cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR)


def draw(frame_gray, trk, r):
    """画目标的边缘：
       黄/橙 细线 = 模型轮廓（初始形状 × 当前位置角度），透明了也一直画
       绿 粗线    = 当前帧实测到的边缘（还能看出来时才有）
    """
    vis = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)
    if getattr(trk, "occ", None) is not None:  # 遮挡物染成紫色，方便确认检测得对不对
        vis[trk.occ] = (0.6 * vis[trk.occ] + 0.4 * np.array([200, 0, 200])).astype(np.uint8)
    color = (0, 255, 255) if r["mode"] == "measure" else (0, 140, 255)
    sh = 4  # 亚像素画线
    pts = np.round(r["contour"] * (1 << sh)).astype(np.int32)
    cv2.polylines(vis, [pts], True, color, 1, cv2.LINE_AA, shift=sh)
    if r.get("edge") is not None:
        e = np.round(r["edge"] * (1 << sh)).astype(np.int32)
        cv2.polylines(vis, [e], True, (0, 255, 0), 2, cv2.LINE_AA, shift=sh)
    cv2.circle(vis, (int(round(r["x"])), int(round(r["y"]))), 2, color, -1)
    tag = "edge" if r.get("edge") is not None else "model"
    cv2.putText(vis, f"{r['mode']} snr={r['snr']:.1f} outline={tag}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return vis


# ---------------------------------------------------------------- motion mode（背景在平移）
class MotionFaintTracker:
    """背景整体在平移（镜头在动）时用的追踪器。

    静态背景模型在这里完全失效（背景一直在变）。改用运动：
      1) 每帧估计背景整体平移 d（低分辨率相位相关；置信度低时用模板匹配兜底；再在工作分辨率上细化）
      2) 用上一帧按 d 平移去预测当前帧，预测不准的地方（残差）= 不跟着背景走的东西
         目标（哪怕已经透明到只剩一圈轮廓）在残差里会显出它的轮廓
      3) 用"轮廓带"模板（目标轮廓画成一条带）在残差上做匹配；转角同样用极坐标估计
    准星（绿色）和倒计时文字（蓝色发光）按颜色排除；重复帧（画面没刷新）直接跳过。
    坐标都在工作分辨率下；run 时会换算回屏幕坐标。
    """
    ANGLES = np.arange(-6, 7, 2)
    BAND = 3          # 轮廓带半宽（px）
    SURR = 8          # 轮廓带两侧参考区宽度（px）
    MIN_VISIBLE = 0.3
    COAST_DAMP = 0.7  # 丢了以后速度很快衰减，预测停在丢失的地方附近，不会越漂越远
    MAX_SPEED = 0.12  # 目标每帧最多移动多少（单位：目标半径），用来判断丢失后的跳转"走不走得到"
    MAX_GROW = 4
    REACQ_AFTER = 3
    REACQ_EVERY = 3
    REACQ_SNR = 1.5
    ALPHA = 0.8       # 累积检测图的时间平滑系数（越大越稳、反应越慢）
    MC_ACCUM = True   # 累积时按目标预测速度做运动补偿
    REFINE_ANGLES = np.array([-3, 0, 3])  # 细化时在候选角度附近试的偏移（度）
    TPL_STEP = 1.0    # 模板按多少度缓存
    N_SEG = 8         # 轮廓分成几段
    SEG_KEEP = 0.7    # 定位时只用得分最好的这么多比例的段（被挡住的段不拖累定位）
    SEG_VIS = 1.5     # 某段这一帧的 SNR 至少要这么高才算"看见了"
    SEG_SHOW_VISIBLE = 0.6  # 某段至少这么大比例的像素看得到，才可能算"看见了"
    ROBUST_SEG = True # 用分段稳健定位
    STATIC_PROTECT_TARGET = False  # 识别"屏幕上固定不动的东西"时，目标附近是否不算（实测不保护更好）
    BRIGHT_CONTRAST = 35.0         # 目标内部比外圈亮这么多（灰度）就算"还明显看得见"
    WHITE_V, WHITE_S = 200, 60     # 白色阶段抠图：亮度 ≥ WHITE_V、饱和度 ≤ WHITE_S 算"白"
    STATIC_MODE = "exclude"        # 屏幕上固定不动的东西：exclude = 不参与识别；unwarp = 残差不平移直接比；off = 不处理
    ACC_MIN = 3.0     # 累积图上峰值低于这个（单位：整幅图分数的标准差）就当没测到

    def __init__(self, bgr, box=None, search=40, min_snr=5.0, process_noise=0.5, follow_bg=False):
        self.h, self.w = bgr.shape[:2]
        self.follow_bg = follow_bg  # True: 目标在"世界"里，跟着背景一起被平移；False: 目标固定在屏幕上
        self.search, self.min_snr = search, min_snr
        # 初始化：目标此时是白色（亮、饱和度低）。倒计时文字偏蓝（饱和度高），不会被选中
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] >= 215) & (hsv[..., 1] <= 50)).astype(np.uint8)
        x0, y0, bw, bh = box if box else (0, 0, self.w, self.h)
        roi = np.zeros_like(m)
        roi[y0:y0 + bh, x0:x0 + bw] = m[y0:y0 + bh, x0:x0 + bw]
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs or cv2.contourArea(max(cs, key=cv2.contourArea)) < 50:
            raise RuntimeError("初始化失败：没找到白色目标（试试 --select 框选）")
        c = max(cs, key=cv2.contourArea)
        M = cv2.moments(c)
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        self.shape = c.reshape(-1, 2).astype(np.float32) - (cx, cy)
        self.radius = int(np.linalg.norm(self.shape, axis=1).max()) + 2
        self.deg, self.omega = 0.0, 0.0
        self.lost = 0
        self._reacq_cand = None
        self._tpl_cache, self._pref, self._rot_tpl = {}, None, None
        self.A, self._T2, self._jump_cand = None, None, None
        self._seg_cache = {}
        self.seg_idx = self._split_segments(self.N_SEG)
        import collections
        self.seg_hist = collections.deque(maxlen=3)
        self.ext_mask = None
        self.size_hist = collections.deque(maxlen=9)
        self.static_ema = None
        self._hw = None
        self.last_meas = (cx, cy)

        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * process_noise
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.kf = kf

        self.prev = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.prev_hud = self._hud_mask(hsv)
        self.res_typ = None   # 背景对齐后残差的典型值（判断平移估计是否失败）
        self.d = (0.0, 0.0)
        self.last = dict(x=cx, y=cy, deg=0.0, mode="measure", snr=0.0,
                         contour=self.model_contour(cx, cy, 0.0), edge=None, d=(0.0, 0.0))
        self.valid = None

    # -- 画面里不属于背景、也不是目标的东西
    @staticmethod
    def _hud_mask(hsv):
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        green = (h >= 35) & (h <= 90) & (s >= 80) & (v >= 80)        # 准星
        blue = (h >= 85) & (h <= 130) & (s >= 40) & (v >= 120)       # 倒计时文字的蓝色光晕
        m = (green | blue).astype(np.uint8)
        return cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0

    # -- 背景整体平移
    def _global_shift(self, prev, cur, hud):
        a, b = prev.copy(), cur.copy()
        a[self.prev_hud] = a.mean()
        b[hud] = b.mean()
        a2 = cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        b2 = cv2.resize(b, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        hw = cv2.createHanningWindow((a2.shape[1], a2.shape[0]), cv2.CV_32F)
        (dx, dy), r = cv2.phaseCorrelate(a2, b2, hw)
        cand = [(dx * 2, dy * 2)]
        if r < 0.3:
            # 相位相关失败（偶尔发生）：低分辨率上直接模板匹配找平移
            R = 40
            H2, W2 = b2.shape
            if H2 > 2 * R + 20 and W2 > 2 * R + 20:
                res = cv2.matchTemplate(a2, b2[R:H2 - R, R:W2 - R], cv2.TM_CCOEFF_NORMED)
                _, _, _, loc = cv2.minMaxLoc(res)
                cand.append(((R - loc[0]) * 2, (R - loc[1]) * 2))
        best = None
        for d in cand:
            # 工作分辨率上细化
            pa = self._warp(a, d)
            # 只在中间一块上细化（相位相关的耗时和面积成正比）
            H_, W_ = b.shape
            ch, cw = min(H_, 320), min(W_, 480)
            y0_, x0_ = (H_ - ch) // 2, (W_ - cw) // 2
            if self._hw is None or self._hw.shape != (ch, cw):
                self._hw = cv2.createHanningWindow((cw, ch), cv2.CV_32F)
            (ex, ey), _ = cv2.phaseCorrelate(pa[y0_:y0_ + ch, x0_:x0_ + cw], b[y0_:y0_ + ch, x0_:x0_ + cw], self._hw)
            if abs(ex) < 3 and abs(ey) < 3:
                d = (d[0] + ex, d[1] + ey)
            rm = self._resid_med(a, b, d)
            if best is None or rm < best[1]:
                best = (d, rm)
        return best

    def _warp(self, img, d):
        M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
        return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)

    def _resid_med(self, a, b, d):
        m = int(max(abs(d[0]), abs(d[1]))) + 4
        if 2 * m + 8 >= min(a.shape):  # 平移比画面还大（比如画面切到了别的界面）：当作失败
            return float("inf")
        r = np.abs(b - self._warp(a, d))[m:-m:2, m:-m:2]
        return float(np.median(r))

    # -- 模板：目标轮廓画成一条带
    def _band_masks(self, deg, size):
        c = size // 2
        p = rotate_pts(self.shape, deg) + (c, c)
        band = np.zeros((size, size), np.uint8)
        cv2.polylines(band, [np.round(p).astype(np.int32)], True, 1, 2 * self.BAND + 1, cv2.LINE_AA)
        band = band.astype(np.float32)
        near = cv2.dilate(band, np.ones((2 * self.SURR + 1,) * 2, np.uint8))
        return band, np.clip(near - band, 0, 1)

    def _make_tpl(self, inner, ring):
        T = inner / inner.sum() - ring / ring.sum()
        return (T.astype(np.float32), float(np.sqrt((T ** 2).sum())), dict(
            inner=inner.astype(np.float32), ring=ring.astype(np.float32),
            n_in=float(inner.sum()), n_ring=float(ring.sum()),
            q_in=float((inner ** 2).sum() / inner.sum()), q_ring=float((ring ** 2).sum() / ring.sum())))

    def _template(self, deg):
        # 按 1° 缓存（角度是连续变化的，按 0.1° 缓存几乎每帧都要重画模板，很费时间）
        q = self.TPL_STEP
        key = round(round(deg / q) * q % 360, 3)
        if key not in self._tpl_cache:
            if len(self._tpl_cache) > 4000:
                self._tpl_cache.clear()
            size = 2 * (self.radius + self.BAND + self.SURR) + 1
            self._tpl_cache[key] = self._make_tpl(*self._band_masks(float(key), size))
        return self._tpl_cache[key]

    def _rot_template(self):
        if self._rot_tpl is None:
            size = 2 * (self.radius + self.BAND + self.SURR) + 1
            ms = [self._band_masks(d, size) for d in range(0, 360, 10)]
            self._rot_tpl = self._make_tpl(np.mean([m[0] for m in ms], 0), np.mean([m[1] for m in ms], 0))
        return self._rot_tpl

    # 复用静态版的匹配 / 极坐标 / 角度候选（只依赖上面几个方法和属性）
    _snr_map = ScreenFaintTracker._snr_map
    _snr_map_k = ScreenFaintTracker._snr_map_k
    _crop = staticmethod(ScreenFaintTracker._crop)
    _window = ScreenFaintTracker._window
    _match = ScreenFaintTracker._match
    _angle_set = ScreenFaintTracker._angle_set
    model_contour = ScreenFaintTracker.model_contour

    def _estimate_angle(self, E, cx, cy):
        R = self.radius + self.BAND + 2
        flags = cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR
        if self._pref is None:
            size = 2 * R + 1
            band, _ = self._band_masks(0.0, size)
            P = cv2.warpPolar(band, (R, 360), (float(size // 2),) * 2, R, flags)
            P = (P - P.mean(axis=0, keepdims=True)) * np.arange(R, dtype=np.float32)[None]
            self._pref = np.conj(np.fft.rfft(P, axis=0))
        Qv = polar(self.valid, cx, cy, R)
        if Qv.mean() < self.MIN_VISIBLE:
            return None
        Q = polar(E, cx, cy, R)
        mean = (Q * Qv).sum(axis=0, keepdims=True) / np.maximum(Qv.sum(axis=0, keepdims=True), 1e-3)
        corr = np.fft.irfft(np.fft.rfft((Q - mean) * Qv, axis=0) * self._pref, n=360, axis=0).sum(axis=1)
        k = int(np.argmax(corr))
        y0, y1, y2 = corr[k - 1], corr[k], corr[(k + 1) % 360]
        den = y0 - 2 * y1 + y2
        return (k + (0.5 * (y0 - y2) / den if den < 0 else 0.0)) % 360

    def _global_search(self, E, pdeg):
        P = self.radius + self.BAND + self.SURR
        w = self._window(E, -P, -P, max(self.w, self.h) + 2 * P)
        if w is None:
            return None
        win, V, _, sigma = w
        tpl = self._rot_template()
        _, _, _, loc = cv2.minMaxLoc(self._snr_map_k(win, V, tpl, sigma))
        c = tpl[0].shape[0] // 2
        gx, gy = loc[0] - P + c, loc[1] - P + c
        th = self._estimate_angle(E, gx, gy)
        half = P + max(8, self.radius // 3)
        g, med, sigma = self._match(E, gx - half, gy - half, 2 * half + 1, self._angle_set(pdeg, th))
        return None if g is None else (g, med, sigma)

    # -- main step
    def step(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hud = self._hud_mask(hsv)
        if self.ext_mask is not None:  # 外部告诉我们要忽略的地方（比如自己画在屏幕上的描边）
            hud = hud | self.ext_mask
        cur = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if float(np.mean(np.abs(cur[::4, ::4] - self.prev[::4, ::4]))) < 0.5:
            r = dict(self.last)
            r["mode"] = "dup"  # 画面没刷新：什么都不做
            return r

        d, rm = self._global_shift(self.prev, cur, hud)
        self.d = d
        bad_shift = self.res_typ is not None and rm > 3 * self.res_typ
        if not bad_shift:
            self.res_typ = rm if self.res_typ is None else 0.9 * self.res_typ + 0.1 * rm

        # 残差：上一帧按背景平移后预测当前帧，预测不准的地方
        res = np.abs(cur - self._warp(self.prev, d))
        res = cv2.GaussianBlur(res, (0, 0), 1.2)
        valid = np.ones((self.h, self.w), np.float32)
        mx, my = int(abs(d[0])) + 3, int(abs(d[1])) + 3
        valid[:my], valid[self.h - my:], valid[:, :mx], valid[:, self.w - mx:] = 0, 0, 0, 0
        valid[hud | (self._warp(self.prev_hud.astype(np.float32), d) > 0.5)] = 0
        # 屏幕上固定不动的东西（播放器进度条、按钮、灰条……）：背景在动，它们不动，
        # 它们的边每帧都会在残差里出现在同一位置，累积起来比目标还强，会把追踪器吸过去。
        # 背景在动时连续几帧都没变的像素就当成这种东西排除掉（目标附近不排除，免得把静止的目标也排除了）
        if self.STATIC_MODE != "off" and np.hypot(d[0], d[1]) > 1.5:
            still = (cv2.GaussianBlur(np.abs(cur - self.prev), (0, 0), 1.0) < 2.5).astype(np.float32)
            self.static_ema = still if self.static_ema is None else 0.7 * self.static_ema + 0.3 * still
        if self.static_ema is not None:
            stat = cv2.dilate((self.static_ema > 0.6).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            # 目标还明显看得见（白色、和周围亮度差很大）时，它自己可能就是"固定在屏幕上不动"的（倒计时阶段），
            # 不能把它当成界面元素排除掉，否则追踪器看不到它、会按惯性滑走
            if self.STATIC_PROTECT_TARGET or self._target_contrast(cur) > self.BRIGHT_CONTRAST:
                prot = np.zeros(stat.shape, np.uint8)
                cv2.circle(prot, (int(round(self.last["x"])), int(round(self.last["y"]))), int(1.3 * self.radius), 1, -1)
                stat &= prot == 0
            if self.STATIC_MODE == "exclude":
                valid[stat] = 0      # 固定不动的地方直接不参与（看不到 ≠ 没信号）
            else:
                # 残差改成"不平移直接比"：它们自己和自己比 ≈ 0
                res = np.where(stat, cv2.GaussianBlur(np.abs(cur - self.prev), (0, 0), 1.2), res)
        self.valid = valid
        too_little = valid.mean() < 0.2   # 画面几乎全被排除（比如切到了别的界面）：这一帧不测
        base = (float(np.median(res[valid > 0])) if not too_little else 1.0) + 1e-3
        E = (res / base) * valid           # 背景处 ≈ 1，目标轮廓处明显更大
        self.prev, self.prev_hud = cur, hud
        bad_shift = bad_shift or too_little

        # 背景也跟着屏幕走：目标一般和背景一起被平移（它在"世界"里），所以预测先加上背景平移
        if self.follow_bg:
            st = self.kf.statePost.copy()
            st[0, 0] += d[0]
            st[1, 0] += d[1]
            self.kf.statePost = st
        self.kf.predict()
        st = self.kf.statePre
        m = float(self.radius)
        for j, hi in ((0, self.w - 1), (1, self.h - 1)):
            v = float(np.clip(st[j, 0], -m, hi + m))
            if v != st[j, 0]:
                st[j, 0], st[j + 2, 0] = v, 0.0
        self.kf.statePre = st
        px, py = float(st[0, 0]), float(st[1, 0])
        pdeg = self.deg + self.omega

        # 0) 白色阶段：图形还是白的，直接把它抠出来，用它真实的边定位、画描边（不靠模板去套）
        wb = self._white_blob(hsv, px, py, pdeg)
        if wb is not None:
            return self._measure_white(wb, d, E, valid)

        if bad_shift:
            return self._coast(px, py, pdeg, 0.0, d)

        # 1) 累积检测图：每帧用旋转不变的轮廓带模板在整幅残差上算分数，按时间滑动平均。
        #    目标在屏幕上动得慢，分数一帧帧叠起来；残差里的杂线来自背景纹理、跟着背景快速移动，叠不起来
        A = self._accumulate(E, valid)
        # 门限范围不随丢失时间变大：丢失时范围一大，弱的杂峰就会落进来被直接认成目标。
        # 范围外的峰一律走下面"远处跳转"的规则（分数更高 + 连续两次位置一致）
        gate = int(0.6 * self.radius)  # 目标每帧只动几个像素，范围太大会把旁边的干扰峰圈进来
        a_loc, lx, ly = self._peak(A, px, py, gate)
        a_glb, gx, gy = self._peak(A, None, None, None)

        cand = None
        if a_loc >= self.ACC_MIN * (1.0 if self.lost == 0 else 1.15):
            cand = (lx, ly, a_loc)
        # 2) 远处的峰明显更强、且连续两次在差不多的位置 -> 认为跟错了 / 目标重新出现，跳过去
        far = np.hypot(gx - px, gy - py) > gate
        # 丢了以后，跳过去的地方必须"走得到"：离最后一次测到的位置不能超过 范围 + 最大速度 × 丢失帧数。
        # 目标贴着画面底边、暂时看不见时，远处的干扰峰再强也不能跳
        lx0, ly0 = self.last_meas
        reach = gate + self.MAX_SPEED * self.radius * self.lost
        reachable = self.lost == 0 or np.hypot(gx - lx0, gy - ly0) <= reach
        if far and reachable and a_glb >= max(self.ACC_MIN + 1.0, 1.3 * (a_loc if cand else 0.0)):
            c = self._jump_cand
            if c is not None and np.hypot(gx - c[0], gy - c[1]) < self.radius / 2:
                cand = (gx, gy, a_glb)
                self.lost = max(self.lost, 1)  # 按"重新锁定"处理
            self._jump_cand = (gx, gy)
        else:
            self._jump_cand = None
        if cand is None:
            return self._coast(px, py, pdeg, a_loc, d)

        # 3) 在当前帧残差上，用带方向的轮廓模板在峰附近细化位置和转角
        cx_, cy_, score = cand
        th = self._estimate_angle(E, cx_, cy_)
        half = self.radius + self.BAND + self.SURR + max(6, self.radius // 5)
        ref, _, _ = self._match(E, int(round(cx_)) - half, int(round(cy_)) - half, 2 * half + 1,
                                self._angle_set(pdeg, th, self.REFINE_ANGLES))
        mdeg = pdeg if th is None else th
        mx_, my_ = cx_, cy_
        if ref is not None and np.hypot(ref[1] - cx_, ref[2] - cy_) < self.radius / 3:
            mx_, my_, mdeg = ref[1], ref[2], ref[3]
        seg_snr = None
        if self.ROBUST_SEG:
            rs = self._refine_segments(E, mx_, my_, mdeg, max(3, self.radius // 8))
            if rs is not None:
                mx_, my_, seg_snr = rs
        self._seg_vote(seg_snr)
        snr = score
        if self.lost > 0:
            self.kf.statePost = np.array([[mx_], [my_], [0], [0]], np.float32)
            self.kf.errorCovPost = np.eye(4, dtype=np.float32)
            self.omega = 0.0
        else:
            self.kf.correct(np.array([[mx_], [my_]], np.float32))
            self.omega = 0.7 * self.omega + 0.3 * ((mdeg - self.deg + 180) % 360 - 180)
        self.lost = 0
        self._reacq_cand = None
        x, y = self.kf.statePost[:2, 0]
        self.last_meas = (float(x), float(y))
        self.deg = mdeg
        self.last = dict(x=float(x), y=float(y), deg=self.deg, mode="measure", snr=float(snr),
                         contour=self.model_contour(x, y, self.deg), edge=None, d=d,
                         segments=self._segments_out(x, y, self.deg, self._seg_seen()))
        return self.last

    # -- 分段
    def _split_segments(self, k):
        """按弧长把轮廓点平均分成 k 段，返回每段的点下标（相邻段共用端点，画出来是连着的）。"""
        p = self.shape
        n = len(p)
        seglen = np.hypot(*(np.roll(p, -1, axis=0) - p).T)
        cum = np.concatenate([[0], np.cumsum(seglen)])
        total = cum[-1]
        cuts = [int(np.searchsorted(cum, total * j / k)) for j in range(k + 1)]
        out = []
        for j in range(k):
            a, b = cuts[j], max(cuts[j + 1], cuts[j] + 1)
            out.append(np.arange(a, b + 1) % n)
        return out

    def _seg_masks(self, deg):
        """每段的轮廓带和它外侧/内侧的参考区（模板坐标），按 1° 缓存。"""
        key = int(round(deg)) % 360
        if key not in self._seg_cache:
            size = 2 * (self.radius + self.BAND + self.SURR) + 1
            c = size // 2
            p = rotate_pts(self.shape, float(key)) + (c, c)
            full = np.zeros((size, size), np.uint8)
            cv2.polylines(full, [np.round(p).astype(np.int32)], True, 1, 2 * self.BAND + 1)
            out = []
            for idx in self.seg_idx:
                band = np.zeros((size, size), np.uint8)
                cv2.polylines(band, [np.round(p[idx]).astype(np.int32)], False, 1, 2 * self.BAND + 1)
                near = cv2.dilate(band, np.ones((2 * self.SURR + 1,) * 2, np.uint8))
                sur = (near > 0) & (full == 0)
                b, su = band.astype(np.float32), sur.astype(np.float32)
                out.append((b, su, float(b.sum()), float(su.sum())))
            self._seg_cache[key] = out
        return self._seg_cache[key]

    def _refine_segments(self, E, cx, cy, deg, R):
        """分段稳健定位：在 (cx,cy) 附近 ±R 内，每段单独算 SNR（只用看得到的像素），
        取得分最好的 SEG_KEEP 比例的段的平均值当总分。被挡住/看不到的段不会把位置拖偏。
        返回 (x, y, 每段 SNR（看不到的为 nan）)；算不了返回 None。"""
        masks = self._seg_masks(deg)
        size = masks[0][0].shape[0]
        half = size // 2 + R
        x0, y0 = int(round(cx)) - half, int(round(cy)) - half
        w = self._window(E, x0, y0, 2 * half + 1)
        if w is None:
            return None
        win, V, _, sigma = w
        if V is None:
            V = np.ones_like(win)
        maps, fracs = [], []
        for band, sur, nb0, ns0 in masks:
            if nb0 < 3 or ns0 < 3:
                continue
            sb = cv2.matchTemplate(win, band, cv2.TM_CCORR)
            ss = cv2.matchTemplate(win, sur, cv2.TM_CCORR)
            nb = cv2.matchTemplate(V, band, cv2.TM_CCORR)
            ns = cv2.matchTemplate(V, sur, cv2.TM_CCORR)
            ok = (nb > self.MIN_VISIBLE * nb0) & (ns > self.MIN_VISIBLE * ns0)
            nb, ns = np.maximum(nb, 1.0), np.maximum(ns, 1.0)
            snr = (sb / nb - ss / ns) / (sigma * np.sqrt(1.0 / nb + 1.0 / ns))
            maps.append(np.where(ok, snr, np.nan))
            fracs.append(nb / nb0)
        if len(maps) < 3:
            return None
        M = np.stack(maps)                                  # (段, h, w)
        srt = -np.sort(-np.where(np.isfinite(M), M, -np.inf), axis=0)
        kk = max(2, int(np.ceil(self.SEG_KEEP * len(maps))))
        top = srt[:kk]
        fin = np.isfinite(top)
        cnt = fin.sum(axis=0)
        comb = np.where(cnt >= 3, np.where(fin, top, 0).sum(axis=0) / np.maximum(cnt, 1), -np.inf)
        if not np.isfinite(comb).any():
            return None
        iy, ix = np.unravel_index(int(np.argmax(comb)), comb.shape)
        snr = M[:, iy, ix].copy()
        snr[np.array([fr[iy, ix] for fr in fracs]) < self.SEG_SHOW_VISIBLE] = np.nan  # 大半被挡住的段不算"看见"
        return x0 + ix + size // 2, y0 + iy + size // 2, snr

    def _seg_vote(self, snr):
        """这一帧每段看没看见：看不到（画面外/被挡/被排除）→ 没看见；否则 SNR 要过绝对门槛，
        而且不低于同一帧其他段中位数的 25%（分数的量级随目标淡不淡变化很大，所以用相对标准）。"""
        n = len(self.seg_idx)
        if snr is None:
            now = np.zeros(n, bool)
        else:
            fin = np.isfinite(snr)
            lvl = float(np.median(snr[fin])) if fin.any() else 0.0
            now = fin & (np.nan_to_num(snr, nan=-1e9) > max(self.SEG_VIS, 0.25 * lvl))
        self.seg_hist.append(now)

    def _seg_seen(self):
        """最近 3 帧里至少 2 帧看见才算看见（防止闪烁）。"""
        return np.mean(np.array(self.seg_hist), axis=0) >= 0.5 if self.seg_hist else np.zeros(len(self.seg_idx), bool)

    def _segments_out(self, x, y, deg, seen):
        """输出给描边层：每段的点（工作坐标）和"看没看见"。"""
        p = self.model_contour(x, y, deg)
        return [(p[idx], bool(v)) for idx, v in zip(self.seg_idx, seen)]

    def _white_blob(self, hsv, px, py, pdeg):
        """在预测位置附近找白色图形（亮、颜色淡的一整块）。找到且大小合理就返回它的轮廓（工作坐标），否则 None。"""
        R = int(1.6 * self.radius)
        x0, y0 = int(round(px)) - R, int(round(py)) - R
        x1, y1 = x0 + 2 * R + 1, y0 + 2 * R + 1
        X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, self.w), min(y1, self.h)
        if X1 - X0 < 10 or Y1 - Y0 < 10:
            return None
        sub = hsv[Y0:Y1, X0:X1]
        m = ((sub[..., 2] >= self.WHITE_V) & (sub[..., 1] <= self.WHITE_S)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # 只看预测轮廓外扩一点的范围（倒计时数字的白芯有时会贴着图形，别把它也抠进来）
        pred = render_mask(self.shape, px - X0, py - Y0, pdeg, m.shape) > 0.5
        k_ = max(3, int(0.3 * self.radius)) | 1
        m &= cv2.dilate(pred.astype(np.uint8), np.ones((k_, k_), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return None
        ov = np.bincount(lab[pred], minlength=n)
        ov[0] = 0
        k = int(np.argmax(ov))
        if ov[k] == 0:
            return None
        area = float(stats[k, cv2.CC_STAT_AREA])
        tarea = poly_area_centroid(self.shape)[0]
        if not (0.6 * tarea <= area <= 1.7 * tarea):
            return None        # 太小（已经在变透明）或太大（连到了别的白色东西）：不当成白色阶段
        cs, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        if c[:, 0, 0].min() <= 0 or c[:, 0, 1].min() <= 0 or                 c[:, 0, 0].max() >= m.shape[1] - 1 or c[:, 0, 1].max() >= m.shape[0] - 1:
            if X0 == 0 or Y0 == 0 or X1 == self.w or Y1 == self.h:
                return None    # 被画面边缘切掉了：形状不完整，不用它
        return c.reshape(-1, 2).astype(np.float32) + (X0, Y0)

    def _measure_white(self, cont, d, E, valid):
        """用抠出来的白色图形测位置/角度；大小和模板差得多（比如视频尺寸改了）就把模板缩放过去。"""
        area, cx, cy = poly_area_centroid(cont)
        if area <= 0:
            return self._coast(*self.kf.statePre[:2, 0], self.deg + self.omega, 0.0, d)
        tarea = poly_area_centroid(self.shape)[0]
        ratio = np.sqrt(area / max(tarea, 1.0))
        self.size_hist.append(ratio)
        if len(self.size_hist) >= 5 and abs(np.median(self.size_hist) - 1.0) > 0.1:
            self._rescale(float(np.median(self.size_hist)))
            self.size_hist.clear()
        # 角度：用真实轮廓的边做极坐标相关
        edge = np.zeros((self.h, self.w), np.float32)
        cv2.polylines(edge, [np.round(cont).astype(np.int32)], True, 1.0, 2 * self.BAND + 1)
        vv, self.valid = self.valid, np.ones((self.h, self.w), np.float32)
        th = self._estimate_angle(edge, cx, cy)
        self.valid = vv
        mdeg = self.deg if th is None else self.deg + ((th - self.deg + 180) % 360 - 180)
        if self.lost > 0:
            self.kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
            self.kf.errorCovPost = np.eye(4, dtype=np.float32)
            self.omega = 0.0
        else:
            self.kf.correct(np.array([[cx], [cy]], np.float32))
            self.omega = 0.7 * self.omega + 0.3 * ((mdeg - self.deg + 180) % 360 - 180)
        self.lost = 0
        self._reacq_cand = None
        # 白色阶段位置以抠出来的为准（它就是真实的边），不用滤波后的
        self.kf.statePost[0, 0], self.kf.statePost[1, 0] = cx, cy
        self.last_meas = (cx, cy)
        self.deg = mdeg
        self._seg_vote(np.full(len(self.seg_idx), 1e3, np.float32))
        self.last = dict(x=float(cx), y=float(cy), deg=self.deg, mode="measure", snr=99.0,
                         contour=cont, edge=cont, d=d, segments=None, white=True)
        return self.last

    def _rescale(self, f):
        """模板整体缩放 f 倍（视频尺寸改了），清掉所有和大小有关的缓存。"""
        self.shape = self.shape * f
        self.radius = int(np.linalg.norm(self.shape, axis=1).max()) + 2
        self._tpl_cache, self._pref, self._rot_tpl, self._T2, self._seg_cache = {}, None, None, None, {}
        self.A = None
        print(f"\n[提示] 白色图形大小变了（×{f:.2f}），模板已按实际大小调整")

    def _target_contrast(self, gray):
        """目标在上一帧位置处"图形内部亮度 - 外圈亮度"（原始灰度）。白色阶段很大，隐身后接近 0。"""
        x, y, deg = self.last["x"], self.last["y"], self.last["deg"]
        R = self.radius + 10
        x0, y0 = int(round(x)) - R, int(round(y)) - R
        g = self._crop(gray, x0, y0, x0 + 2 * R + 1, y0 + 2 * R + 1)
        v = self._crop(np.ones_like(gray), x0, y0, x0 + 2 * R + 1, y0 + 2 * R + 1) > 0
        m = render_mask(self.shape, x - x0, y - y0, deg, g.shape) > 0.5
        inner = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ring = (cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) &                ~(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        inner, ring = inner & v, ring & v
        if inner.sum() < 20 or ring.sum() < 20:
            return 0.0
        return float(g[inner].mean() - g[ring].mean())

    def _accumulate(self, E, valid):
        """旋转不变轮廓带模板在整幅残差上的分数（半分辨率算，省时间），按时间滑动平均。返回全分辨率坐标下可查的图。"""
        if self._T2 is None:
            k = self._rot_template()[2]
            n = max(3, (int(k["inner"].shape[0] * 0.5)) | 1)
            inner = cv2.resize(k["inner"], (n, n), interpolation=cv2.INTER_AREA)
            ring = cv2.resize(k["ring"], (n, n), interpolation=cv2.INTER_AREA)
            self._T2 = self._make_tpl(inner, ring)
        # 只用看得到的像素算分（画面外、进度条/准星等被排除的地方不算）：
        # 目标一半出了画面或被挡住时，分数不会跟着掉一半——否则贴着边的时候就跟丢了
        sz = (self.w // 2, self.h // 2)
        V2 = (cv2.resize(valid, sz, interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
        E2 = cv2.resize(E * valid, sz, interpolation=cv2.INTER_AREA)
        vis = V2 > 0
        med = float(np.median(E2[vis]))
        sigma = max(1.4826 * float(np.median(np.abs(E2[vis] - med))), 1e-3)
        c = self._T2[0].shape[0] // 2
        pad = lambda a: cv2.copyMakeBorder(a, c, c, c, c, cv2.BORDER_CONSTANT, value=0)
        s = self._snr_map_k(pad((E2 - med) * V2), pad(V2), self._T2, sigma)
        s[s < -1e8] = 0.0  # 可见部分太少的位置
        s /= float(np.std(s)) + 1e-6
        if self.A is not None and self.MC_ACCUM:
            # 帧率低时目标两帧之间走得远：先把旧的累积图按目标的预测速度挪过去再叠加，目标不会被抹开
            vx, vy = float(self.kf.statePre[2, 0]) / 2, float(self.kf.statePre[3, 0]) / 2
            if abs(vx) + abs(vy) > 0.25:
                M = np.float32([[1, 0, vx], [0, 1, vy]])
                self.A = cv2.warpAffine(self.A, M, (self.A.shape[1], self.A.shape[0]), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.A = s if self.A is None else self.ALPHA * self.A + (1 - self.ALPHA) * s
        return self.A

    def _peak(self, A, px, py, gate):
        """A 里的最大值（gate 给定时只看预测点附近）。返回 (值, x, y)，坐标是全分辨率。"""
        if gate is None:
            _, v, _, loc = cv2.minMaxLoc(A)
            return float(v), loc[0] * 2.0, loc[1] * 2.0
        h2, w2 = A.shape
        x0, x1 = int(max((px - gate) / 2, 0)), int(min((px + gate) / 2 + 1, w2))
        y0, y1 = int(max((py - gate) / 2, 0)), int(min((py + gate) / 2 + 1, h2))
        if x1 <= x0 or y1 <= y0:
            return -1e9, px, py
        _, v, _, loc = cv2.minMaxLoc(A[y0:y1, x0:x1])
        return float(v), (loc[0] + x0) * 2.0, (loc[1] + y0) * 2.0

    def _coast(self, px, py, pdeg, snr, d):
        self.lost += 1
        st = self.kf.statePre.copy()
        st[2:, 0] *= self.COAST_DAMP
        self.kf.statePost = st
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.omega *= self.COAST_DAMP
        self.deg = pdeg
        self._seg_vote(None)
        self.last = dict(x=px, y=py, deg=pdeg, mode="coast", snr=float(snr),
                         contour=self.model_contour(px, py, pdeg), edge=None, d=d,
                         segments=self._segments_out(px, py, pdeg, np.zeros(len(self.seg_idx), bool)))
        return self.last


# ---------------------------------------------------------------- rigid 模式（按目标自己的外观追）
class RigidTemplateTracker:
    """把目标当成一块"刚体贴图"来追：位置 + 转角，外观模板在线更新。

    为什么比 motion 模式稳：
      - 目标内部的纹理是跟着目标一起平移、旋转的（和背景、干扰图形的纹理都不一样），轮廓形状也是独一无二的；
        motion 模式只看"不跟着背景走的轮廓"，干扰图形同样不跟着背景走、轮廓也相似，交叉时容易跳过去。
      - 这里每帧在预测位姿附近，用 "轮廓内纹理 + 外面一圈暗边" 的模板做归一化相关（对白色逐渐变淡这种
        整体亮度/对比度变化不敏感），只在附近找，干扰图形即使挨着也要外观对得上才会被选中。
      - 模板每帧用测到的位姿从当前画面里抠出来更新（白 → 纹理逐渐显现也能跟上）；和模板差异很大的像素
        （被遮挡物/干扰图形盖住的地方、准星）不更新，避免把遮挡物学进模板。
    输出：
      r["x"], r["y"]：图形重心；r["aim"]：鼠标该去的点 = 图形"最深处"（离边缘最远的点），
      并按速度往前预测 lead 秒（补偿截屏 + 移动鼠标的延迟）。
    """
    ANGLES = np.arange(-9, 10, 3)   # 每帧在预测角度附近试的偏移（度）
    SEARCH = 20                     # 每帧位置搜索半径（px，工作分辨率）
    PAD = 2                         # 模板包含图形外面多少 px（暗边 + 投影，跟图形一起动）
    LOST_SCORE = 0.45               # 相关系数低于它当没测到
    ALPHA, BETA = 0.75, 0.25        # alpha-beta 滤波（位置 / 速度）
    ALPHA_A, BETA_A = 0.6, 0.15     # 角度
    UPD = 0.03                      # 模板更新速度（太快会把盖在上面的干扰图形学进模板、越漂越远；回放测试 0.03~0.04 最好）
    UPD_MIN_SCORE = 0.6             # 这一帧相关系数低于它就不更新模板（多半被干扰图形/遮挡物盖住了）
    WHITE_DONE = 6.0                # 图形内部比周围亮不到这么多（灰度）= 白色已经褪完
    FREEZE_AFTER = 0.3              # 白色褪完后再学这么多秒，然后冻结模板（之后外观不会再变，只会被遮挡）
    PRIOR = 0.04                    # 位置先验：离预测位置每远 SEARCH px，相关系数扣这么多（交叉时偏向连续的那个）
    MAX_SPEED = 600.0               # 速度上限（px/s，工作分辨率）
    REACQ_WIDE = False              # 丢了 3 帧后：True = 半分辨率全角度大范围找回；False = 只把搜索窗口放大
    COAST_DECAY = 0.97              # 没测到时速度每帧衰减系数
    GATE_SPEED = 0.0                # >0：一帧里位置最多偏离预测 max(GATE_MIN_PX, GATE_SPEED*dt) px，
    GATE_MIN_PX = 5.0               #     超出就只在这个范围里重新找（目标匀速运动，不可能瞬移；瞬移多半是跳到了干扰图形上）
    GATE_OMEGA = 250.0              # 角度同理：一帧最多偏离预测 max(GATE_MIN_DEG, GATE_OMEGA*dt) 度
    GATE_MIN_DEG = 5.0
    HUD_FILL = "pred"               # 准星/文字盖住的像素怎么填：pred = 模板在预测位姿的样子；inpaint = 用周围像素修补；
                                    # mean = 窗口中位数（回放测试 pred 最好）

    def __init__(self, bgr, box=None, scale=1.0, lead=0.05):
        self.h, self.w = bgr.shape[:2]
        self.scale, self.lead = scale, lead
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] >= 215) & (hsv[..., 1] <= 50)).astype(np.uint8)
        x0, y0, bw, bh = box if box else (0, 0, self.w, self.h)
        roi = np.zeros_like(m)
        roi[y0:y0 + bh, x0:x0 + bw] = m[y0:y0 + bh, x0:x0 + bw]
        roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cs, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs or cv2.contourArea(max(cs, key=cv2.contourArea)) < 50:
            raise RuntimeError("初始化失败：没找到白色目标（试试 --select 框选）")
        c = max(cs, key=cv2.contourArea)
        M = cv2.moments(c)
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        self.shape = c.reshape(-1, 2).astype(np.float32) - (cx, cy)
        self.radius = int(np.ceil(np.linalg.norm(self.shape, axis=1).max())) + 1
        R = self.R = self.radius + self.PAD + 2
        n = 2 * R + 1
        inner = np.zeros((n, n), np.uint8)
        cv2.fillPoly(inner, [np.round(self.shape + R).astype(np.int32)], 1)
        self.inner = inner
        k = 2 * self.PAD + 1
        self.wmask = cv2.dilate(inner, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(np.float32)
        # 瞄准点：离边缘最远的点（转角估计差一点、位置差一点也还在图形里）
        dist = cv2.distanceTransform(inner, cv2.DIST_L2, 5)
        ay, ax = np.unravel_index(int(np.argmax(dist)), dist.shape)
        self.aim_local = np.array([ax - R, ay - R], np.float32)
        self.depth = float(dist.max())

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.T = self._extract(gray, cx, cy, 0.0)
        ring_k = 2 * (self.PAD + 4) + 1
        self.ring = cv2.dilate(inner, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ring_k, ring_k))) == 0
        self.frozen = False
        self.white_done_t = None
        self.white = None
        self.x, self.y, self.deg = cx, cy, 0.0
        self.vx = self.vy = self.om = 0.0
        self.t = None
        self.lost = 0
        self.prev_small = None
        self.last = self._result("measure", 99.0)

    # -- 坐标：局部点 p -> 画面 c + Rot(deg) p
    @staticmethod
    def _rot(deg):
        a = np.deg2rad(deg)
        return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)

    def model_contour(self, x, y, deg):
        return self.shape @ self._rot(deg).T + (x, y)

    def _extract(self, img, x, y, deg):
        """把画面上位姿 (x,y,deg) 处的图形抠成局部坐标（转正）的 n×n 图。"""
        R = self.R
        Rm = self._rot(deg)
        # 局部 (u,v) -> 画面：Rm @ (u-R, v-R) + (x,y)
        A = np.hstack([Rm, (np.array([x, y], np.float32) - Rm @ np.array([R, R], np.float32))[:, None]])
        return cv2.warpAffine(img, A, (2 * R + 1, 2 * R + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def _rotated(self, img, deg, interp=cv2.INTER_LINEAR):
        R = self.R
        Mr = cv2.getRotationMatrix2D((float(R), float(R)), -deg, 1.0)
        return cv2.warpAffine(img, Mr, (2 * R + 1, 2 * R + 1), flags=interp, borderValue=0)

    @staticmethod
    def _hud(bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        green = (h >= 35) & (h <= 90) & (s >= 80) & (v >= 60)        # 准星（亮绿 + 深绿描边）
        blue = (h >= 85) & (h <= 130) & (s >= 40) & (v >= 120)       # 倒计时文字
        return cv2.dilate((green | blue).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def _match(self, gray, hud, px, py, pdeg, S, angles):
        """在 (px,py) 附近 ±S、角度 pdeg+angles 里找最像的位姿。返回 (score, x, y, deg)。"""
        R = self.R
        x0, y0 = int(round(px)) - R - S, int(round(py)) - R - S
        n = 2 * (R + S) + 1
        win = ScreenFaintTracker._crop(gray, x0, y0, x0 + n, y0 + n)
        hwin = ScreenFaintTracker._crop(hud.astype(np.float32), x0, y0, x0 + n, y0 + n) > 0.5
        out = (-2.0, px, py, pdeg)
        scores = []
        for da in angles:
            a = pdeg + da
            Tr = self._rotated(self.T, a)
            Wr = self._rotated(self.wmask, a, cv2.INTER_NEAREST)
            if hwin.any() and self.HUD_FILL != "pred":
                w2 = self._hud_filled(win, hwin)
            elif hwin.any():   # 准星 / 文字盖住的地方：填上模板在预测位姿处的样子
                w2 = win.copy()
                pr = np.zeros_like(win)
                cx0, cy0 = int(round(px)) - x0 - R, int(round(py)) - y0 - R
                pr[cy0:cy0 + 2 * R + 1, cx0:cx0 + 2 * R + 1] = Tr
                w2[hwin] = pr[hwin]
            else:
                w2 = win
            res = cv2.matchTemplate(w2, Tr, cv2.TM_CCOEFF_NORMED, mask=Wr)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            if self.PRIOR > 0:
                res = res - self._prior(res.shape, S)
            _, mv, _, ml = cv2.minMaxLoc(res)
            scores.append(mv)
            if mv > out[0]:
                fx, fy = float(ml[0]), float(ml[1])
                i, j = ml[1], ml[0]
                if 0 < j < res.shape[1] - 1:   # 亚像素：抛物线
                    l, c_, r_ = res[i, j - 1], res[i, j], res[i, j + 1]
                    d = l - 2 * c_ + r_
                    if d < 0:
                        fx += float(np.clip(0.5 * (l - r_) / d, -0.5, 0.5))
                if 0 < i < res.shape[0] - 1:
                    u, c_, b = res[i - 1, j], res[i, j], res[i + 1, j]
                    d = u - 2 * c_ + b
                    if d < 0:
                        fy += float(np.clip(0.5 * (u - b) / d, -0.5, 0.5))
                out = (mv, x0 + fx + R, y0 + fy + R, a)
        k = int(np.argmax(scores))
        if 0 < k < len(angles) - 1:            # 角度也做抛物线插值
            l, c_, r_ = scores[k - 1], scores[k], scores[k + 1]
            d = l - 2 * c_ + r_
            if d < 0:
                step = angles[k + 1] - angles[k]
                out = (out[0], out[1], out[2], out[3] + float(np.clip(0.5 * (l - r_) / d, -0.5, 0.5)) * step)
        return out

    def _hud_filled(self, win, hwin):
        key = id(win)
        if getattr(self, "_fill_key", None) == key:
            return self._fill_val
        if self.HUD_FILL == "inpaint":
            lo, hi = float(win.min()), float(win.max())
            u8 = np.clip((win - lo) * (255.0 / max(hi - lo, 1e-3)), 0, 255).astype(np.uint8)
            out = cv2.inpaint(u8, hwin.astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32) * ((hi - lo) / 255.0) + lo
        else:
            out = win.copy()
            out[hwin] = float(np.median(win[~hwin])) if (~hwin).any() else 0.0
        self._fill_key, self._fill_val = key, out
        return out

    def _prior(self, shape, S):
        key = (shape, S)
        if getattr(self, "_prior_key", None) != key:
            hh, ww = shape
            yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
            d2 = ((xx - (ww - 1) / 2) ** 2 + (yy - (hh - 1) / 2) ** 2) / float(self.SEARCH) ** 2
            self._prior_map, self._prior_key = (self.PRIOR * d2).astype(np.float32), key
        return self._prior_map

    def _reacquire(self, gray, hud, px, py):
        """半分辨率、每 10° 一个角度，在预测位置附近 ±REACQ_R（随丢失时间变大）找。"""
        sc = 0.5
        S = int(min(40 + 15 * self.lost, 160) * sc)
        R = self.R
        n = 2 * R + 1
        g2 = cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        h2 = cv2.resize(hud.astype(np.uint8), None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST) > 0
        g2[h2] = float(np.median(g2))
        r2 = int(np.ceil(R * sc))
        x0, y0 = int(round(px * sc)) - r2 - S, int(round(py * sc)) - r2 - S
        win = ScreenFaintTracker._crop(g2, x0, y0, x0 + 2 * (r2 + S) + 1, y0 + 2 * (r2 + S) + 1)
        best = (-2.0, px, py, self.deg)
        for a in np.arange(0, 360, 10):
            Tr = cv2.resize(self._rotated(self.T, a), (2 * r2 + 1, 2 * r2 + 1), interpolation=cv2.INTER_AREA)
            Wr = (cv2.resize(self._rotated(self.wmask, a, cv2.INTER_NEAREST), (2 * r2 + 1, 2 * r2 + 1),
                             interpolation=cv2.INTER_NEAREST) > 0).astype(np.float32)
            res = cv2.matchTemplate(win, Tr, cv2.TM_CCOEFF_NORMED, mask=Wr)
            res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best[0]:
                best = (mv, (x0 + ml[0] + r2) / sc, (y0 + ml[1] + r2) / sc, float(a))
        return best

    def _update_template(self, gray, hud, x, y, deg, score, t):
        P = self._extract(gray, x, y, deg)
        H = self._extract(hud.astype(np.float32), x, y, deg) > 0.2
        m = (self.wmask > 0) & ~H
        if m.sum() < 20:
            return
        # 白色还剩多少：图形内部平均亮度 - 周围一圈的平均亮度
        mi, mr = self.inner.astype(bool) & ~H, self.ring & ~H
        if mi.sum() > 20 and mr.sum() > 20:
            w = float(np.median(P[mi]) - np.median(P[mr]))
            self.white = w if self.white is None else 0.7 * self.white + 0.3 * w
            if self.white < self.WHITE_DONE and self.white_done_t is None:
                self.white_done_t = t
        if self.white_done_t is not None and t - self.white_done_t > self.FREEZE_AFTER:
            self.frozen = True
        if self.frozen or score < self.UPD_MIN_SCORE:
            return
        # 当前抠出来的 ≈ g*模板 + o（白色变淡 = 整体线性变化），偏差特别大的像素是遮挡，不学
        t, p = self.T[m], P[m]
        A = np.stack([t, np.ones_like(t)], 1)
        (g, o), *_ = np.linalg.lstsq(A, p, rcond=None)
        e = np.abs(P - (g * self.T + o))
        mad = np.median(e[m]) + 1.0
        ok = m & (e < 4.0 * mad + 6.0)
        self.T[ok] += self.UPD * (P[ok] - self.T[ok])

    def _result(self, mode, snr):
        Rl = self._rot(self.deg + self.om * self.lead)
        cx, cy = self.x + self.vx * self.lead, self.y + self.vy * self.lead
        ax, ay = Rl @ self.aim_local + (cx, cy)
        ax = float(np.clip(ax, 0, self.w - 1))
        ay = float(np.clip(ay, 0, self.h - 1))
        return dict(x=self.x, y=self.y, deg=self.deg, mode=mode, snr=snr, aim=(ax, ay), frozen=self.frozen,
                    contour=self.model_contour(self.x, self.y, self.deg), edge=None, d=(0.0, 0.0))

    def step(self, bgr, t=None):
        t = time.perf_counter() if t is None else t
        small = bgr[::8, ::8]
        if self.prev_small is not None and np.array_equal(small, self.prev_small):
            self.last = dict(self.last, mode="dup")
            return self.last
        self.prev_small = small.copy()
        dt = 1.0 / 30 if self.t is None else float(np.clip(t - self.t, 0.005, 0.25))
        self.t = t
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hud = self._hud(bgr)
        px, py = self.x + self.vx * dt, self.y + self.vy * dt
        pdeg = self.deg + self.om * dt

        if self.lost < 3 or not self.REACQ_WIDE:
            if self.lost >= 3:
                S = min(self.SEARCH * (1 + self.lost), 4 * self.SEARCH)
                score, mx, my, mdeg = self._match(gray, hud, px, py, pdeg, S, np.arange(-180, 180, 10))
                if score >= self.LOST_SCORE:
                    score, mx, my, mdeg = self._match(gray, hud, mx, my, mdeg, 4, self.ANGLES)
            else:
                S = self.SEARCH if self.lost == 0 else 2 * self.SEARCH
                score, mx, my, mdeg = self._match(gray, hud, px, py, pdeg, S, self.ANGLES)
        else:
            # 丢了几帧：半分辨率、全角度、大范围找回，再在全分辨率附近细找
            score, mx, my, mdeg = self._reacquire(gray, hud, px, py)
            if score >= self.LOST_SCORE:
                score, mx, my, mdeg = self._match(gray, hud, mx, my, mdeg, 4, self.ANGLES)

        if self.GATE_SPEED > 0 and self.lost == 0 and score >= self.LOST_SCORE:
            gp = max(self.GATE_MIN_PX, self.GATE_SPEED * dt)
            ga = max(self.GATE_MIN_DEG, self.GATE_OMEGA * dt)
            if np.hypot(mx - px, my - py) > gp or abs((mdeg - pdeg + 180) % 360 - 180) > ga:
                angs = np.linspace(-ga, ga, max(3, int(np.ceil(2 * ga / 3)) | 1))
                score, mx, my, mdeg = self._match(gray, hud, px, py, pdeg, int(np.ceil(gp)), angs)
                if np.hypot(mx - px, my - py) > gp * 1.5:
                    score = -1.0

        if score < self.LOST_SCORE:
            self.lost += 1
            self.x, self.y, self.deg = px, py, pdeg
            self.vx *= self.COAST_DECAY
            self.vy *= self.COAST_DECAY
            self.om *= self.COAST_DECAY
            self.last = self._result("coast", score * 10)
            return self.last

        if self.lost:   # 刚找回：速度未知，重新开始估计
            self.vx = self.vy = self.om = 0.0
        self.lost = 0
        rx, ry = mx - px, my - py
        ra = (mdeg - pdeg + 180) % 360 - 180
        self.x, self.y = px + self.ALPHA * rx, py + self.ALPHA * ry
        self.deg = pdeg + self.ALPHA_A * ra
        self.vx += self.BETA * rx / dt
        self.vy += self.BETA * ry / dt
        sp = np.hypot(self.vx, self.vy)
        if sp > self.MAX_SPEED:
            self.vx, self.vy = self.vx * self.MAX_SPEED / sp, self.vy * self.MAX_SPEED / sp
        self.om = float(np.clip(self.om + self.BETA_A * ra / dt, -400, 400))
        self._update_template(gray, hud, mx, my, mdeg, score, t)
        self.last = self._result("measure", score * 10)
        return self.last


class SpinTracker(RigidTemplateTracker):
    """只追"在转的那个"：两步走。

    第 1 步（倒计时，图形还是白的）：用 OpenCV 抠出白色图形的形状（阈值 + 最大轮廓，继承自 RigidTemplateTracker），
         每帧用白色图形做模板测出位置和角度；倒计时时它在原地转，用"角度-时间"直线拟合学到转速 ω（度/秒）。
    第 2 步（白色褪掉以后）：位置 + 角度模板匹配。角度按学到的 ω 预测，每帧同时试"继续这个方向转"和"反方向转"
         （游戏会随机改变旋转方向）。干扰图形和背景上的同款图形几乎不转，在预测的角度上对不上，所以不会被认成目标。
         白色褪的那一小段时间里模板学得很快（归一化相关对整体变白不敏感），之后放慢，只学没被挡住的像素。
    """
    SPIN_TOL = 3.0          # 在预测角度附近 ±这么多度里细找（要比每帧转的角度小，不然"不转"的东西也能对上）
    SPIN_STEP = 1.5
    SPIN_GAIN = 0.3         # 实测角度只拿来修正预测的这么大比例：角度必须跟着学到的转速走，不转的东西会越来越对不上
    FLIP_GAP = 0.6          # 两次改变旋转方向至少隔这么多秒（游戏里至少隔 1 秒；防止来回翻转假装"不转"）
    UPD_FADE = 0.5          # 白色正在褪：模板学得快（从白色剪影变成真实纹理）
    UPD_AFTER = 0.1         # 白色褪完以后
    UPD_MIN = 0.55          # 匹配分数低于它不学（多半被挡住或者没对准）
    FIT_MIN = 0.4           # 至少这么多秒的倒计时样本才拟合转速
    WHITE_ON = 0.9          # 白色像素 ≥ 初始的这么多 = 还在倒计时 / 刚开始褪
    WHITE_OFF = 0.05        # 白色像素 < 初始的这么多 = 褪完了

    def __init__(self, bgr, box=None, scale=1.0, lead=0.05):
        super().__init__(bgr, box=box, scale=scale, lead=lead)
        self.omega = None           # 学到的转速（度/秒，带方向）
        self.samples = []           # 倒计时时的 (t, 角度)
        self.white0 = max(1, self._white_px(bgr))
        self.wr = 1.0
        self.x0, self.y0 = self.x, self.y
        self.last_flip = -1e9

    @staticmethod
    def _white_px(bgr):
        hsv = cv2.cvtColor(bgr[::2, ::2], cv2.COLOR_BGR2HSV)
        return int(((hsv[..., 2] >= 215) & (hsv[..., 1] <= 50)).sum())

    def _fit_omega(self):
        a = np.array(self.samples, dtype=np.float64)
        a = a[np.isfinite(a).all(1)]
        if len(a) < 8 or a[-1, 0] - a[0, 0] < self.FIT_MIN:
            return
        # 只拿最近一段（方向可能在倒计时里也变过）
        a = a[a[:, 0] > a[-1, 0] - 1.5]
        try:
            slope = np.polyfit(a[:, 0] - a[0, 0], np.unwrap(np.radians(a[:, 1])), 1)[0]
        except np.linalg.LinAlgError:
            return
        if np.isfinite(slope):
            self.omega = float(np.degrees(slope))

    def _learn(self, gray, hud, x, y, deg, score):
        if score < self.UPD_MIN:
            return
        if self.wr >= self.WHITE_ON:     # 还全白：白色剪影本身就是准确的模板，学了反而会跟着转错的角度走
            return
        rate = self.UPD_FADE if self.wr > self.WHITE_OFF else self.UPD_AFTER
        P = self._extract(gray, x, y, deg)
        H = self._extract(hud.astype(np.float32), x, y, deg) > 0.2
        m = (self.wmask > 0) & ~H
        if m.sum() < 20:
            return
        m &= np.isfinite(P)
        if rate < 0.3:   # 慢学阶段：和模板差太多的像素（遮挡）不学
            t_, p_ = self.T[m], P[m]
            A = np.stack([t_, np.ones_like(t_)], 1)
            try:
                (g, o), *_ = np.linalg.lstsq(A, p_, rcond=None)
            except np.linalg.LinAlgError:
                return
            e = np.abs(P - (g * self.T + o))
            m = m & (e < 4.0 * (np.median(e[m]) + 1.0) + 6.0)
        self.T[m] += rate * (P[m] - self.T[m])

    def step(self, bgr, t=None):
        t = time.perf_counter() if t is None else t
        small = bgr[::8, ::8]
        if self.prev_small is not None and np.array_equal(small, self.prev_small):
            self.last = dict(self.last, mode="dup")
            return self.last
        self.prev_small = small.copy()
        dt = 1.0 / 30 if self.t is None else float(np.clip(t - self.t, 0.005, 0.25))
        self.t = t
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hud = self._hud(bgr)
        self.wr = self._white_px(bgr) / self.white0
        px, py = self.x + self.vx * dt, self.y + self.vy * dt

        tol = np.arange(-self.SPIN_TOL, self.SPIN_TOL + 1e-6, self.SPIN_STEP)
        if self.lost >= 3:
            S = min(self.SEARCH * (1 + self.lost), 6 * self.SEARCH)
            score, mx, my, mdeg = self._match(gray, hud, px, py, self.deg, S, np.arange(-180, 180, 10))
            if score >= self.LOST_SCORE:
                score, mx, my, mdeg = self._match(gray, hud, mx, my, mdeg, 4, tol)
        elif self.omega is None:
            pdeg = self.deg + self.om * dt
            score, mx, my, mdeg = self._match(gray, hud, px, py, pdeg, self.SEARCH, self.ANGLES)
        else:
            S = self.SEARCH if self.lost == 0 else 2 * self.SEARCH
            pdeg = self.deg + self.omega * dt
            fwd = self._match(gray, hud, px, py, pdeg, S, tol)
            if t - self.last_flip > self.FLIP_GAP:
                rdeg = self.deg - self.omega * dt
                rev = self._match(gray, hud, px, py, rdeg, S, tol)
                if rev[0] > fwd[0] + 0.03:      # 反方向明显更像：游戏改变了旋转方向
                    self.omega, self.last_flip = -self.omega, t
                    fwd, pdeg = rev, rdeg
            score, mx, my, mdeg = fwd
            if self.wr < self.WHITE_ON:         # 白色褪了以后：角度跟着转速走，实测只修正一部分
                mdeg = pdeg + self.SPIN_GAIN * ((mdeg - pdeg + 180) % 360 - 180)

        if not np.isfinite([score, mx, my, mdeg]).all():
            score = -1.0
        if score < self.LOST_SCORE:
            self.lost += 1
            self.x, self.y = px, py
            if self.omega is not None:
                self.deg += self.omega * dt
            self.vx *= self.COAST_DECAY
            self.vy *= self.COAST_DECAY
            self.last = self._result("coast", score * 10)
            return self.last

        if self.lost:
            self.vx = self.vy = 0.0
        self.lost = 0
        rx, ry = mx - px, my - py
        self.x, self.y = px + self.ALPHA * rx, py + self.ALPHA * ry
        self.vx += self.BETA * rx / dt
        self.vy += self.BETA * ry / dt
        sp = np.hypot(self.vx, self.vy)
        if sp > self.MAX_SPEED:
            self.vx, self.vy = self.vx * self.MAX_SPEED / sp, self.vy * self.MAX_SPEED / sp
        if self.omega is None:
            ra = (mdeg - (self.deg + self.om * dt) + 180) % 360 - 180
            self.om = float(np.clip(self.om + self.BETA_A * ra / dt, -400, 400))
        self.deg = mdeg
        # 第 1 步：倒计时（全白、原地）时记录角度，拟合转速
        if self.wr > self.WHITE_ON and np.hypot(self.x - self.x0, self.y - self.y0) < 0.25 * self.radius:
            self.samples.append((t, self.deg))
            self._fit_omega()
            if self.omega is not None:
                self.om = self.omega
        self._learn(gray, hud, mx, my, mdeg, score)
        self.last = self._result("measure", score * 10)
        if self.omega is not None:
            self.last["omega"] = self.omega
        return self.last


class OutlineSpinTracker:
    """真游戏（视频2）版：白色褪掉以后，图形内部是一块跟着背景平移、不旋转的背景纹理（看不出来），
    只有一圈凸起的轮廓线在按倒计时时的转速一直转。追法分两步：

    第 1 步（白色阶段）：OpenCV 抠出白色图形 → 记下轮廓；每帧用"转过的轮廓和白色区域的重合度"测角度，
         角度-时间直线拟合 → 转速 ω 和相位（视频2实测 116°/s，整局不变方向）。
    第 2 步（白色褪掉）：把轮廓（放大约 1.15 倍，真游戏的凸起线在白色图形外面一圈）分成 4 段，
         在按 ω 预测的角度上，用边缘方向匹配给每个候选中心打分，取最好的 3 段的平均分；
         分数最高的中心就是目标。背景和干扰图形不转，在预测的角度上对不上。
         运动按屏幕坐标预测（目标在屏幕上慢慢走，和背景平移无关），每帧修正量有上限，防止跳到别的东西上。
    所有参数按"内部尺度"定义：把画面缩放到白色图形等效半径 = REF_R 像素再算。
    """
    REF_R = 67.7          # 内部尺度下白色图形的等效半径（视频2半分辨率时的大小，下面的参数都是在这个尺度下调的）
    NPTS = 160            # 轮廓采样点数
    NB = 8                # 边缘方向分档
    R_SEARCH = 25         # 每帧在预测位置附近 ±这么多像素里找
    SCALES = (1.1, 1.2)   # 凸起轮廓相对白色图形的放大倍率
    ANGS = (-6, 0, 6)     # 在预测角度附近试这些偏差（度）；转速估得准，范围大了反而容易被干扰图形带走
    ALPHA, BETA = 0.7, 0.3
    MAXSTEP = 3.0         # 每 1/30 秒位置修正最多这么多（内部像素）
    VMAX = 4.0            # 速度上限（内部像素 / (1/30 秒)）
    VDECAY = 0.97
    WHITE_KEEP = 0.6      # 白色面积 ≥ 初始的这么多：还在白色阶段（测角度、学转速）
    FIT_MIN = 0.6         # 至少这么多秒的白色阶段样本才拟合转速
    FIT_WIN = 6.0         # 用最近这么多秒的样本拟合（真游戏整局不换方向，用整个倒计时最准）
    MAX_HYPS = 3          # 同时追几个候选位置（1 = 只追一个）
    ACC_DECAY = 0.9       # 候选平均分的衰减（每帧）
    SPAWN_DIST = 0.4      # 第二个峰离第一个峰至少这么远（× REF_R）才开新候选
    SPAWN_RATIO = 0.85    # 第二个峰至少是第一个峰的这么多倍
    SPAWN_HANDICAP = 0.0  # 新候选的初始平均分比领先候选低这么多
    MERGE_DIST = 0.25     # 两个候选靠这么近就合并（× REF_R）
    KILL_MARGIN = 0.15    # 平均分比最好的低这么多就丢掉
    OMEGA_BIAS = 0.0      # 只用于测试：故意把转速估偏这么多（度/秒）
    ANG_PEN = 1.0         # 偏离预测角度的打分惩罚（每 6 度扣这么多倍分数标准差）
    OMEGA_GAIN = 0.0      # 同时慢慢修正转速（度/秒 每度偏差）
    PHASE_GAIN = 0.05      # 用测到的角度偏差慢慢修正转动相位（转速估得不准时用）
    HIDDEN_W = 1.0        # 画面外的轮廓点按平均响应的这么多倍算（0 = 旧做法，按 0 分算）

    def __init__(self, bgr, box=None, scale=1.0, lead=0.05):
        m = self._white_mask(bgr)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m)
        if n < 2:
            raise RuntimeError("找不到白色图形（要在倒计时、图形还是白色时启动）")
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        blob = (lab == k).astype(np.uint8)
        cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        self.A0 = float(st[k, cv2.CC_STAT_AREA])
        self.radius = float(np.sqrt(self.A0 / np.pi))
        self.k = self.REF_R / self.radius               # 工作坐标 → 内部尺度
        self.x, self.y = float(cen[k][0]), float(cen[k][1])
        loc = (c - (self.x, self.y)) * self.k
        L = np.cumsum(np.r_[0, np.hypot(*np.diff(np.vstack([loc, loc[:1]]), axis=0).T)])
        s = np.linspace(0, L[-1], self.NPTS, endpoint=False)
        self.pts = np.stack([np.interp(s, L, np.r_[loc[:, j], loc[0, j]]) for j in range(2)], 1)   # 内部尺度，局部坐标
        tg = np.roll(self.pts, -1, 0) - np.roll(self.pts, 1, 0)
        self.nang = np.arctan2(tg[:, 0], -tg[:, 1])
        self.part = (((np.arctan2(self.pts[:, 1], self.pts[:, 0]) + np.pi) / (2 * np.pi) * 4).astype(int)) % 4
        # 鼠标瞄准点：白色图形里离边缘最远的点（局部坐标，内部尺度）
        P = 160
        mm = np.zeros((2 * P, 2 * P), np.uint8)
        cv2.fillPoly(mm, [np.round(self.pts + P).astype(np.int32)], 1)
        dist = cv2.distanceTransform(mm, cv2.DIST_L2, 5)
        yy, xx = np.unravel_index(np.argmax(dist), dist.shape)
        self.aim_loc = np.array([xx - P, yy - P], float)
        self.depth = float(dist.max()) / self.k
        self.samples = []         # (t, 角度)
        self.cen_hist = []        # (t, x, y) 白色阶段的中心
        self.omega = None; self.phase0 = 0.0; self.t_ref = None
        self.stage = "white"
        self.vx = self.vy = 0.0
        self.t = None; self.prev_small = None; self.ang = 0.0
        self.ext_mask = None
        self.last = self._result("measure", 99.0)

    # ---------- 工具 ----------
    @staticmethod
    def _white_mask(bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] >= 215) & (hsv[..., 1] <= 50)).astype(np.uint8)
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    @staticmethod
    def _rot(a_deg):
        a = np.radians(a_deg); c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s], [s, c]])

    def _angle_at(self, t):
        return self.phase0 + self.omega * (t - self.t_ref) if self.omega is not None else self.ang

    def _result(self, mode, snr):
        R = self._rot(self.ang)
        cont = (1.15 * self.pts @ R.T) / self.k + (self.x, self.y)
        aim = (self.aim_loc @ R.T) / self.k + (self.x, self.y)
        return dict(x=self.x, y=self.y, deg=self.ang, mode=mode, snr=snr, aim=(float(aim[0]), float(aim[1])),
                    contour=cont.astype(np.float32), edge=None, d=(0.0, 0.0), white=self.stage == "white")

    def _resp(self, g):
        gb = cv2.GaussianBlur(g, (0, 0), 1.0)
        gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy); ang = np.arctan2(gy, gx)
        mag = np.minimum(mag / (np.percentile(mag, 90) + 1e-6), 1.5)
        k3 = np.ones((3, 3), np.uint8)
        return np.stack([cv2.dilate(mag * np.abs(np.cos(ang - np.pi * b / self.NB)), k3) for b in range(self.NB)])

    # ---------- 第 1 步：白色阶段测角度 ----------
    def _measure_white(self, blob, cx, cy, guess, span):
        """白色区域和转过的轮廓的重合度（IoU）最大的角度。blob：工作坐标的白色连通域。"""
        H = int(np.ceil(1.6 * self.REF_R))
        crop = np.zeros((2 * H, 2 * H), np.uint8)
        x0, y0 = int(round(cx)), int(round(cy))
        sm = cv2.resize(blob, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_NEAREST)
        X0, Y0 = int(round(x0 * self.k)) - H, int(round(y0 * self.k)) - H
        ys, xs = slice(max(0, Y0), min(sm.shape[0], Y0 + 2 * H)), slice(max(0, X0), min(sm.shape[1], X0 + 2 * H))
        crop[ys.start - Y0:ys.stop - Y0, xs.start - X0:xs.stop - X0] = sm[ys, xs]
        c0 = np.array([cx * self.k - X0, cy * self.k - Y0])
        best, ba = -1.0, guess
        for a in np.arange(guess - span, guess + span + 1e-6, 3.0 if span > 30 else 1.5):
            q = np.zeros_like(crop)
            cv2.fillPoly(q, [np.round(self.pts @ self._rot(a).T + c0).astype(np.int32)], 1)
            iou = (q & crop).sum() / max(1, (q | crop).sum())
            if iou > best:
                best, ba = iou, a
        return ba, best

    def _fit_omega(self):
        a = np.array(self.samples, float)
        a = a[a[:, 0] > a[-1, 0] - self.FIT_WIN]
        if len(a) < 6 or a[-1, 0] - a[0, 0] < self.FIT_MIN:
            return
        ua = np.degrees(np.unwrap(np.radians(a[:, 1])))
        om, ph = np.polyfit(a[:, 0] - self.t_ref, ua, 1)   # 时间从第一个样本算起（直接用系统时间拟合，截距精度不够）
        if np.isfinite(om) and abs(om) > 10:
            self.omega, self.phase0 = float(om) + self.OMEGA_BIAS, float(ph)

    # ---------- 第 2 步：轮廓 4 段打分 ----------
    def _scores(self, R, cx, cy, a, sc):
        r = self.R_SEARCH
        p = sc * self.pts @ self._rot(a).T
        kb = np.round(((self.nang + np.radians(a)) % np.pi) / (np.pi / self.NB)).astype(int) % self.NB
        g = np.arange(-r, r + 1)
        X = np.round(cx + g[None, :, None] + p[None, None, :, 0]).astype(int)
        Y = np.round(cy + g[:, None, None] + p[None, None, :, 1]).astype(int)
        Hh, Ww = R.shape[1:]
        ok = (X >= 0) & (X < Ww) & (Y >= 0) & (Y < Hh)
        V = R[kb[None, None, :], np.clip(Y, 0, Hh - 1), np.clip(X, 0, Ww - 1)]
        # 画面外（被游戏区域边缘挡住）的轮廓点：既不加分也不扣分，按这一档边缘的平均响应算
        # （按 0 算会把中心往画面里拉：目标贴着下边时，测到的中心会一直偏上，最后跟丢）
        V = np.where(ok, V, self._rmean[kb][None, None, :] * self.HIDDEN_W)
        S = np.stack([V[..., self.part == q].mean(-1) for q in range(4)])
        return np.sort(S, 0)[1:].mean(0), g

    def _measure(self, R, cx, cy, a):
        """在 (cx, cy)（内部尺度、crop 坐标）附近按预测角度 a 打分。返回 (分数, z, dx, dy, 角度偏差, 分数图, 网格)。"""
        best = (-1e9, 0.0, 0, 0, 0.0, None, None)
        for sc in self.SCALES:
            for da in self.ANGS:
                C, g = self._scores(R, cx, cy, a + da, sc)
                iy, ix = np.unravel_index(np.argmax(C), C.shape)
                val_ = C[iy, ix] - self.ANG_PEN * C.std() * abs(da) / 6.0
                if val_ > best[0]:
                    z = (C[iy, ix] - C.mean()) / (C.std() + 1e-6)
                    best = (float(val_), float(z), g[ix], g[iy], da, C, g)
        return best

    def _update_hyp(self, h, ex, ey, gapf):
        e = np.hypot(ex, ey); lim = self.MAXSTEP * max(1.0, gapf)
        if e > lim:
            ex, ey = ex * lim / e, ey * lim / e
        h["x"] += self.ALPHA * ex / self.k; h["y"] += self.ALPHA * ey / self.k
        h["vx"] += self.BETA * ex / max(1.0, gapf); h["vy"] += self.BETA * ey / max(1.0, gapf)
        h["vx"] *= self.VDECAY; h["vy"] *= self.VDECAY
        sp = np.hypot(h["vx"], h["vy"])
        if sp > self.VMAX:
            h["vx"] *= self.VMAX / sp; h["vy"] *= self.VMAX / sp

    def _track_outline(self, bgr, t, dt):
        """几个候选位置一起追（干扰图形从目标上经过时，会多出一个候选），每个候选的轮廓分数做滑动平均，
        平均分最高的就是目标：干扰图形的轮廓和转着的目标对不上，它那个候选的平均分会慢慢掉下去。"""
        gapf = dt * 30.0
        if not hasattr(self, "hyps"):
            self.hyps = [dict(x=self.x, y=self.y, vx=self.vx, vy=self.vy, acc=None)]
        for h in self.hyps:
            h["x"] += h["vx"] * gapf / self.k; h["y"] += h["vy"] * gapf / self.k
        a = self._angle_at(t)
        # 一块 crop 盖住所有候选（同一个归一化，候选之间的分数才能比）
        reach = (1.25 * np.abs(self.pts).max() + self.R_SEARCH + 6) / self.k
        Hh, Ww = bgr.shape[:2]
        xs = [h["x"] for h in self.hyps]; ys = [h["y"] for h in self.hyps]
        x0, x1 = int(max(0, min(xs) - reach)), int(min(Ww, max(xs) + reach + 1))
        y0, y1 = int(max(0, min(ys) - reach)), int(min(Hh, max(ys) + reach + 1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            self.ang = a
            return "coast", 0.0
        crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        crop = cv2.resize(crop, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA if self.k < 1 else cv2.INTER_LINEAR)
        R = self._resp(crop)
        self._rmean = R.reshape(self.NB, -1).mean(1)
        # 不看：HUD 绿色准星、自己画在屏幕上的描边
        hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        bad = (hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 80)
        if self.ext_mask is not None:
            bad |= self.ext_mask[y0:y1, x0:x1].astype(bool)
        if bad.any():
            bad = cv2.resize(cv2.dilate(bad.astype(np.uint8), np.ones((5, 5), np.uint8)), (crop.shape[1], crop.shape[0]),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
            R[:, bad] = 0
        lead = max(self.hyps, key=lambda h: -1e9 if h["acc"] is None else h["acc"])
        res = {}
        for h in self.hyps:
            cx, cy = (h["x"] - x0) * self.k, (h["y"] - y0) * self.k
            m = self._measure(R, cx, cy, a)
            res[id(h)] = m
            h["acc"] = m[0] if h["acc"] is None else self.ACC_DECAY * h["acc"] + (1 - self.ACC_DECAY) * m[0]
            self._update_hyp(h, m[2], m[3], gapf)
        # 新候选：领先候选的分数图里第二个峰（离第一个峰够远、分数够高）
        if len(self.hyps) < self.MAX_HYPS:
            _, _, ex, ey, _, C, g = res[id(lead)]
            if C is not None:
                yy, xx = np.meshgrid(g, g, indexing="ij")
                far = np.hypot(xx - ex, yy - ey) > self.SPAWN_DIST * self.REF_R
                if far.any():
                    C2 = np.where(far, C, -np.inf); iy, ix = np.unravel_index(np.argmax(C2), C2.shape)
                    if C2[iy, ix] >= self.SPAWN_RATIO * C.max():
                        # 新候选的位置 = 领先候选预测位置 + 第二个峰的偏移（领先候选已经更新过，所以从更新前的位置算）
                        cxp = (lead["x"] - self.ALPHA * ex / self.k); cyp = (lead["y"] - self.ALPHA * ey / self.k)
                        self.hyps.append(dict(x=cxp + g[ix] / self.k, y=cyp + g[iy] / self.k, vx=0.0, vy=0.0,
                                              acc=lead["acc"] - self.SPAWN_HANDICAP))
        # 合并靠得太近的、去掉明显落后的
        self.hyps.sort(key=lambda h: -h["acc"])
        keep = []
        for h in self.hyps:
            if all(np.hypot(h["x"] - k_["x"], h["y"] - k_["y"]) * self.k > self.MERGE_DIST * self.REF_R for k_ in keep):
                if h["acc"] >= self.hyps[0]["acc"] - self.KILL_MARGIN:
                    keep.append(h)
        self.hyps = keep[:self.MAX_HYPS]
        best = self.hyps[0]
        m = res.get(id(best))
        if m is not None and self.omega is not None and self.PHASE_GAIN > 0:
            bda = m[4]
            self.phase0 += self.PHASE_GAIN * bda
            self.omega += self.OMEGA_GAIN * bda
            self.phase0 -= self.OMEGA_GAIN * bda * (t - self.t_ref)   # 改转速时保持当前角度连续
        self.x, self.y, self.vx, self.vy = best["x"], best["y"], best["vx"], best["vy"]
        self.ang = a
        return "measure", (m[1] if m is not None else 0.0)

    def step(self, bgr, t=None):
        t = time.perf_counter() if t is None else t
        small = bgr[::8, ::8]
        if self.prev_small is not None and np.array_equal(small, self.prev_small):
            self.last = dict(self.last, mode="dup")
            return self.last
        self.prev_small = small.copy()
        dt = 1.0 / 30 if self.t is None else float(np.clip(t - self.t, 0.005, 0.25))
        self.t = t
        if self.stage == "white":
            m = self._white_mask(bgr)
            n, lab, st, cen = cv2.connectedComponentsWithStats(m)
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
            area = float(st[k, cv2.CC_STAT_AREA]) if k else 0.0
            near = k and np.hypot(cen[k][0] - self.x, cen[k][1] - self.y) < 1.5 * self.radius
            if k and near and area >= self.WHITE_KEEP * self.A0:
                cx, cy = cen[k]
                if self.omega is not None:
                    guess, span = self._angle_at(t), 12.0
                elif self.samples:
                    guess, span = self.samples[-1][1], 30.0
                else:
                    guess, span = 0.0, 0.0     # 第一帧定义为 0 度
                a, _ = self._measure_white((lab == k).astype(np.uint8), cx, cy, guess, span)
                if self.t_ref is None:
                    self.t_ref = t
                self.samples.append((t, a)); self.cen_hist.append((t, cx, cy))
                self.x, self.y, self.ang = float(cx), float(cy), float(a)
                self._fit_omega()
                if self.omega is not None:
                    self.ang = self._angle_at(t)
                self.last = self._result("measure", 99.0)
                return self.last
            # 白色褪了：从最后的白色位置和速度开始追轮廓
            self.stage = "outline"
            h = np.array(self.cen_hist[-10:], float) if self.cen_hist else None
            if h is not None and len(h) >= 3 and h[-1, 0] - h[0, 0] > 0.05:
                v = np.polyfit(h[:, 0], h[:, 1:], 1)[0]          # 工作像素 / 秒
                self.vx, self.vy = v[0] * self.k / 30.0, v[1] * self.k / 30.0
            print(f"\n白色褪了：转速 {self.omega if self.omega is not None else float('nan'):.0f}°/s，开始追转动的轮廓")
        mode, z = self._track_outline(bgr, t, dt)
        self.last = self._result(mode, z)
        if self.omega is not None:
            self.last["omega"] = self.omega
        return self.last


class HybridTracker:
    """auto 模式：rigid 和 motion 同时跑，开局后自动选一个。

    两种游戏画面需要不同的方法：
      - 白色慢慢褪（约 2.5 秒，lie-detector.html 复现版）：rigid 能一路学到目标的纹理，追得最准
      - 白色一下就没了（不到半秒，真实游戏录像）：rigid 来不及学纹理，白色一消失就跟丢；motion 看运动，不受影响
    判断规则：
      1) 倒计时（还全白）时目标就在原地转（真实游戏是这样，复现版不转）→ 启动 motion 一起跑（motion 要有历史才跟得住）；
         不转 → 只跑 rigid
      2) 白色基本消失（< 初始的 10%）后 SWITCH_WINDOW 秒内，rigid 连续 SWITCH_COAST 帧没测到 → 换成 motion；
         过了这个窗口还没出事 → 一直用 rigid，motion 停掉省时间。
    坐标统一用 rigid 的工作分辨率（motion 在更低分辨率上跑，结果乘回来）。
    """
    SWITCH_COAST = 8
    SWITCH_WINDOW = 0.8
    WHITE_GONE = 0.10
    MOTION_FROM = 0.3    # motion 用最近一帧白色还 ≥ 30% 的画面初始化（它要靠白色抠出图形）
    SPIN_DEG = 20.0      # 倒计时（还全白）时目标就在原地转了这么多度 = 真实游戏那种（白色很快褪完）：马上启动 motion，
                         # 让它有几秒热身（motion 冷启动跟不住，实测必须有倒计时阶段的历史）

    def __init__(self, f0, box, scale, motion_scale, lead, search):
        self.rigid = RigidTemplateTracker(f0, box=box, scale=scale, lead=lead)
        self.k = motion_scale / scale
        self.mbox = None if box is None else tuple(int(round(v * self.k)) for v in box)
        self.search = search
        self.motion = None
        self.last_white_frame = f0
        self.radius, self.x, self.y = self.rigid.radius, self.rigid.x, self.rigid.y
        self.depth = self.rigid.depth
        self.choice = None          # None = 还在两个一起跑；"rigid" / "motion"
        self.white0 = max(1, self._white(f0))
        self.white_gone_t = None
        self.coast_run, self.coast_start = 0, None
        self.ext_mask = None
        self.switched_at = None

    def _small(self, f):
        return cv2.resize(f, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _white(f):
        hsv = cv2.cvtColor(f[::2, ::2], cv2.COLOR_BGR2HSV)
        return int(((hsv[..., 2] >= 215) & (hsv[..., 1] <= 50)).sum())

    def _from_motion(self, r):
        k = self.k
        out = dict(r, x=r["x"] / k, y=r["y"] / k, aim=(r["x"] / k, r["y"] / k),
                   contour=None if r.get("contour") is None else r["contour"] / k,
                   edge=None if r.get("edge") is None else r["edge"] / k,
                   d=(r["d"][0] / k, r["d"][1] / k) if r.get("d") is not None else (0.0, 0.0))
        if r.get("segments"):
            out["segments"] = [(pts / k, seen) for pts, seen in r["segments"]]
        return out

    def step(self, bgr, t=None):
        t = time.perf_counter() if t is None else t
        if self.choice == "motion":
            if self.ext_mask is not None:
                self.motion.ext_mask = cv2.resize(self.ext_mask.astype(np.uint8), None, fx=self.k, fy=self.k,
                                                  interpolation=cv2.INTER_NEAREST) > 0
            return self._from_motion(self.motion.step(self._small(bgr)))
        rr = self.rigid.step(bgr, t=t)
        if self.choice == "rigid":
            return rr
        wr = self._white(bgr) / self.white0
        if wr >= self.MOTION_FROM:
            self.last_white_frame = bgr
        # 原地转：转了 SPIN_DEG 度但位置几乎没动（复现版开局后是边移动边转，不算）
        moved = np.hypot(self.rigid.x - self.x, self.rigid.y - self.y) / self.radius
        spin = abs((self.rigid.deg + 180) % 360 - 180) > self.SPIN_DEG and wr > 0.9 and moved < 0.25
        if self.motion is None and spin:
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                # 只在 rigid 当前位置附近找白色图形（半褪的画面里 "开始" 之类的字也可能是白的、还更大）
                k, rad = self.k, self.rigid.radius * 1.3
                h, w = self.last_white_frame.shape[:2]
                x0, y0 = max(0, int((self.rigid.x - rad) * k)), max(0, int((self.rigid.y - rad) * k))
                x1, y1 = min(int(w * k), int((self.rigid.x + rad) * k)), min(int(h * k), int((self.rigid.y + rad) * k))
                mbox = self.mbox or (x0, y0, x1 - x0, y1 - y0)
                self.motion = MotionFaintTracker(self._small(self.last_white_frame), box=mbox, search=self.search)
        if self.motion is not None:
            self.motion.step(self._small(bgr))      # 一起跑着，motion 需要连续的帧
        if self.white_gone_t is None and wr < self.WHITE_GONE:
            self.white_gone_t = t
        if rr["mode"] == "coast":
            if self.coast_run == 0:
                self.coast_start = t
            self.coast_run += 1
        elif rr["mode"] == "measure":
            self.coast_run = 0
        if self.white_gone_t is not None and self.motion is None:
            # 倒计时没转 = 复现版那种（白色慢慢褪）：motion 冷启动也跟不住，直接用 rigid
            self.choice = "rigid"
            return rr
        if self.white_gone_t is not None:
            if self.coast_run >= self.SWITCH_COAST and self.coast_start <= self.white_gone_t + self.SWITCH_WINDOW:
                self.choice, self.switched_at = "motion", t
                print("\n白色一消失 rigid 就跟丢了（白色褪得太快），换成 motion（看运动）")
                return self._from_motion(self.motion.last)
            if t > self.white_gone_t + self.SWITCH_WINDOW and self.coast_run == 0:
                self.choice = "rigid"
                print("\n白色褪完后 rigid 一直跟得住，之后只用 rigid（motion 停掉）")
        return rr


def _apply_env_cfg():
    """实验用：环境变量 RIGID_CFG='{"PRIOR":0,...}' 覆盖 RigidTemplateTracker 的参数。"""
    cfg = os.environ.get("RIGID_CFG")
    if cfg:
        for k, v in json.loads(cfg).items():
            assert hasattr(RigidTemplateTracker, k), k
            setattr(RigidTemplateTracker, k, v)
        print("RIGID_CFG:", cfg)


# ---------------------------------------------------------------- 相似图形（干扰项）
class DecoyTracker:
    """找出画面里和白色图形形状相似的东西（x1, x2, ...），每帧跟着背景平移后在原地微调，编号保持不变。

    方法：方向感知的倒角匹配（和 find_match.py 同一思路）：边缘按方向分 8 个通道各做距离变换，
    图形轮廓点只和同方向的边缘比距离，平均距离越小越像。
    - 开头全图找一遍（24 个角度）；之后每 REDETECT_EVERY 帧在半分辨率上粗找一遍，补上新出现的
    - 每帧：先按背景平移量挪过去，再在 ±3px、±6° 内微调；连续几帧对不上/出了画面就删掉
    - 只负责"显示周围有哪些像目标的东西"，不参与决定 X 在哪
    """
    NB, CAP = 8, 6.0
    DET_ANGLES = np.arange(0, 360, 15)
    DET_MAX = 1.5          # 平均距离 ≤ 这个才算"相似图形"（实测：这种背景里相似轮廓的分数在 1.2~1.6 之间连续分布）
    KEEP_MAX = 2.0         # 跟踪时平均距离超过这个算"这帧没对上"
    MAX_MISS = 4           # 连续这么多帧没对上就删掉
    MAX_N = 8              # 最多标几个（取最像的）
    REDETECT_EVERY = 30
    SHIFT, ANG = 3, (-4, 0, 4)

    def __init__(self, shape, frame, x_pos):
        self.shape = shape.astype(np.float32)
        self.R = int(np.linalg.norm(self.shape, axis=1).max()) + 2
        n = len(self.shape)
        d = self.shape[(np.arange(n) + 3) % n] - self.shape[(np.arange(n) - 3) % n]
        sub = np.arange(0, n, 2)
        self.P0, self.T0 = self.shape[sub], np.arctan2(d[:, 1], d[:, 0])[sub]
        self.items = {}     # id -> dict(x, y, deg, score, miss)
        self.pending = []   # 粗找到、还没确认的
        self.next_id = 1
        self.count = 0
        self.h, self.w = frame.shape[:2]
        self._detect(frame, x_pos, scale=1.0, angles=self.DET_ANGLES)

    def _obin(self, a):
        return np.minimum((np.mod(a, np.pi) / np.pi * self.NB).astype(int), self.NB - 1)

    def _maps(self, img, ignore=None):
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
        e = cv2.Canny(g, 25, 70)
        if ignore is not None:
            e[ignore] = 0          # 自己画在屏幕上的东西（被截进来时）不算边缘
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        b = self._obin(np.arctan2(gy, gx) + np.pi / 2)
        out = []
        for k in range(self.NB):
            sel = (b == k) | (b == (k + 1) % self.NB) | (b == (k - 1) % self.NB)
            dm = cv2.distanceTransform(np.where((e > 0) & sel, 0, 255).astype(np.uint8), cv2.DIST_L2, 3)
            out.append(np.minimum(dm, self.CAP))
        return out

    def _detect(self, img, x_pos, scale, angles):
        """全图找相似图形（scale<1 时在缩小的图上粗找），新找到的、离已有的都不近的，编新号加进来。"""
        im = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        maps = self._maps(im)
        H, W = maps[0].shape
        R = int(np.ceil(self.R * scale))
        best = np.full((H, W), self.CAP, np.float32)
        bang = np.zeros((H, W), np.float32)
        for a in angles:
            p = rotate_pts(self.P0 * scale, a)
            bins = self._obin(self.T0 + np.deg2rad(a))
            q = np.round(p).astype(int) + R
            sc = np.zeros((H, W), np.float32)
            for k in range(self.NB):
                sel = bins == k
                if sel.any():
                    ker = np.zeros((2 * R + 1, 2 * R + 1), np.float32)
                    np.add.at(ker, (q[sel, 1], q[sel, 0]), 1.0)
                    # 画面外按"离边缘很远"算（补 0 的话，切到画面边上的半个图形会显得特别像）
                    pm = cv2.copyMakeBorder(maps[k], R, R, R, R, cv2.BORDER_CONSTANT, value=self.CAP)
                    sc += cv2.filter2D(pm, -1, ker, borderType=cv2.BORDER_CONSTANT)[R:R + H, R:R + W]
            sc /= len(q)
            m = sc < best
            best[m], bang[m] = sc[m], a
        e = max(1, R // 2)
        best[:e], best[-e:], best[:, :e], best[:, -e:] = self.CAP, self.CAP, self.CAP, self.CAP
        for _ in range(self.MAX_N):
            if len(self.items) >= self.MAX_N:
                break
            v, _, loc, _ = cv2.minMaxLoc(best)
            if v > self.DET_MAX * (1.15 if scale < 1 else 1.0):
                break
            cx, cy, a = loc[0] / scale, loc[1] / scale, float(bang[loc[1], loc[0]])
            cv2.circle(best, loc, int(R * 0.9), self.CAP, -1)
            if np.hypot(cx - x_pos[0], cy - x_pos[1]) < 0.8 * self.R:
                continue                                   # 这就是 X 自己
            if any(np.hypot(cx - it["x"], cy - it["y"]) < 0.6 * self.R for it in self.items.values()):
                continue                                   # 已经有了
            if scale < 1.0:
                self.pending.append((cx, cy, a))           # 粗找的：等全分辨率确认后再编号
            else:
                self.items[self.next_id] = dict(x=cx, y=cy, deg=a, score=float(v), miss=0)
                self.next_id += 1

    def _refine(self, M, pad, px, py, deg, G, angs):
        """在 (px,py) 附近 ±G、角度 deg+angs 里找平均距离最小的位置。返回 (距离, x, y, 角度)。"""
        oy, ox = np.mgrid[-G:G + 1, -G:G + 1]
        oy, ox = oy.ravel(), ox.ravel()
        best = None
        for da in angs:
            a = deg + da
            p = rotate_pts(self.P0, a)
            b = self._obin(self.T0 + np.deg2rad(a))
            xi = np.clip(np.round(p[:, 0] + px).astype(int) + pad, G, M.shape[2] - G - 1)
            yi = np.clip(np.round(p[:, 1] + py).astype(int) + pad, G, M.shape[1] - G - 1)
            vals = M[b[:, None], yi[:, None] + oy[None], xi[:, None] + ox[None]].mean(axis=0)
            k = int(np.argmin(vals))
            if best is None or vals[k] < best[0]:
                best = (float(vals[k]), px + ox[k], py + oy[k], a % 360)
        return best

    def update(self, img, d, x_pos, ignore=None):
        """新的一帧：按背景平移 d 挪过去 → 原地微调 → 删掉跟丢/出画面的 → 定期补新的。返回 [(编号, x, y, 角度)]。"""
        self.count += 1
        maps = self._maps(img, ignore)
        G = 2 * self.SHIFT
        pad = self.R + G + 2
        M = np.stack([cv2.copyMakeBorder(m, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=self.CAP) for m in maps])
        for i in list(self.items):
            it = self.items[i]
            px, py = it["x"] + d[0], it["y"] + d[1]
            if not (-self.R / 2 <= px < self.w + self.R / 2 and -self.R / 2 <= py < self.h + self.R / 2):
                del self.items[i]
                continue
            v, nx, ny, a = self._refine(M, pad, px, py, it["deg"], self.SHIFT, self.ANG)
            it.update(x=nx, y=ny, deg=a, score=v, miss=0 if v <= self.KEEP_MAX else it["miss"] + 1)
            if it["miss"] > self.MAX_MISS:
                del self.items[i]
        # 上次粗找到的候选：在全分辨率上（按背景平移挪过来后）微调，够像才编号
        pend, self.pending = self.pending, []
        for cx, cy, a0 in pend:
            px, py = cx + d[0], cy + d[1]
            v, nx, ny, a = self._refine(M, pad, px, py, a0, G, (-10, -5, 0, 5, 10))
            if v <= self.DET_MAX and len(self.items) < self.MAX_N                     and np.hypot(nx - x_pos[0], ny - x_pos[1]) >= 0.8 * self.R                     and all(np.hypot(nx - it["x"], ny - it["y"]) >= 0.6 * self.R for it in self.items.values()):
                self.items[self.next_id] = dict(x=nx, y=ny, deg=a, score=v, miss=0)
                self.next_id += 1
        # 和 X 重合的不单独标
        for i in [i for i, it in self.items.items() if np.hypot(it["x"] - x_pos[0], it["y"] - x_pos[1]) < 0.5 * self.R]:
            del self.items[i]
        if self.count % self.REDETECT_EVERY == 0:
            self._detect(img, x_pos, scale=0.5, angles=np.arange(0, 360, 30))
        return [(i, it["x"], it["y"], it["deg"]) for i, it in sorted(self.items.items())]

    def contour(self, x, y, deg):
        return rotate_pts(self.shape, deg) + (x, y)


# ---------------------------------------------------------------- sand region
def find_sand_region(bgr, hue=(10, 32), min_sat=60, min_val=50, min_frac=0.01, margin=3):
    """在 BGR 图里找最大的一块沙色区域，返回外接矩形 (x, y, w, h)；找不到返回 None。

    沙色 = 色相黄褐（OpenCV H 0~180 里约 15~30）、饱和度不太低（排除灰白窗口边框/桌面），
    亮度不太低（沙丘阴影偏暗但仍是同一色相，所以下限放得比较低）。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (hue[0], min_sat, min_val), (hue[1], 255, 255))
    H, W = m.shape
    k = max(5, (min(H, W) // 100) | 1)
    # 闭运算补上纹理里的小洞（暗影、高光、目标本身），开运算切断和外面零星沙色像素的细连接
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * k + 1,) * 2))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[i]
    if area < min_frac * H * W:
        return None
    # 往里缩几个像素，避开抗锯齿的边
    x, y, w, h = x + margin, y + margin, w - 2 * margin, h - 2 * margin
    if w < 20 or h < 20:
        return None
    return int(x), int(y), int(w), int(h)


def find_occluders(bgr, hue=(10, 32), min_sat=60, min_val=50, min_frac=0.004):
    """区域里"不是沙色"的大块（滑块条、提示栏、按钮……），返回 bool 掩码，True = 会挡住目标的东西。

    目标本身（白色）也会被选进来，追踪器初始化时会把和目标重叠的那块剔除。
    小的暗影/高光斑点用开运算去掉，只保留大块。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    non = (cv2.inRange(hsv, (hue[0], min_sat, min_val), (hue[1], 255, 255)) == 0).astype(np.uint8)
    H, W = non.shape
    k = max(7, (min(H, W) // 50) | 1)
    non = cv2.morphologyEx(non, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(non, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_frac * H * W
    m = keep[lab].astype(np.uint8)
    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0  # 外扩一点，盖住抗锯齿的边


# ---------------------------------------------------------------- screen source
def _dpi_aware():
    try:  # 坐标与物理像素一致（Windows 缩放 125%/150% 时很重要）
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def grab_full_screen():
    """整屏（所有显示器）截一张 BGR 图，返回 (img, 左上角屏幕坐标)。只在内存中。"""
    from PIL import ImageGrab
    _dpi_aware()
    shot = np.asarray(ImageGrab.grab(all_screens=True).convert("RGB"))
    ox = oy = 0
    try:  # 多显示器时虚拟屏幕左上角可能是负坐标
        import ctypes
        ox = ctypes.windll.user32.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
        oy = ctypes.windll.user32.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
    except Exception:
        pass
    return cv2.cvtColor(shot, cv2.COLOR_RGB2BGR), (ox, oy)


def auto_region(args):
    img, (ox, oy) = grab_full_screen()
    r = find_sand_region(img, hue=tuple(args.sand_hue), min_sat=args.sand_min_sat,
                         min_val=args.sand_min_val)
    if r is None:
        sys.exit("屏幕上没找到沙色区域（调 --sand-hue / --sand-min-sat / --sand-min-val，或直接给 --region）")
    x, y, w, h = r
    return cut_taskbar([x + ox, y + oy, w, h])


def cut_taskbar(region):
    """把 Windows 任务栏从区域里切掉。任务栏半透明，会透出后面的沙色，被误当成沙色区域的一部分；
    它上面的图标、角标、时钟还会变化，被当成"信号"。只切贴着区域某条边的那部分。"""
    try:
        import ctypes
        from ctypes import wintypes
        hwnd = ctypes.windll.user32.FindWindowW("Shell_TrayWnd", None)
        if not hwnd:
            return region
        rc = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rc))
    except Exception:
        return region
    x, y, w, h = region
    x1, y1 = x + w, y + h
    if rc.right <= x or rc.left >= x1 or rc.bottom <= y or rc.top >= y1:
        return region  # 不相交
    tb_w, tb_h = rc.right - rc.left, rc.bottom - rc.top
    if tb_w >= tb_h:  # 横的任务栏（底部 / 顶部）
        if rc.top > y:
            y1 = min(y1, rc.top)
        else:
            y = max(y, rc.bottom)
    else:             # 竖的任务栏（左 / 右）
        if rc.left > x:
            x1 = min(x1, rc.left)
        else:
            x = max(x, rc.right)
    if x1 - x < 20 or y1 - y < 20:
        return region
    if (x, y, x1 - x, y1 - y) != tuple(region):
        print("已把任务栏从区域里切掉")
    return [x, y, x1 - x, y1 - y]


class Overlay:
    """在游戏区域上面盖一层透明的"描边层"：只画识别到的轮廓和帧号，鼠标可以点透。

    - 设为"截屏时排除"（SetWindowDisplayAffinity，Win10 2004+），不会被截进去干扰识别
    - 描边用绿色：万一系统不支持排除，绿色也会像准星一样被识别时排除掉
    - 实线 = 测到；虚线 = 暂时没测到、按预测滑行
    """
    KEY = "#ff00fe"      # 透明色（这个颜色的地方完全透明）
    MARGIN = 30          # 描边会被截进去时，描边往外扩多少像素
    COLOR = "#ff3040"    # X（目标）：红色
    DIM = "#8c1c28"      # X 没看见的段：暗红
    DECOY = "#00e5ff"    # x1, x2, ...（和白色图形相似的其他图形）：青色（沙色背景上黄色看不清）
    LABEL_BG = "#101010" # 标签底色（深色底，远程画面压缩后也看得清）
    FRAME = "#ffffff"    # 帧号：白色
    PROBE = "#00ff40"    # 自检用的小方块

    def __init__(self, region, hidden=False, exclude=True, click_through=True):
        import ctypes
        import tkinter as tk
        _dpi_aware()
        x, y, w, h = [int(v) for v in region]
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg=self.KEY)
        self.root.attributes("-transparentcolor", self.KEY)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.cv = tk.Canvas(self.root, width=w, height=h, bg=self.KEY, highlightthickness=0)
        self.cv.pack()
        if hidden:
            self.root.withdraw()
        self.root.update()
        u = ctypes.windll.user32
        self.hwnd = hwnd = u.GetParent(self.root.winfo_id()) or self.root.winfo_id()
        if click_through:
            GWL_EXSTYLE, WS_EX_LAYERED, WS_EX_TRANSPARENT, WS_EX_TOOLWINDOW = -20, 0x80000, 0x20, 0x80
            ex = u.GetWindowLongW(hwnd, GWL_EXSTYLE)
            u.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW)  # 点透、不占任务栏
        self.excluded = bool(u.SetWindowDisplayAffinity(hwnd, 0x11)) if exclude else False  # WDA_EXCLUDEFROMCAPTURE
        import collections
        self.invisible_to_us = False                 # 我们自己的截屏截不到描边层（probe 检查）
        self.history = collections.deque(maxlen=3)  # 最近几帧画过的描边（屏幕上可能还留着，截屏会截到）
        self.poly = self.cv.create_polygon(0, 0, 0, 0, outline=self.COLOR, fill="", width=2)
        self.dot = self.cv.create_oval(0, 0, 0, 0, outline=self.COLOR, fill=self.COLOR)
        self.seg_items = []
        self.decoy_items = {}   # 编号 -> (线, 标签)
        self.xlabel_bg = self.cv.create_rectangle(0, 0, 0, 0, fill=self.LABEL_BG, outline=self.COLOR)
        self.xlabel = self.cv.create_text(0, 0, anchor="sw", fill=self.COLOR, font=("Consolas", 14, "bold"), text="")
        self.text = self.cv.create_text(10, 8, anchor="nw", fill=self.FRAME, font=("Consolas", 16, "bold"), text="")

    def _place(self, pts, cx, cy):
        """描边会被截进去时往外扩一些画（别盖住目标自己的轮廓和它旁边的参考区域）；截不到就严丝合缝地画。"""
        pts = np.asarray(pts, np.float32)
        if not (self.excluded or self.invisible_to_us):
            v = pts - (cx, cy)
            pts = pts + v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6) * self.MARGIN
        return pts

    def show(self, contour, cx, cy, label, measured, segments=None, decoys=None, exact=False):
        # exact：白色阶段画的是抠出来的真实边缘。那时识别只认"白色"，红线被截进去也不影响，所以总是贴着画
        contour = np.asarray(contour, np.float32) if exact else self._place(contour, cx, cy)
        extras = []
        # 和白色图形相似的其他图形：黄色细线 + 左上角 x1, x2, ...
        decoys = decoys or []
        alive = set()
        for did, dc, dx, dy in decoys:
            alive.add(did)
            dc = self._place(dc, dx, dy)
            if did not in self.decoy_items:
                self.decoy_items[did] = (self.cv.create_polygon(0, 0, 0, 0, outline=self.DECOY, fill="", width=2),
                                         self.cv.create_rectangle(0, 0, 0, 0, fill=self.LABEL_BG, outline=self.DECOY),
                                         self.cv.create_text(0, 0, anchor="sw", fill=self.DECOY,
                                                             font=("Consolas", 12, "bold"), text=f"x{did}"))
            line, bg, txt = self.decoy_items[did]
            self.cv.coords(line, *[float(v) for q in dc for v in q])
            tx, ty = float(dc[:, 0].min()), float(dc[:, 1].min())
            self.cv.coords(txt, tx + 2, ty - 1)
            x0, y0, x1, y1 = self.cv.bbox(txt)
            self.cv.coords(bg, x0 - 2, y0, x1 + 2, y1)
            extras.append((dc, (x0 - 2, y0, x1 + 2, y1)))
        for did in [d for d in self.decoy_items if d not in alive]:
            for it in self.decoy_items.pop(did):
                self.cv.delete(it)
        # X 的标签（左上角，深色底）
        xx, xy = float(contour[:, 0].min()), float(contour[:, 1].min())
        self.cv.coords(self.xlabel, xx + 2, xy - 1)
        self.cv.itemconfigure(self.xlabel, text="X")
        x0, y0, x1, y1 = self.cv.bbox(self.xlabel)
        self.cv.coords(self.xlabel_bg, x0 - 3, y0, x1 + 3, y1)
        extras.append((None, (x0 - 3, y0, x1 + 3, y1)))
        self.history.append((contour.copy(), float(cx), float(cy), extras))
        if segments:
            # 分段画：这一段看见了 → 亮绿粗实线；没看见（被挡/看不清）→ 暗绿细虚线，只是按其他段推出来的位置
            self.cv.coords(self.poly, 0, 0, 0, 0)
            while len(self.seg_items) < len(segments):
                self.seg_items.append(self.cv.create_line(0, 0, 0, 0, fill=self.COLOR, width=3))
            for item, (pts, seen) in zip(self.seg_items, segments):
                p = self._place(pts, cx, cy)
                self.cv.coords(item, *[float(v) for q in p for v in q])
                self.cv.itemconfigure(item, fill=self.COLOR if seen else self.DIM,
                                      width=3 if seen else 2, dash=() if seen else (5, 4))
        else:
            # 白色阶段：画抠出来的真实边缘（一整圈实线）
            for item in self.seg_items:
                self.cv.coords(item, 0, 0, 0, 0)
            pts = [float(v) for p in contour for v in p]
            self.cv.coords(self.poly, *pts)
            self.cv.itemconfigure(self.poly, outline=self.COLOR, width=3, dash=() if measured else (6, 4))
        self.cv.coords(self.dot, cx - 3, cy - 3, cx + 3, cy + 3)
        self.cv.itemconfigure(self.text, text=label)
        self.root.update()

    def probe(self, origin, use_gdi):
        """描边层没法排除截屏时，检查我们自己的截屏会不会截到它：在左上角闪一个绿色小方块，
        截那一小块看看有没有绿色（只算比例，不显示、不保存）。截不到就完全不用避让。"""
        if self.excluded or not use_gdi:
            return
        try:
            rect = self.cv.create_rectangle(0, 0, 48, 48, fill=self.PROBE, outline=self.PROBE)
            self.root.update()
            time.sleep(0.15)
            self.root.update()
            gg = GdiGrabber((origin[0], origin[1], 48, 48))
            patch = gg.grab().astype(np.int16)
            gg.close()
            self.cv.delete(rect)
            self.root.update()
            green = np.all(np.abs(patch - np.array([64, 255, 0])) < 40, axis=2).mean()
            self.invisible_to_us = green < 0.2
        except Exception:
            self.invisible_to_us = False

    def mask(self, hw, scale):
        """自己画的东西（最近几帧的描边、中心点、左上角帧号）在工作分辨率下的位置。
        描边没法排除在截屏之外时，告诉追踪器忽略这些地方，免得它把自己画的描边当成目标。"""
        return drawn_mask(self.history, hw, scale) if not (self.excluded or self.invisible_to_us) else None

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass




def drawn_mask(history, hw, scale, pad=6):
    """把画过的描边/中心点/帧号区域画成掩码（工作分辨率，True = 忽略）。pad = 屏幕像素的余量。"""
    m = np.zeros(hw, np.uint8)
    th = max(1, int(round((2 + 2 * pad) * scale)))
    for entry in history:
        cont, cx, cy = entry[:3]
        cv2.polylines(m, [np.round(cont * scale).astype(np.int32)], True, 1, th)
        cv2.circle(m, (int(round(cx * scale)), int(round(cy * scale))), max(1, int(round((3 + pad) * scale))), 1, -1)
        for poly, box in (entry[3] if len(entry) > 3 else []):
            if poly is not None:
                cv2.polylines(m, [np.round(poly * scale).astype(np.int32)], True, 1, max(1, int(round((1 + 2 * pad) * scale))))
            x0, y0, x1, y1 = [int(round(v * scale)) for v in box]
            m[max(y0, 0):max(y1, 0) + 1, max(x0, 0):max(x1, 0) + 1] = 1
    m[:max(1, int(round(40 * scale))), :max(1, int(round(130 * scale)))] = 1   # 左上角帧号
    return m > 0

def overlay_test(seconds=4.0):
    """描边层显示测试：在屏幕中间依次用三种设置画一个绿色测试框，看哪种能看到。不截屏。"""
    import ctypes
    _dpi_aware()
    sw, sh = ctypes.windll.user32.GetSystemMetrics(0), ctypes.windll.user32.GetSystemMetrics(1)
    w, h = 520, 300
    region = ((sw - w) // 2, (sh - h) // 2, w, h)
    box = np.array([[20, 60], [w - 20, 60], [w - 20, h - 20], [20, h - 20]], np.float32)
    phases = [("A", dict(exclude=True, click_through=True), "排除截屏 + 可点透（现在默认的设置）"),
              ("B", dict(exclude=False, click_through=True), "不排除截屏 + 可点透"),
              ("C", dict(exclude=False, click_through=False), "不排除截屏 + 不点透")]
    print("屏幕中间会依次出现 A、B、C 三个绿色测试框，每个 %.0f 秒。请记下你能看到哪几个。" % seconds)
    for name, kw, desc in phases:
        ov = Overlay(region, **kw)
        print(f"  现在显示的是 {name}：{desc}" + ("（排除截屏设置成功）" if kw["exclude"] and ov.excluded else ""))
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            ov.show(box, w / 2, (h + 40) / 2, f"描边测试 {name}", True)
            time.sleep(0.03)
        ov.close()
    print("测试结束。请告诉我：A、B、C 里你看到了哪几个？")

class GdiGrabber:
    """用 Windows GDI 直接截屏到一块反复使用的内存（BGRA），比 PIL.ImageGrab 少几次拷贝和格式转换。

    只在内存里处理。src_dc 只用于自检（用自己画的内存图代替屏幕）。
    """
    SRCCOPY, CAPTUREBLT = 0x00CC0020, 0x40000000

    def __init__(self, region, src_dc=None, capture_layered=False):
        import ctypes
        from ctypes import wintypes as wt
        _dpi_aware()
        self.x, self.y, self.w, self.h = [int(v) for v in region]
        # 不带 CAPTUREBLT：不截"分层/透明叠加"窗口（我们自己的描边层就是这种），游戏画面本身不受影响
        self.rop = self.SRCCOPY | (self.CAPTUREBLT if capture_layered else 0)
        u, g = ctypes.windll.user32, ctypes.windll.gdi32
        g.CreateDCW.restype, g.CreateDCW.argtypes = wt.HDC, [wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ctypes.c_void_p]
        g.CreateCompatibleDC.restype, g.CreateCompatibleDC.argtypes = wt.HDC, [wt.HDC]
        g.CreateDIBSection.restype = wt.HBITMAP
        g.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p),
                                       wt.HANDLE, wt.DWORD]
        g.SelectObject.restype, g.SelectObject.argtypes = wt.HGDIOBJ, [wt.HDC, wt.HGDIOBJ]
        g.BitBlt.restype = wt.BOOL
        g.BitBlt.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD]
        g.DeleteObject.argtypes, g.DeleteDC.argtypes = [wt.HGDIOBJ], [wt.HDC]
        self.g = g
        self.own_src = src_dc is None
        self.src = g.CreateDCW("DISPLAY", None, None, None) if src_dc is None else src_dc
        self.mdc = g.CreateCompatibleDC(self.src)
        self.hbmp, self.arr = self.dib(self.mdc, self.w, self.h)
        self.old = g.SelectObject(self.mdc, self.hbmp)

    @staticmethod
    def dib(dc, w, h):
        """建一块 32 位、从上到下的 DIB，返回 (位图句柄, 指向它像素的 numpy 数组 h×w×4)。"""
        import ctypes
        from ctypes import wintypes as wt

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                        ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                        ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                        ("biClrImportant", wt.DWORD)]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth, bmi.bmiHeader.biHeight = w, -h  # 负高度 = 从上到下
        bmi.bmiHeader.biPlanes, bmi.bmiHeader.biBitCount = 1, 32
        bits = ctypes.c_void_p()
        # 必须声明参数类型：64 位句柄（dc）偶尔大于 2^31，不声明时 ctypes 当 int 传会 OverflowError，
        # 窗口截屏就会失败、退回慢得多的 GDI 截屏（实测帧率从约 50 掉到约 20）
        cds = ctypes.windll.gdi32.CreateDIBSection
        cds.restype = wt.HBITMAP
        cds.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD]
        hbmp = ctypes.windll.gdi32.CreateDIBSection(dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not hbmp or not bits.value:
            raise OSError("CreateDIBSection 失败")
        buf = (ctypes.c_ubyte * (w * h * 4)).from_address(bits.value)
        return hbmp, np.ctypeslib.as_array(buf).reshape(h, w, 4)

    def grab(self):
        if not self.g.BitBlt(self.mdc, 0, 0, self.w, self.h, self.src, self.x, self.y, self.rop):
            raise OSError("BitBlt 失败")
        return self.arr[:, :, :3].copy()

    def close(self):
        if self.mdc:
            self.g.SelectObject(self.mdc, self.old)
            self.g.DeleteObject(self.hbmp)
            self.g.DeleteDC(self.mdc)
            if self.own_src:
                self.g.DeleteDC(self.src)
            self.mdc = None


class LatestFrameReader:
    """后台线程不停地截屏，只保留最新一帧：截下一帧和处理这一帧同时进行。read() 等到有新的一帧再返回。"""

    def __init__(self, grab, max_fps=60.0):
        import threading
        self.grab, self.min_dt = grab, 1.0 / max_fps
        self.cond = threading.Condition()
        self.frame, self.seq, self.read_seq, self.err = None, 0, 0, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                f = self.grab()
            except Exception as e:  # 截屏出错：交给 read() 抛出
                with self.cond:
                    self.err = e
                    self.cond.notify_all()
                return
            with self.cond:
                self.frame, self.seq = f, self.seq + 1
                self.cond.notify_all()
            dt = self.min_dt - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)

    def __call__(self):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.read_seq or self.err is not None or self._stop.is_set(),
                               timeout=2.0)
            if self.err is not None:
                raise self.err
            self.read_seq = self.seq
            return self.frame

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


class WindowGrabber:
    """直接读取游戏所在窗口自己的画面（PrintWindow，PW_RENDERFULLCONTENT），而不是"屏幕上看到的样子"。

    好处：盖在上面的描边层不会被读进来（远程控制时描边层必须能被截屏，才能让你看到）。
    region 是屏幕坐标；窗口挪动/改大小会自动跟上。hwnd 只用于自检。
    """
    PW_RENDERFULLCONTENT = 2

    def __init__(self, region, hwnd=None):
        import ctypes
        from ctypes import wintypes as wt
        _dpi_aware()
        self.x, self.y, self.w, self.h = [int(v) for v in region]
        u, g = ctypes.windll.user32, ctypes.windll.gdi32
        u.WindowFromPoint.restype, u.WindowFromPoint.argtypes = wt.HWND, [wt.POINT]
        u.GetAncestor.restype, u.GetAncestor.argtypes = wt.HWND, [wt.HWND, wt.UINT]
        u.PrintWindow.restype, u.PrintWindow.argtypes = wt.BOOL, [wt.HWND, wt.HDC, wt.UINT]
        u.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
        u.GetDC.restype, u.GetDC.argtypes = wt.HDC, [wt.HWND]
        u.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
        g.CreateCompatibleDC.restype, g.CreateCompatibleDC.argtypes = wt.HDC, [wt.HDC]
        g.SelectObject.restype, g.SelectObject.argtypes = wt.HGDIOBJ, [wt.HDC, wt.HGDIOBJ]
        g.DeleteObject.argtypes, g.DeleteDC.argtypes = [wt.HGDIOBJ], [wt.HDC]
        self.u, self.g, self.wt, self.ct = u, g, wt, ctypes
        if hwnd is None:
            pt = wt.POINT(self.x + self.w // 2, self.y + self.h // 2)
            hwnd = u.GetAncestor(u.WindowFromPoint(pt), 2)   # GA_ROOT：所在的顶层窗口
        if not hwnd:
            raise OSError("找不到区域所在的窗口")
        self.hwnd = hwnd
        sdc = u.GetDC(None)
        self.mdc = g.CreateCompatibleDC(sdc)
        u.ReleaseDC(None, sdc)
        self.hbmp = self.old = None
        self.size = (0, 0)

    def _rect(self):
        r = self.wt.RECT()
        self.u.GetWindowRect(self.hwnd, self.ct.byref(r))
        return r.left, r.top, r.right - r.left, r.bottom - r.top

    def grab(self):
        wx, wy, ww, wh = self._rect()
        if (ww, wh) != self.size:               # 窗口大小变了：重建缓冲区
            if self.hbmp:
                self.g.SelectObject(self.mdc, self.old)
                self.g.DeleteObject(self.hbmp)
            self.hbmp, self.arr = GdiGrabber.dib(self.mdc, ww, wh)
            self.old = self.g.SelectObject(self.mdc, self.hbmp)
            self.size = (ww, wh)
        if not self.u.PrintWindow(self.hwnd, self.mdc, self.PW_RENDERFULLCONTENT):
            raise OSError("PrintWindow 失败")
        x0, y0 = self.x - wx, self.y - wy
        if x0 < 0 or y0 < 0 or x0 + self.w > ww or y0 + self.h > wh:
            raise OSError("截取区域超出了窗口范围")
        return self.arr[y0:y0 + self.h, x0:x0 + self.w, :3].copy()

    def close(self):
        if self.mdc:
            if self.hbmp:
                self.g.SelectObject(self.mdc, self.old)
                self.g.DeleteObject(self.hbmp)
            self.g.DeleteDC(self.mdc)
            self.mdc = None


def _same_picture(a, b):
    """两张截图是不是同一个画面（只在内存里比数字）。"""
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (64, 40),
                                  interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    sa, sb = small(a), small(b)
    sa, sb = sa - sa.mean(), sb - sb.mean()
    flat = np.linalg.norm(sa) < 1e-3 and np.linalg.norm(sb) < 1e-3
    ncc = float(sa @ sb / (np.linalg.norm(sa) * np.linalg.norm(sb) + 1e-6))
    return a.shape == b.shape and (ncc > 0.7 or flat) and abs(float(a.mean()) - float(b.mean())) < 25


def make_fast_grabber(region, args):
    """选截屏方式（第一次截屏时和 PIL 截的结果比对，只在内存里比数字，不一致就换下一种）：
    1) 直接读窗口画面（描边层不会被读进来）  2) GDI 截屏（快）  3) PIL 截屏
    返回 (截一帧的函数, 要关闭的对象或 None, 方式名)。"""
    pil = make_grabber(region)
    pil_bgr = lambda: pil(color="bgr")
    want = getattr(args, "capture", "auto")
    if want == "pil":
        return pil_bgr, None, "pil"
    ref = pil_bgr()
    if want in ("auto", "window"):
        try:
            wg = WindowGrabber(region)
            if _same_picture(wg.grab(), ref):
                print("截屏方式: 直接读取游戏窗口（描边层不会被读进来，不影响识别）")
                return wg.grab, wg, "window"
            wg.close()
            print("截屏方式: 直接读窗口的画面和屏幕上的不一致，改用 GDI")
        except Exception as e:
            print(f"截屏方式: 不能直接读窗口（{e}），改用 GDI")
    try:
        gg = GdiGrabber(region)
        if _same_picture(gg.grab(), ref):
            print("截屏方式: GDI（快速）")
            return gg.grab, gg, "gdi"
        gg.close()
        print("截屏方式: PIL（GDI 截出来的和 PIL 不一致，已退回）")
    except Exception as e:
        print(f"截屏方式: PIL（GDI 不可用：{e}）")
    return pil_bgr, None, "pil"


def make_grabber(region):
    """返回一个函数，每次调用截取一帧灰度图（只在内存中）。"""
    from PIL import ImageGrab
    _dpi_aware()
    x, y, w, h = region
    bbox = (x, y, x + w, y + h)

    def grab(color=False):
        shot = ImageGrab.grab(bbox=bbox, all_screens=True)
        if color == "bgr":  # 只要彩色图
            return cv2.cvtColor(np.asarray(shot.convert("RGB")), cv2.COLOR_RGB2BGR)
        if color:  # 返回 (BGR 彩色, 灰度)，初始化时用来找遮挡物
            bgr = cv2.cvtColor(np.asarray(shot.convert("RGB")), cv2.COLOR_RGB2BGR)
            return bgr, np.asarray(shot.convert("L")).copy()
        return np.asarray(shot.convert("L")).copy()
    return grab


class SafeVideoWriter:
    """cv2.VideoWriter 在 Windows 上写不了含中文的路径：先写到临时文件（纯英文路径），结束时再移动过去。
    目标文件夹不存在会自动创建。"""

    def __init__(self, path, fps, size):
        import os
        import tempfile
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        fd, self.tmp = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        self.w = cv2.VideoWriter(self.tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def isOpened(self):
        return self.w.isOpened()

    def write(self, frame):
        self.w.write(frame)

    def release(self):
        import os
        import shutil
        self.w.release()
        if os.path.exists(self.tmp):
            shutil.move(self.tmp, self.path)


def get_cursor():
    """鼠标在屏幕上的位置（物理像素）。只读坐标，不截屏。"""
    import ctypes
    from ctypes import wintypes
    _dpi_aware()
    pt = wintypes.POINT()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
    return pt.x, pt.y


def set_cursor(x, y):
    """把鼠标移到屏幕坐标 (x, y)（物理像素）。只移动，不点击。"""
    import ctypes
    _dpi_aware()
    ctypes.windll.user32.SetCursorPos(int(round(x)), int(round(y)))


class MouseFollower:
    """让鼠标跟着识别到的位置走（只移动、不点击），用来直观看追踪结果。

    平滑移动：后台线程每秒约 RATE 次把鼠标往最新的识别位置挪一点（指数平滑，时间常数 smooth 秒），
    并限制最大速度，所以识别位置突然跳动时鼠标是滑过去的，不会瞬移。smooth=0 时直接跳到识别位置。
    你自己一动鼠标（鼠标不在脚本上次放的位置附近），就暂停跟随 PAUSE 秒，把鼠标还给你。
    """
    PAUSE = 2.0
    TAKEOVER_PX = 25
    RATE = 120.0        # 每秒移动鼠标的次数
    MAX_SPEED = 2500.0  # 鼠标最大速度（像素/秒）：很远的跳动也要滑 0.3~0.5 秒

    def __init__(self, smooth=0.12):
        import threading
        self.smooth = max(0.0, float(smooth))
        self.target = None      # 最新识别位置（主循环写，线程读）
        self.pos = None         # 鼠标当前（浮点）位置
        self.last = None        # 上次放鼠标的位置（整数），用来判断你有没有自己动鼠标
        self.paused_until = 0.0
        self.checked = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update(self, x, y):
        self.target = (float(x), float(y))

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _loop(self):
        dt = 1.0 / self.RATE
        t_prev = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(dt)
            now = time.perf_counter()
            step_t, t_prev = now - t_prev, now
            tgt = self.target
            if tgt is None:
                continue
            try:
                cx, cy = get_cursor()
            except Exception:
                continue
            if self.last is not None and np.hypot(cx - self.last[0], cy - self.last[1]) > self.TAKEOVER_PX:
                self.paused_until = now + self.PAUSE   # 你动了鼠标
                self.last = None
            if now < self.paused_until:
                self.pos = None                        # 恢复时从鼠标当时的位置开始滑
                continue
            if self.pos is None:
                self.pos = (float(cx), float(cy)) if self.checked else tgt
            if self.smooth <= 0:
                nx, ny = tgt
            else:
                k = 1.0 - np.exp(-step_t / self.smooth)
                dx, dy = (tgt[0] - self.pos[0]) * k, (tgt[1] - self.pos[1]) * k
                n = np.hypot(dx, dy)
                cap = self.MAX_SPEED * step_t
                if n > cap:
                    dx, dy = dx * cap / n, dy * cap / n
                nx, ny = self.pos[0] + dx, self.pos[1] + dy
            self.pos = (nx, ny)
            new = (int(round(nx)), int(round(ny)))
            if new != self.last:
                set_cursor(*new)
            self.last = new
            if not self.checked:
                # 第一次移动后读回位置：没动成功就说清楚原因
                self.checked = True
                cx, cy = get_cursor()
                if np.hypot(cx - new[0], cy - new[1]) > 3:
                    print(f"\n[警告] 鼠标没有被移动（想移到 {new}，实际在 {(cx, cy)}）。"
                          "常见原因：游戏以管理员权限运行 → 请用\"以管理员身份运行\"打开终端再试；"
                          "或者游戏锁住了鼠标。")
                else:
                    print(f"\n鼠标已移动到 {new}（识别到的图形中心）")


def record(args):
    """录一段演示：只录游戏区域的画面 + 每帧的鼠标位置（你用鼠标一直跟着正确的图形）。

    生成 <前缀>.mp4（只有区域内的画面，不含鼠标指针）和 <前缀>_mouse.csv（每帧的鼠标坐标）。
    之后用 --video <前缀>.mp4 --gt <前缀>_mouse.csv 对比追踪结果和你的鼠标轨迹。
    """
    import csv
    if args.wait > 0:
        print(f"{args.wait:.0f} 秒后开始录制，请切到游戏画面……")
        time.sleep(args.wait)
    if not args.region:
        args.region = auto_region(args)
    x, y, w, h = args.region
    print("录制区域: --region {} {} {} {}".format(x, y, w, h))
    grab = make_grabber(args.region)
    fps = min(args.fps, 30) if args.fps > 0 else 30
    import os
    vid, csv_path = os.path.abspath(args.record + ".mp4"), os.path.abspath(args.record + "_mouse.csv")
    writer = SafeVideoWriter(vid, fps, (w, h))
    if not writer.isOpened():
        sys.exit(f"无法创建视频文件（临时文件 {writer.tmp}）")
    period = 1.0 / fps
    n, t_start = 0, time.perf_counter()
    print("开始录制：请用鼠标一直跟着正确的图形。按 Ctrl+C 结束"
          + (f"（或 {args.seconds:.0f} 秒后自动结束）" if args.seconds > 0 else ""))
    try:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as fcsv:
            wr = csv.writer(fcsv)
            wr.writerow(["frame", "t", "mouse_x", "mouse_y", "rel_x", "rel_y"])
            while args.seconds <= 0 or time.perf_counter() - t_start < args.seconds:
                t0 = time.perf_counter()
                frame = grab(color="bgr")
                mx, my = get_cursor()
                writer.write(frame)
                wr.writerow([n, f"{t0 - t_start:.3f}", mx, my, mx - x, my - y])
                n += 1
                if n % 15 == 0:
                    print(f"\r已录 {n} 帧（{n / max(t0 - t_start, 1e-6):.1f} fps）", end="", flush=True)
                dt = period - (time.perf_counter() - t0)
                if dt > 0:
                    time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        writer.release()
        print(f"\n录好了：{n} 帧\n  画面: {vid}\n  鼠标: {csv_path}")
        print(f"对比命令: python screen_faint_tracking.py --video \"{vid}\" --gt \"{csv_path}\"")


def load_gt(path):
    """读鼠标轨迹：返回 {帧号: (区域内 x, 区域内 y)}。"""
    import csv
    gt = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            gt[int(row["frame"])] = (float(row["rel_x"]), float(row["rel_y"]))
    return gt


def open_source(args):
    """打开画面来源。返回 (第一帧 BGR, 读下一帧的函数 -> BGR 或 None, 区域左上角 (x,y), 是否实时)。"""
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            sys.exit(f"打不开视频: {args.video}")
        ok, f = cap.read()
        if not ok:
            sys.exit("视频是空的")
        if args.region:
            x, y, w, h = args.region
        else:
            r = find_sand_region(f, hue=tuple(args.sand_hue), min_sat=args.sand_min_sat,
                                 min_val=args.sand_min_val)
            x, y, w, h = r if r else (0, 0, f.shape[1], f.shape[0])
            print("视频里的沙色区域: --region {} {} {} {}".format(x, y, w, h))

        def read():
            ok, f = cap.read()
            return f[y:y + h, x:x + w] if ok else None
        return f[y:y + h, x:x + w], read, (x, y), False

    if args.wait > 0:
        time.sleep(args.wait)
    if not args.region:
        args.region = auto_region(args)
        print("自动找到沙色区域: --region {} {} {} {}".format(*args.region))
    grab, gdi, kind = make_fast_grabber(args.region, args)
    reader = LatestFrameReader(grab)          # 后台线程截屏，和识别同时进行
    reader.gdi = gdi if kind == "gdi" else None
    reader.kind = kind
    if gdi is not None:
        close_reader = reader.close
        reader.close = lambda: (close_reader(), gdi.close())
    return reader(), reader, tuple(args.region[:2]), True


def background_moves(f0, f1):
    """两帧之间背景有没有整体平移（> 1 px）。"""
    a = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    (dx, dy), r = cv2.phaseCorrelate(a, b, cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F))
    return r > 0.2 and np.hypot(dx, dy) > 1.0


def run(args):
    first, read, (ox, oy), live = open_source(args)
    if args.detect_only:
        return
    # 1) 先判断模式（auto = 看接下来几帧背景有没有整体平移）。这里存原始帧，等定了分辨率再缩放
    det_s = min(1.0, 800.0 / max(first.shape[:2]))
    D = lambda f: f if det_s == 1.0 else cv2.resize(f, None, fx=det_s, fy=det_s, interpolation=cv2.INTER_AREA)
    pending = []
    mode = args.mode
    if mode == "auto":
        # 这个游戏的背景迟早会平移，但开头（倒计时阶段）可能是静止的，靠开头几帧判断会判错，
        # 所以 auto 直接用 motion（背景静止时它也能工作：白色阶段直接抠白色图形，之后看运动）。
        # 真要用静态背景的老方法请加 --mode static
        mode = "auto"
        print("模式: auto（rigid + motion 一起跑，开局后自动选：白色褪得慢用 rigid，褪得快用 motion；"
              "也可以指定 --mode rigid / motion / static）")

    # 2) 工作分辨率：motion 模式长边约 400px（实测：帧率比分辨率重要得多，
    #    10fps→约 55%，15fps→约 83%，30fps→约 88% 跟对；分辨率从 400 提到 900 几乎不提高准确率，却慢 3~4 倍）；
    #    static 模式找的是很淡的小图形，保留到 1200px
    if args.scale:
        scale = args.scale
    else:
        scale = min(1.0, {"motion": 400.0, "rigid": 800.0, "auto": 800.0, "record": 800.0, "spin": 800.0, "outline": 800.0}.get(mode, 1200.0) / max(first.shape[:2]))
    S = (lambda f: f) if scale == 1.0 else         (lambda f: cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    f0 = S(first)
    pending = [S(f) for f in pending]
    if scale != 1.0:
        print(f"工作分辨率缩放 {scale:.2f}（坐标输出已换算回原始像素）")

    box = None
    if args.select:
        # 只在你的屏幕上弹窗让你框选，选完立即关闭
        box = cv2.selectROI("select target (Enter/Space confirm, c cancel)", f0, False, False)
        cv2.destroyAllWindows()
        if box[2] == 0 or box[3] == 0:
            sys.exit("没有框选目标")

    decoys = None
    if mode == "record":
        # 只录画面（配合 --save-run），不识别：用来给新追踪器攒测试数据，帧率不受识别速度影响
        class _Rec:
            radius = 10
        trk = _Rec()
        _dummy = dict(x=0.0, y=0.0, deg=0.0, mode="measure", snr=0.0, aim=(0.0, 0.0),
                      contour=np.zeros((3, 2), np.float32), edge=None, d=(0.0, 0.0))
        step = lambda f: _dummy
        print("只录制，不识别")
    elif mode == "outline":
        trk = OutlineSpinTracker(f0, box=box, scale=scale, lead=args.lead)
        step = trk.step
        print(f"初始化完成：X（白色图形）中心=({trk.x / scale + ox:.0f}, {trk.y / scale + oy:.0f})，"
              f"半径 {trk.radius / scale:.0f}px；倒计时测转速，之后追在转的轮廓")
    elif mode == "spin":
        trk = SpinTracker(f0, box=box, scale=scale, lead=args.lead)
        step = trk.step
        print(f"初始化完成：X（白色图形）中心=({trk.x / scale + ox:.0f}, {trk.y / scale + oy:.0f})，"
              f"半径 {trk.radius / scale:.0f}px；倒计时时测它的转速，之后只追在转的那个")
    elif mode == "auto":
        _apply_env_cfg()
        mscale = min(scale, 400.0 / max(first.shape[:2]))
        trk = HybridTracker(f0, box, scale, mscale, args.lead, args.search)
        step = trk.step
        print(f"初始化完成：X（白色图形）中心=({trk.x / scale + ox:.0f}, {trk.y / scale + oy:.0f})，"
              f"半径 {trk.radius / scale:.0f}px")
    elif mode == "rigid":
        _apply_env_cfg()
        trk = RigidTemplateTracker(f0, box=box, scale=scale, lead=args.lead)
        step = trk.step
        print(f"初始化完成：X（白色图形）中心=({trk.x / scale + ox:.0f}, {trk.y / scale + oy:.0f})，"
              f"半径 {trk.radius / scale:.0f}px，最深处离边缘 {trk.depth / scale:.0f}px")
    elif mode == "motion":
        trk = MotionFaintTracker(f0, box=box, search=args.search)
        step = trk.step
        print(f"初始化完成：X（白色图形）中心=({trk.last['x'] / scale + ox:.0f}, {trk.last['y'] / scale + oy:.0f})")
        if not args.no_decoys:
            decoys = DecoyTracker(trk.shape, f0, (trk.last["x"], trk.last["y"]))
            print(f"找到 {len(decoys.items)} 个和白色图形相似的图形：x" + ", x".join(str(k) for k in decoys.items))
    else:
        occluder = None
        if not args.no_occluder:
            occluder = find_occluders(f0, hue=tuple(args.sand_hue), min_sat=args.sand_min_sat,
                                      min_val=args.sand_min_val)
            if occluder.mean() > 0.5:
                print(f"注意：区域里 {occluder.mean():.0%} 不是沙色，已关闭遮挡物检测")
                occluder = None
        trk = ScreenFaintTracker(cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY), box=box, dark=args.dark,
                                 thresh=args.thresh, search=args.search, min_snr=args.min_snr,
                                 bg_rate=args.bg_rate, occluder=occluder)
        step = lambda f: trk.step(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        print(f"初始化完成：中心=({trk.kf.statePost[0, 0] / scale + ox:.0f}, "
              f"{trk.kf.statePost[1, 0] / scale + oy:.0f})")
        occ_frac = 0.0 if trk.occ is None else trk.occ.mean()
        print(f"遮挡物：占区域 {occ_frac:.1%}（预览里紫色；不对就加 --no-occluder）")

    dlist = []           # 当前帧的相似图形 [(编号, x, y, 角度)]（工作坐标）
    gt = load_gt(args.gt) if args.gt else None
    errs = []  # (帧号, 误差 px, 模式)
    rad = trk.radius / scale  # 目标半径（原始像素）

    # 截屏模式默认：不开窗口，让鼠标跟着识别到的图形走（--show 开预览窗口，--no-follow 不动鼠标）
    follower = None
    if live and not args.no_follow:
        smooth = args.mouse_smooth if args.mouse_smooth is not None else (0.03 if mode in ("rigid", "auto", "spin") else 0.12)
        follower = MouseFollower(smooth=smooth)
        print("鼠标会跟着识别到的图形移动（只移动、不点击）。你自己动一下鼠标就暂停 2 秒；Ctrl+C 退出")
    args.no_show = not args.show

    # 截屏模式默认：在游戏区域上画描边（透明、可点透、不会被截进去），左上角显示帧号
    overlay = None
    if live and not args.no_overlay:
        try:
            om = args.overlay_mode
            overlay = Overlay((ox, oy, first.shape[1], first.shape[0]), exclude=(om == "A"), click_through=(om != "C"))
            if getattr(read, "kind", "") == "window":
                overlay.invisible_to_us = True       # 直接读窗口画面：描边层本来就读不进来
            else:
                overlay.probe((ox, oy), getattr(read, "gdi", None) is not None)
            if not overlay.excluded:
                print("描边层：识别用的截屏" + ("截不到描边，不影响识别" if overlay.invisible_to_us
                                            else "会截到描边 → 描边往外扩 30px 画，并让识别忽略描边位置（可能略影响准确率）"))
            print("描边层已打开：红色 = X（白色图形，分 8 段：亮红实线 = 这段看见了，暗红虚线 = 被挡/看不清）；"
                  "青色 = 和它相似的其他图形 x1, x2, ...；区域左上角白字是帧号"
                  + ("\n[注意] 没能把描边层排除在截屏之外（已自动按上面说的方式处理）"
                     if om == "A" and not overlay.excluded else ""))
        except Exception as e:
            print(f"[注意] 描边层打不开（{e}），只用鼠标跟随")
            overlay = None
    # 截屏模式默认逐帧记录，方便事后按帧号复查
    if live and not args.save_run and not args.no_save:
        import os
        args.save_run = os.path.join(r"D:\录制", time.strftime("run_%Y%m%d_%H%M%S"))

    win = "faint tracking (q to quit)"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    writer = None
    run_vid = run_log = None
    if args.save_run:
        # 保存这次运行：追踪器实际处理的每一帧（工作分辨率，只有游戏区域）+ 每帧的识别结果，用来事后逐帧复查
        import csv
        import os
        run_vid = SafeVideoWriter(args.save_run + ".mp4", 30, (f0.shape[1], f0.shape[0]))
        run_vid.write(f0)
        os.makedirs(os.path.dirname(os.path.abspath(args.save_run)) or ".", exist_ok=True)
        run_log_f = open(args.save_run + "_track.csv", "w", newline="", encoding="utf-8-sig")
        run_log = csv.writer(run_log_f)
        run_log.writerow(["frame", "t", "x", "y", "deg", "mode", "snr", "screen_x", "screen_y", "scale", "ox", "oy",
                          "decoys(编号:屏幕x:屏幕y)", "epoch"])
    t_run0 = time.perf_counter()
    vfps = 30.0
    if args.video:
        _c = cv2.VideoCapture(args.video)
        vfps = _c.get(cv2.CAP_PROP_FPS) or 30.0
        _c.release()
    overlay_meas = True
    period = 1.0 / args.fps if (live and args.fps > 0) else 0
    i, t_last, fps = 0, time.perf_counter(), 0.0
    try:
        while args.frames <= 0 or i < args.frames:
            t0 = time.perf_counter()
            if args.max_seconds > 0 and t0 - t_run0 > args.max_seconds:
                break
            if pending:
                f = pending.pop(0)
            else:
                f = read()
                if f is None:
                    break
                f = S(f)
            t_cap = time.time()   # 这一帧拿到的时刻（系统时钟，用来和游戏里的记录对齐）
            if f.shape != f0.shape:
                sys.exit("\n画面尺寸变了（分辨率/缩放改变？），请重新运行")
            if not live and mode in ("rigid", "spin", "auto", "outline"):
                r = step(f, t=(i + 1) / vfps)   # 读视频：用视频里的时间（转速是按秒算的），不用处理时间
            else:
                r = step(f)
            i += 1
            if follower is not None and args.mouse_smooth is None and getattr(trk, "choice", None) == "motion":
                follower.smooth = 0.12
            if decoys is not None and r["mode"] != "dup":
                dlist = decoys.update(f, r["d"], (r["x"], r["y"]), getattr(trk, "ext_mask", None))
            if run_log is not None:
                run_vid.write(f)
                run_log.writerow([i, f"{time.perf_counter() - t_run0:.3f}", f"{r['x']:.1f}", f"{r['y']:.1f}",
                                  f"{r['deg'] % 360:.1f}", r["mode"], f"{r['snr']:.2f}",
                                  f"{r['x'] / scale + ox:.1f}", f"{r['y'] / scale + oy:.1f}", f"{scale:.4f}", ox, oy,
                                  ";".join(f"{k}:{dx / scale + ox:.0f}:{dy / scale + oy:.0f}" for k, dx, dy, _ in dlist),
                                  f"{t_cap:.4f}"])
            if gt is not None and i in gt:
                gx, gy = gt[i]
                if 0 <= gx < first.shape[1] and 0 <= gy < first.shape[0]:  # 鼠标在区域内才算
                    errs.append((i, float(np.hypot(r["x"] / scale + ox - gx, r["y"] / scale + oy - gy)), r["mode"]))
            if follower is not None and r["mode"] != "dup":
                ax, ay = r.get("aim", (r["x"], r["y"]))
                follower.update(ax / scale + ox, ay / scale + oy)
            if overlay is not None:
                segs = [(p / scale, seen) for p, seen in r["segments"]] if r.get("segments") else None
                dshow = [(k, decoys.contour(dx, dy, da) / scale, dx / scale, dy / scale) for k, dx, dy, da in dlist]
                overlay.show(r["contour"] / scale, r["x"] / scale, r["y"] / scale,
                             f"#{i}", r["mode"] == "measure" or (r["mode"] == "dup" and overlay_meas), segs, dshow,
                             exact=bool(r.get("white")))
                if hasattr(trk, "ext_mask"):
                    trk.ext_mask = overlay.mask(f0.shape[:2], scale)
                if r["mode"] != "dup":
                    overlay_meas = r["mode"] == "measure"
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6)
            t_last = now
            print(f"\r#{i:<6} ({r['x'] / scale + ox:7.1f}, {r['y'] / scale + oy:7.1f}) {r['deg'] % 360:6.1f}°  "
                  f"{r['mode']:<7} snr={r['snr']:6.1f}  {fps:5.1f} fps"
                  + (f"  相似{len(dlist)}" if decoys is not None else ""), end="", flush=True)
            if not args.no_show or args.out_video:
                vis = draw(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), trk, r)
                if args.out_video:
                    if writer is None:
                        writer = SafeVideoWriter(args.out_video, 30, (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if not args.no_show:
                    cv2.imshow(win, vis)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
            dt = period - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if writer is not None:
            writer.release()
            print(f"标注视频已保存: {args.out_video}")
        if follower is not None:
            follower.stop()
        if overlay is not None:
            overlay.close()
        if hasattr(read, "close"):
            read.close()
        if run_log is not None:
            run_vid.release()
            run_log_f.close()
            print(f"这次运行已保存: {args.save_run}.mp4 和 {args.save_run}_track.csv（{i} 帧）")
            print("看到哪一帧出问题，把描边左上角的帧号（#数字）告诉我就行")
        cv2.destroyAllWindows()
        if errs:
            report_gt(errs, rad)


def report_gt(errs, rad):
    """和鼠标轨迹对比的结果：每 30 帧一段，误差、跟对的比例（离鼠标 < 半个目标半径算跟对）。"""
    e = np.array([x[1] for x in errs])
    print(f"\n== 和鼠标轨迹对比（目标半径约 {rad:.0f}px；离鼠标 < {rad / 2:.0f}px 算跟对）==")
    print(f"{'帧':>9} {'平均误差':>8} {'最大误差':>8} {'跟对':>6} {'测到':>6}")
    for a in range(0, len(errs), 30):
        seg = errs[a:a + 30]
        se = np.array([x[1] for x in seg])
        print(f"{seg[0][0]:>4}-{seg[-1][0]:<4} {se.mean():>8.0f} {se.max():>8.0f} "
              f"{np.mean(se < rad / 2):>6.0%} {np.mean([x[2] == 'measure' for x in seg]):>6.0%}")
    print(f"总计 {len(e)} 帧：跟对 {np.mean(e < rad / 2):.0%}，平均误差 {e.mean():.0f}px，中位数 {np.median(e):.0f}px")
    bad = [x[0] for x in errs if x[1] >= rad / 2]
    if bad:
        print(f"第一次跟错在第 {bad[0]} 帧")


# ---------------------------------------------------------------- self test (不碰屏幕)
def selftest(snap_dir=None):
    """合成画面：和 demo 不同的尺寸、背景亮度缓慢漂移、目标贴边经过，亮/暗两种极性各跑一次。"""
    H, W, N = 540, 860, 360
    shape = np.array([[0, -45], [15, -16], [45, -12], [23, 10], [31, 41],
                      [0, 23], [-31, 41], [-23, 10], [-45, -12], [-15, -16]], np.float32)

    def gt(i):
        cx = W / 2 + (W / 2 - 40) * np.sin(i * 0.012)  # 会经过左右边缘附近
        cy = H / 2 + 150 * np.sin(i * 0.019 + 0.8)
        a = 1.0 if i < 40 else (1.0 - 0.95 * (i - 40) / 160 if i < 200 else
                                0.05 * (1 - (i - 200) / 60) if i < 260 else 0.0)
        return cx, cy, i * 1.2, a

    for dark in (False, True):
        rng = np.random.default_rng(1)
        bg = np.zeros((H, W), np.float32)
        for k, amp in ((61, 50), (21, 30), (7, 15)):
            n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (k, k), 0)
            bg += amp * n / n.std()
        bg = np.clip(125 + bg, 40, 200)
        target = 10.0 if dark else 255.0

        def frame(i):
            cx, cy, deg, a = gt(i)
            m = render_mask(shape, cx, cy, deg, (H, W)) * a
            drift = 8 * np.sin(i * 0.01)  # 整体亮度缓慢漂移
            f = (bg + drift) * (1 - m) + target * m + rng.normal(0, 4, (H, W))
            return np.clip(f, 0, 255).astype(np.uint8)

        f0 = frame(0)
        trk = ScreenFaintTracker(f0, box=(int(gt(0)[0]) - 70, int(gt(0)[1]) - 70, 140, 140), dark=dark)
        def iou(poly, gmask):
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
            m = m > 0
            return (m & gmask).sum() / max((m | gmask).sum(), 1)

        rows, snaps = [], []
        for i in range(1, N):
            fi = frame(i)
            r = trk.step(fi)
            gx, gy, gdeg, a = gt(i)
            gmask = render_mask(shape, gx, gy, gdeg, (H, W)) > 0.5
            e_iou = iou(r["edge"], gmask) if r["edge"] is not None else np.nan
            rows.append((i, a, np.hypot(r["x"] - gx, r["y"] - gy), r["mode"],
                         iou(r["contour"], gmask), e_iou))
            if i in (20, 120, 180, 240, 330):
                v = draw(fi, trk, r)
                cv2.putText(v, f"#{i} a={a:.3f}", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                snaps.append(cv2.resize(v, (W // 2, H // 2)))
        if snap_dir:
            out = f"{snap_dir}/selftest_outline_{'dark' if dark else 'bright'}.png"
            cv2.imwrite(out, np.vstack([np.hstack(snaps[:3]), np.hstack(snaps[3:] + [np.zeros_like(snaps[0])])]))
            print("saved", out)

        print(f"\n== selftest {'dark' if dark else 'bright'} target, {W}x{H} ==")
        print(f"{'frames':>10} {'opacity':>14} {'mean err':>9} {'max err':>8} {'measured':>9}"
              f" {'outlineIoU':>10} {'edge%':>6} {'edgeIoU':>8}")
        for s in range(0, len(rows), 40):
            seg = rows[s:s + 40]
            errs = [row[2] for row in seg]
            meas = sum(row[3] == "measure" for row in seg) / len(seg)
            m_iou = np.mean([row[4] for row in seg])
            e = [row[5] for row in seg if not np.isnan(row[5])]
            e_iou = f"{np.mean(e):8.2f}" if e else f"{'-':>8}"
            print(f"{seg[0][0]:>4}-{seg[-1][0]:<5} {seg[0][1]:>6.3f}->{seg[-1][1]:<6.3f} "
                  f"{np.mean(errs):>9.1f} {np.max(errs):>8.1f} {meas:>8.0%}"
                  f" {m_iou:>10.2f} {len(e) / len(seg):>6.0%} {e_iou}")


def selftest_occlusion(snap_dir=None):
    """合成画面复现"往下飘、底边被遮挡"：
      bar   ：区域底部有一条不透明的灰色条（像滑块条/提示栏），图形飘下去会钻到它后面
      edge  ：没有条，图形直接飘出截屏区域的下边界（一半在画面外）
    图形先清楚可见，然后变淡到 floor 不透明度并保持；向下飘到最低点后再回来。
    """
    H, W, N = 540, 860, 420
    shape = np.array([[0, -45], [15, -16], [45, -12], [23, 10], [31, 41],
                      [0, 23], [-31, 41], [-23, 10], [-45, -12], [-15, -16]], np.float32)
    sand = np.array([110, 170, 205], np.float32)  # BGR 沙色
    BAR_Y = 470

    for case in ("bar", "edge"):
        for floor in (0.1, 0.03):
            rng = np.random.default_rng(2)
            tex = np.zeros((H, W), np.float32)
            for k, amp in ((61, 0.6), (21, 0.3), (7, 0.15)):
                n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (k, k), 0)
                tex += amp * n / n.std()
            bg = np.clip(sand * (1 + 0.15 * tex[..., None]), 0, 255)
            bar = np.zeros((H, W), bool)
            if case == "bar":
                bar[BAR_Y:] = True
                bg[bar] = (70, 70, 70)

            def gt(i):
                cx = W / 2 + 200 * np.sin(i * 0.01)
                amp = 215 if case == "bar" else 265           # bar: 最低到 y≈485；edge: 最低到 y≈535
                cy = 270 + amp * np.sin(i * 0.02)
                a = 1.0 if i < 40 else max(floor, 1.0 - (1.0 - floor) * (i - 40) / 80)
                return cx, cy, i * 1.2, a

            def frame(i):
                cx, cy, deg, a = gt(i)
                m = render_mask(shape, cx, cy, deg, (H, W)) * a
                m[bar] = 0                                    # 条在图形前面
                f = bg * (1 - m[..., None]) + 255 * m[..., None] + rng.normal(0, 3, (H, W, 1))
                return np.clip(f, 0, 255).astype(np.uint8)

            def visible(i):
                cx, cy, deg, _ = gt(i)
                m = render_mask(shape, cx, cy, deg, (H + 200, W)) > 0.5  # 多画 200 行，算出画面的部分
                tot = m.sum()
                m = m[:H] & ~bar
                return m.sum() / max(tot, 1)

            for use_mask in ((False, True) if case == "bar" else (False,)):
                c0 = frame(0)
                kw = {}
                if use_mask:
                    kw["occluder"] = find_occluders(c0)
                g0 = gt(0)
                trk = ScreenFaintTracker(cv2.cvtColor(c0, cv2.COLOR_BGR2GRAY),
                                         box=(int(g0[0]) - 70, int(g0[1]) - 70, 140, 140), search=60, **kw)
                rows, snaps = [], []
                for i in range(1, N):
                    ci = frame(i)
                    gi = cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY)
                    r = trk.step(gi)
                    gx, gy, _, a = gt(i)
                    rows.append((i, a, visible(i), np.hypot(r["x"] - gx, r["y"] - gy), r["mode"]))
                    if snap_dir and i in (60, 130, 160, 200, 260, 330):
                        v = draw(gi, trk, r)
                        cv2.circle(v, (int(gx), int(gy)), 3, (0, 0, 255), -1)
                        cv2.putText(v, f"#{i}", (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        snaps.append(cv2.resize(v, (W // 2, H // 2)))
                tag = f"{case}_a{floor}_{'mask' if use_mask else 'nomask'}"
                if snap_dir:
                    out = f"{snap_dir}/selftest_occl_{tag}.png"
                    cv2.imwrite(out, np.vstack([np.hstack(snaps[:3]), np.hstack(snaps[3:])]))
                lost = sum(row[3] > 15 for row in rows)
                print(f"\n== occlusion selftest: {tag}  (lost frames err>15px: {lost}/{len(rows)}) ==")
                print(f"{'frames':>10} {'opacity':>7} {'visible':>13} {'mean err':>9} {'max err':>8} {'measured':>9}")
                for s in range(0, len(rows), 30):
                    seg = rows[s:s + 30]
                    errs = [row[3] for row in seg]
                    vis = [row[2] for row in seg]
                    meas = sum(row[4] == "measure" for row in seg) / len(seg)
                    print(f"{seg[0][0]:>4}-{seg[-1][0]:<5} {seg[-1][1]:>7.2f} {min(vis):>5.0%}..{max(vis):<5.0%}"
                          f" {np.mean(errs):>9.1f} {np.max(errs):>8.1f} {meas:>8.0%}")


def selftest_rotation(polar=True):
    """合成画面复现"转动几次就跟丢"：慢转 -> 快转(12°/帧) -> 突然跳 40° -> 每帧随机来回转，同时变淡。
    polar=False 时关掉极坐标转角估计（= 旧版本，只在预测角度 ±6° 里找），用来对比。"""
    H, W, N = 540, 860, 300
    shape = np.array([[0, -45], [15, -16], [45, -12], [23, 10], [31, 41],
                      [0, 23], [-31, 41], [-23, 10], [-45, -12], [-15, -16]], np.float32)
    rng = np.random.default_rng(3)
    tex = np.zeros((H, W), np.float32)
    for k, amp in ((61, 50), (21, 30), (7, 15)):
        n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (k, k), 0)
        tex += amp * n / n.std()
    bg = np.clip(125 + tex, 40, 200)

    degs, d = [], 0.0
    for i in range(N):
        if i < 40:
            d += 2
        elif i < 120:
            d += 12
        elif i < 220:
            d += 40 if i % 8 == 0 else 0
        else:
            d += rng.uniform(-30, 30)
        degs.append(d)

    def gt(i):
        a = 1.0 if i < 40 else (max(0.1, 1 - 0.9 * (i - 40) / 80) if i < 120 else
                                max(0.03, 0.1 - 0.07 * (i - 120) / 100) if i < 220 else 0.05)
        return 430 + 120 * np.sin(i * 0.02), 270 + 90 * np.sin(i * 0.031), degs[i], a

    def frame(i):
        cx, cy, deg, a = gt(i)
        m = render_mask(shape, cx, cy, deg, (H, W)) * a
        return np.clip(bg * (1 - m) + 255 * m + rng.normal(0, 4, (H, W)), 0, 255).astype(np.uint8)

    trk = ScreenFaintTracker(frame(0), box=(int(gt(0)[0]) - 70, int(gt(0)[1]) - 70, 140, 140), search=60)
    if not polar:
        trk._estimate_angle = lambda *a: None
    rows = []
    for i in range(1, N):
        r = trk.step(frame(i))
        gx, gy, gdeg, a = gt(i)
        g = render_mask(shape, gx, gy, gdeg, (H, W)) > 0.5
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(r["contour"]).astype(np.int32)], 1)
        iou = (g & (m > 0)).sum() / max((g | (m > 0)).sum(), 1)
        rows.append((i, a, np.hypot(r["x"] - gx, r["y"] - gy), r["mode"], iou))
    phases = [(1, 39, "slow 2°/f"), (40, 119, "fast 12°/f"), (120, 219, "jump 40°"), (220, 299, "random ±30°")]
    print(f"\n== rotation selftest, polar angle {'ON' if polar else 'OFF'} ==")
    print(f"{'phase':>12} {'opacity':>13} {'mean err':>9} {'max err':>8} {'measured':>9} {'IoU mean':>9} {'IoU<0.7':>8}")
    for lo, hi, name in phases:
        seg = [row for row in rows if lo <= row[0] <= hi]
        ious = [row[4] for row in seg]
        print(f"{name:>12} {seg[0][1]:>5.2f}->{seg[-1][1]:<5.2f} {np.mean([s[2] for s in seg]):>9.1f}"
              f" {np.max([s[2] for s in seg]):>8.1f} {np.mean([s[3] == 'measure' for s in seg]):>8.0%}"
              f" {np.mean(ious):>9.2f} {np.mean(np.array(ious) < 0.7):>8.0%}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="在屏幕区域上追踪逐渐变淡的图形")
    ap.add_argument("--selftest", action="store_true", help="不截屏，用合成数据自检")
    ap.add_argument("--snap-dir", help="selftest 时把几帧边缘可视化存到这个目录")
    ap.add_argument("--region", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                    help="屏幕截取区域（不给则自动找屏幕上的沙色背景区域）")
    ap.add_argument("--detect-only", action="store_true", help="只自动找沙色区域并打印，不追踪")
    ap.add_argument("--sand-hue", nargs=2, type=int, default=[10, 32], metavar=("LO", "HI"),
                    help="沙色色相范围（OpenCV H，0~180）")
    ap.add_argument("--sand-min-sat", type=int, default=60, help="沙色最低饱和度 (0~255)")
    ap.add_argument("--sand-min-val", type=int, default=50, help="沙色最低亮度 (0~255)")
    ap.add_argument("--select", action="store_true", help="先弹窗框选目标")
    ap.add_argument("--dark", action="store_true", help="目标比背景暗")
    ap.add_argument("--thresh", type=int, help="初始化固定阈值（默认 Otsu 自动）")
    ap.add_argument("--search", type=int, default=60, help="每帧搜索半径 px（目标动得快就调大）")
    ap.add_argument("--min-snr", type=float, default=6.0, help="低于此 SNR 不信测量，按预测滑行")
    ap.add_argument("--bg-rate", type=float, default=0.02, help="背景适应速度 (0~1)")
    ap.add_argument("--wait", type=float, default=0, help="开始前等待秒数")
    ap.add_argument("--fps", type=float, default=60, help="帧率上限（0 = 不限）")
    ap.add_argument("--capture", choices=["auto", "window", "gdi", "pil"], default="auto",
                    help="截屏方式：auto = 依次试 直接读窗口 / GDI / PIL（第一次会和 PIL 比对，不一致自动换）；pil = 只用 PIL")
    ap.add_argument("--frames", type=int, default=0, help="只跑这么多帧（0 = 一直跑）")
    ap.add_argument("--max-seconds", type=float, default=0, help="跑这么多秒后自动退出（0 = 一直跑）")
    ap.add_argument("--show", action="store_true", help="显示预览窗口（默认不显示）")
    ap.add_argument("--no-show", action="store_true", help=argparse.SUPPRESS)  # 兼容旧命令：现在默认就不显示
    ap.add_argument("--no-occluder", action="store_true",
                    help="不检测遮挡物（默认把区域里非沙色的大块当成会挡住目标的东西）")
    ap.add_argument("--video", help="从视频文件读画面（不截屏），用来离线测试")
    ap.add_argument("--mode", choices=["auto", "static", "motion", "rigid", "record", "spin", "outline"], default="auto",
                    help="auto: 自动判断背景是否在平移；static: 背景静止；motion: 背景在平移（镜头在动）")
    ap.add_argument("--scale", type=float, default=0,
                    help="工作分辨率缩放（默认自动：长边缩到 ≤1200px）")
    ap.add_argument("--out-video", help="把带标注的画面存成视频（不填则不保存）")
    ap.add_argument("--record", metavar="前缀",
                    help="录演示：只录游戏区域画面 + 每帧鼠标位置，存成 <前缀>.mp4 和 <前缀>_mouse.csv（不追踪）")
    ap.add_argument("--seconds", type=float, default=0, help="--record 录多少秒（0 = 按 Ctrl+C 结束）")
    ap.add_argument("--lead", type=float, default=0.05, metavar="秒",
                    help="rigid 模式：鼠标按速度往前预测多少秒（补偿截屏和移动鼠标的延迟）")
    ap.add_argument("--mouse-smooth", type=float, default=None, metavar="秒",
                    help="鼠标平滑跟随的时间常数（秒，默认 0.12；越大越平滑但越滞后；0 = 直接跳到识别位置）")
    ap.add_argument("--no-follow", action="store_true",
                    help="截屏模式下不移动鼠标（默认鼠标会跟着识别到的图形走，只移动不点击）")
    ap.add_argument("--follow-mouse", action="store_true", help=argparse.SUPPRESS)  # 兼容：现在默认就跟随
    ap.add_argument("--no-overlay", action="store_true", help="截屏模式下不在游戏上画描边")
    ap.add_argument("--no-decoys", action="store_true", help="不找/不标和白色图形相似的其他图形（x1, x2, ...）")
    ap.add_argument("--overlay-test", action="store_true", help="描边层显示测试：屏幕中间依次显示 A/B/C 三个测试框")
    ap.add_argument("--overlay-mode", choices=["A", "B", "C"], default="B",
                    help="描边层设置：B = 不排除截屏 + 可点透（默认，远程控制也看得到）；A = 排除截屏（只有坐在电脑前看得到）；C = 不排除截屏 + 不点透")
    ap.add_argument("--no-save", action="store_true", help="截屏模式下不自动逐帧记录")
    ap.add_argument("--save-run", metavar="前缀",
                    help="保存这次运行：追踪器处理的画面（只有游戏区域）+ 每帧识别结果，存成 <前缀>.mp4 和 <前缀>_track.csv")
    ap.add_argument("--gt", help="鼠标轨迹 csv（--record 生成的），和 --video 一起用，对比追踪结果")
    args = ap.parse_args()

    if args.overlay_test:
        overlay_test()
    elif args.record:
        record(args)
    elif args.selftest:
        selftest(args.snap_dir)
        selftest_occlusion(args.snap_dir)
        selftest_rotation(polar=False)
        selftest_rotation(polar=True)
    else:
        run(args)


if __name__ == "__main__":
    main()
