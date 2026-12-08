import os
"""YOLO-on-stack tracker: frame history -> bg-aligned 3-frame stack -> detect shapes -> multi-object tracking.
The target is identified once (countdown: lone white silhouette, class 'target'), then followed by identity:
every visible shape gets its own constant-velocity track, so when a decoy crosses the target, the two tracks
keep their own momentum instead of the target track jumping onto the decoy."""
import time, collections, numpy as np, cv2
from stack import make_stack, gray, LAG1, LAG2

class YoloStackTracker:
    CONF = 0.05          # detector threshold (low; tracking decides)
    NMS_IOU = 0.85       # keep both boxes when two shapes overlap
    DUP = 12.0           # px: boxes closer than this are the same shape (target/decoy duplicates)
    GATE0, GATE_MISS = 35.0, 25.0   # px: gate = GATE0 + GATE_MISS * misses
    A = 0.6              # position gain
    VWIN = 0.5           # s: velocity = LSQ slope of matched positions in this window
    VMAX = 250.0         # px/s cap
    MERGE = 20.0         # px: a young track this close to another is a duplicate
    YOUNG = 8            # matches: tracks younger than this may be merged away
    CLOSE = 70.0         # px: neighbour distance that freezes velocity
    FREEZE_MAX = 1.5     # s
    A_CLOSE = 0.3        # position gain while close
    MAX_MISS = 15        # frames before a non-target track is dropped
    LEAD = 0.05          # s: aim slightly ahead along the velocity
    MASK_R = 15          # px: our own crosshair (drawn by the game at the mouse) is erased before stacking
    def __init__(self, f0, weights, imgsz=768, device=None, model=None):
        if device is None:   # 有 NVIDIA 显卡用显卡，没有就用 CPU（慢很多）
            import torch; device = 0 if torch.cuda.is_available() else "cpu"
        if model is None:
            from ultralytics import YOLO
            model = YOLO(weights)
            for _ in range(3):   # warm-up (first CUDA calls are slow)
                model.predict(np.zeros((f0.shape[0], f0.shape[1], 3), np.uint8), imgsz=imgsz, device=device, verbose=False)
        self.m = model; self.imgsz, self.device = imgsz, device
        self.hist = collections.deque(maxlen=60)    # (t, gray)
        h, w = f0.shape[:2]
        self.tracks = {}; self.next_id = 0; self.tid = None
        self.x, self.y, self.vx, self.vy = w / 2, h / 2, 0.0, 0.0
        self.t_last = None; self.dets = []
    def _pick(self, t, lag):
        ts = np.array([a for a, _ in self.hist]); return self.hist[int(np.argmin(np.abs(ts - (t - lag))))][1]
    def _erase_mouse(self, f, mouse):
        m = np.zeros(f.shape[:2], np.uint8)
        cv2.circle(m, (int(round(mouse[0])), int(round(mouse[1]))), self.MASK_R, 255, -1)
        x0, y0 = max(int(mouse[0]) - 40, 0), max(int(mouse[1]) - 40, 0)
        sub = f[y0:int(mouse[1]) + 40, x0:int(mouse[0]) + 40]
        if sub.size:
            f = f.copy(); f[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] = cv2.inpaint(sub, m[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]], 5, cv2.INPAINT_TELEA)
        return f
    def _detect(self, st):
        r = self.m.predict(st, imgsz=self.imgsz, conf=self.CONF, iou=self.NMS_IOU, device=self.device, verbose=False)[0]
        B = r.boxes
        if not len(B): return []
        xyxy = B.xyxy.cpu().numpy(); cf = B.conf.cpu().numpy(); cl = B.cls.cpu().numpy().astype(int)
        raw = sorted([((a[0] + a[2]) / 2, (a[1] + a[3]) / 2, c, k) for a, c, k in zip(xyxy, cf, cl)], key=lambda d: -d[2])
        out = []   # merge duplicates: [x, y, conf, p_target]
        for x, y, c, k in raw:
            for o in out:
                if np.hypot(o[0] - x, o[1] - y) < self.DUP:
                    if k == 0: o[3] = max(o[3], c)
                    break
            else:
                out.append([x, y, c, c if k == 0 else 0.0])
        return out
    def step(self, f, t=None, mouse=None):
        t = time.time() if t is None else t
        if mouse is not None: f = self._erase_mouse(f, mouse)
        g = gray(f); self.hist.append((t, g))
        dt = 0.0 if self.t_last is None else t - self.t_last; self.t_last = t
        D = self._detect(make_stack(g, self._pick(t, LAG1), self._pick(t, LAG2)))
        self.dets = [[float(v) for v in d] for d in D]
        # predict
        for tr in self.tracks.values():
            tr["px"], tr["py"] = tr["x"] + tr["vx"] * dt, tr["y"] + tr["vy"] * dt
        # tracks with a neighbour are 'close': detections may be merged boxes -> trust momentum, freeze velocity
        for i, tr in self.tracks.items():
            cl = any(j != i and o["miss"] <= 3 and np.hypot(o["px"] - tr["px"], o["py"] - tr["py"]) < self.CLOSE for j, o in self.tracks.items())
            if cl: tr.setdefault("close_since", t)
            else: tr.pop("close_since", None)
            tr["frozen"] = cl and t - tr["close_since"] < self.FREEZE_MAX and tr["age"] >= 5
        # greedy assignment by distance to prediction
        pairs = []
        for i, tr in self.tracks.items():
            gate = self.GATE0 + self.GATE_MISS * tr["miss"]
            for j, d in enumerate(D):
                dist = np.hypot(d[0] - tr["px"], d[1] - tr["py"])
                if dist < gate: pairs.append((dist, i, j))
        pairs.sort(); used_t, used_d = set(), set()
        for dist, i, j in pairs:
            if i in used_t or j in used_d: continue
            used_t.add(i); used_d.add(j); tr = self.tracks[i]; d = D[j]
            rx, ry = d[0] - tr["px"], d[1] - tr["py"]
            a_ = self.A_CLOSE if tr["frozen"] else self.A
            tr["x"], tr["y"] = tr["px"] + a_ * rx, tr["py"] + a_ * ry
            tr["miss"] = 0; tr["age"] += 1; tr["pt"] = 0.8 * tr["pt"] + 0.2 * d[3]
            if tr["frozen"]: continue
            H = tr.setdefault("h", []); H.append((t, d[0], d[1]))
            while H and t - H[0][0] > self.VWIN: H.pop(0)
            if len(H) >= 3:
                a = np.array(H); tt = a[:, 0] - a[:, 0].mean()
                den = (tt ** 2).sum()
                if den > 1e-6:
                    vx, vy = (tt * (a[:, 1] - a[:, 1].mean())).sum() / den, (tt * (a[:, 2] - a[:, 2].mean())).sum() / den
                    sp = np.hypot(vx, vy)
                    if sp > self.VMAX: vx, vy = vx * self.VMAX / sp, vy * self.VMAX / sp
                    tr["vx"], tr["vy"] = vx, vy
        for i, tr in list(self.tracks.items()):
            if i in used_t: continue
            tr["x"], tr["y"] = tr["px"], tr["py"]; tr["miss"] += 1
            if not tr["frozen"]: tr["vx"] *= 0.97; tr["vy"] *= 0.97
            if i != self.tid and tr["miss"] > self.MAX_MISS: del self.tracks[i]
        for j, d in enumerate(D):
            if j in used_d: continue
            if any(np.hypot(d[0] - tr["x"], d[1] - tr["y"]) < 25 for tr in self.tracks.values()): continue
            self.tracks[self.next_id] = dict(x=d[0], y=d[1], vx=0.0, vy=0.0, miss=0, age=0, pt=d[3]); self.next_id += 1
        # duplicate tracks on one shape: merge; the target id survives and takes over the matched state
        if self.tid is not None:
            T = self.tracks[self.tid]
            for i, tr in list(self.tracks.items()):
                if i == self.tid or tr["miss"] > 0 or tr["age"] >= self.YOUNG: continue
                d = np.hypot(tr["x"] - T["x"], tr["y"] - T["y"])
                if d < self.MERGE or (T["miss"] >= 2 and d < self.GATE0 + self.GATE_MISS * min(T["miss"], 3)):
                    if T["miss"] > 0: T.update({k: tr[k] for k in ("x", "y", "vx", "vy", "h") if k in tr}); T["miss"] = 0
                    del self.tracks[i]
        for i in list(self.tracks):
            if i == self.tid or i not in self.tracks: continue
            for j in list(self.tracks):
                if j == i or j == self.tid or j not in self.tracks or i not in self.tracks: continue
                a, b = self.tracks[i], self.tracks[j]
                if min(a["age"], b["age"]) < self.YOUNG and np.hypot(a["x"] - b["x"], a["y"] - b["y"]) < self.MERGE:
                    del self.tracks[j if b["age"] <= a["age"] else i]
        # identify the target: before lock, the confident 'target' box (countdown silhouette)
        if self.tid is None:
            cand = [(tr["pt"], i) for i, tr in self.tracks.items() if tr["miss"] == 0 and tr["pt"] > 0.4]
            if cand: self.tid = max(cand)[1]
        elif self.tracks[self.tid]["miss"] > 3 * self.MAX_MISS:
            # lost for long: re-acquire the most target-like nearby track
            T = self.tracks[self.tid]
            cand = [(tr["pt"] - np.hypot(tr["x"] - T["x"], tr["y"] - T["y"]) / 300, i) for i, tr in self.tracks.items() if i != self.tid and tr["miss"] == 0]
            if cand: del self.tracks[self.tid]; self.tid = max(cand)[1]
        if self.tid is not None:
            T = self.tracks[self.tid]
            self.x, self.y, self.vx, self.vy = T["x"], T["y"], T["vx"], T["vy"]
        ax, ay = self.x + self.vx * self.LEAD, self.y + self.vy * self.LEAD
        return dict(x=self.x, y=self.y, aim=(ax, ay), conf=0.0 if self.tid is None else float(self.tracks[self.tid]["pt"]), dets=self.dets)


class SimpleYoloTracker(YoloStackTracker):
    """For a detector that recognises the real target (t4+): follow the most confident detection near the last
    position; re-acquire the most confident detection anywhere after HOLD consecutive misses.
    (Tuned offline on stored detections: gate 120 px, conf >= 0.1, hold 10.)"""
    GATE = 120.0; MINC = 0.1; HOLD = 10; DIST_W = 0.5
    SWITCH_MARGIN = float(os.environ.get("SWITCH_MARGIN", 0.3))   # 别处有个检测比正在跟的高这么多置信度……
    SWITCH_N = int(os.environ.get("SWITCH_N", 6))                 # ……连着这么多帧，就换过去跟它（0 = 不换，旧行为）
    GATE_MAX = float(os.environ.get("GATE_MAX", "inf"))          # 跟丢时搜索半径最多放大到多少像素
    CONFIRM_N = int(os.environ.get("CONFIRM_N", 3))              # 远处的弱检测要连着出现几帧才跳过去（0 = 不等，旧行为）
    CONFIRM_CONF = float(os.environ.get("CONFIRM_CONF", 0.5))    # 置信度到这么高的远处检测直接跳，不用等
    CONFIRM_R = 40.0                                             # “同一个地方”的半径（像素）
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.have = False; self.miss = 0; self.better = 0; self.pend = None
    def step(self, f, t=None, mouse=None):
        t = time.time() if t is None else t
        if mouse is not None: f = self._erase_mouse(f, mouse)
        g = gray(f); self.hist.append((t, g))
        D = [d for d in self._detect(make_stack(g, self._pick(t, LAG1), self._pick(t, LAG2))) if d[2] >= self.MINC]
        self.dets = [[float(v) for v in d] for d in D]
        if D:
            if not self.have:
                d = max(D, key=lambda d: d[2]); self.x, self.y = d[0], d[1]; self.have = True
            else:
                gate = min(self.GATE * (1 + self.miss / 5), self.GATE_MAX)
                cand = [(d[2] - self.DIST_W * np.hypot(d[0] - self.x, d[1] - self.y) / self.GATE, d) for d in D
                        if np.hypot(d[0] - self.x, d[1] - self.y) < gate]
                d = None; pend = None
                if cand: d = max(cand, key=lambda c: c[0])[1]
                else:
                    self.miss += 1
                    if self.miss > self.HOLD: d = max(D, key=lambda d: d[2])
                if d is not None and self.CONFIRM_N and d[2] < self.CONFIRM_CONF and np.hypot(d[0] - self.x, d[1] - self.y) > self.GATE:
                    # 目标看不见时别处冒出来的检测：要在同一个地方连着出现 CONFIRM_N 帧才跳过去，一闪而过的诱饵不跟
                    p = self.pend
                    k = p[2] + 1 if p is not None and np.hypot(d[0] - p[0], d[1] - p[1]) < self.CONFIRM_R else 1
                    pend = (d[0], d[1], k)
                    if k < self.CONFIRM_N:
                        if cand: self.miss += 1
                        d = None
                self.pend = pend
                if d is not None:
                    self.x, self.y = d[0], d[1]; self.miss = 0; self.pend = None
                    top = max(D, key=lambda e: e[2])
                    if self.SWITCH_N and top[2] - d[2] >= self.SWITCH_MARGIN:   # 跟着的是弱的，别处一直有强得多的：换过去
                        self.better += 1
                        if self.better >= self.SWITCH_N:
                            self.x, self.y = top[0], top[1]; self.better = 0
                    else:
                        self.better = 0
        elif self.have:
            self.miss += 1; self.pend = None
        return dict(x=self.x, y=self.y, aim=(self.x, self.y), conf=0.0, dets=self.dets)


class CoastTracker(SimpleYoloTracker):
    """SimpleYoloTracker 的改进版（2026-12-04，用 3 个失败录像 + 人工标注的真目标位置调出来的）。
    失败的原因：目标变淡后模型有时几帧看不见它，旧版会在一帧之内跳到 120 px 内任何一个检测上（往往是错的），
    之后一路在错的检测之间跳，真目标重新被看清时又离得太远、不够"高 0.3"，回不去。
    这一版：
      1. 门限很紧，围绕"按目标最近的速度预测的位置"：真目标每帧只动 3~5 px，所以一帧最多认 G0 px 内的检测，
         看不见的每一帧放宽 GROW px（最多 GMAX）；
      2. 看不见时沿着原来的速度继续走（滑行），不去抓附近的错检测；
      3. 滑行超过 HOLD_S 秒才重新找，而且只认连着出现了 TL_N 帧以上的检测（一闪而过的不认）；
      4. 挑战者：别处有个连续出现 CH_N 帧以上的检测，最近的平均置信度比正在跟的高 CH_M 以上（跟的看不见算 0），就换过去。
    回放 3 个录像（对标注）：在目标 40 px 内的帧 旧版 57% -> 这版 71%（附近的参数都在 70~73%）。"""
    G0 = 35.0; GROW = 3.0; GMAX = 160.0; DW = 0.6; VWIN = 0.5; VMAX = 250.0; COAST = 0.97; HOLD_S = 0.5
    TL_R = 30.0; TL_N = 4; TL_C = 0.2; CH_N = 6; CH_M = 0.15; A = 0.2
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.mh = collections.deque(); self.vx = self.vy = 0.0; self.tl = None; self.miss_t = 0.0; self.tls = []; self.cc = 0.0
        f0 = a[0] if a else k["f0"]; self.H, self.W = f0.shape[:2]
    def lock(self, x, y):
        """手动锁定（Ctrl+F7）：从这里重新开始跟"""
        self.x, self.y = float(x), float(y); self.have = True; self.miss = 0; self.miss_t = 0.0
        self.vx = self.vy = 0.0; self.mh.clear(); self.cc = 0.0
    def _tracklets(self, D, t):
        """把每帧的检测按位置连成短轨迹（30 px 内算同一个），记出现了几帧、最近的平均置信度"""
        new = []
        for d in sorted(D, key=lambda d: -d[2]):
            best = None
            for tr in self.tls:
                if tr["used"]: continue
                dd = np.hypot(d[0] - tr["x"], d[1] - tr["y"])
                if dd < self.TL_R and (best is None or dd < best[0]): best = (dd, tr)
            if best:
                tr = best[1]; tr.update(x=d[0], y=d[1], n=tr["n"] + 1, cs=tr["cs"] + d[2], last=t, used=True)
                tr["ce"] = (1 - self.A) * tr["ce"] + self.A * d[2]
            else:
                new.append(dict(x=d[0], y=d[1], n=1, cs=d[2], ce=d[2], last=t, used=True))
        for tr in self.tls:
            if not tr["used"]: tr["ce"] *= (1 - self.A)
        self.tls = [tr for tr in self.tls + new if t - tr["last"] < 0.15]
        for tr in self.tls: tr["used"] = False
    def step(self, f, t=None, mouse=None):
        t = time.time() if t is None else t
        if mouse is not None: f = self._erase_mouse(f, mouse)
        g = gray(f); self.hist.append((t, g))
        D = [d for d in self._detect(make_stack(g, self._pick(t, LAG1), self._pick(t, LAG2))) if d[2] >= self.MINC]
        self.dets = [[float(v) for v in d] for d in D]; D = self.dets
        dt = 0.0 if self.tl is None else t - self.tl; self.tl = t
        self._tracklets(D, t)
        out = lambda: dict(x=self.x, y=self.y, aim=(self.x, self.y), conf=self.cc, dets=self.dets)
        if not self.have:
            if D:
                d = max(D, key=lambda d: d[2]); self.lock(d[0], d[1]); self.mh.append((t, d[0], d[1]))
            return out()
        px, py = self.x + self.vx * dt, self.y + self.vy * dt
        gate = min(self.G0 + self.GROW * self.miss, self.GMAX)
        cand = [(d[2] - self.DW * np.hypot(d[0] - px, d[1] - py) / self.G0, d) for d in D if np.hypot(d[0] - px, d[1] - py) < gate]
        matched = False; c = 0.0
        if cand:
            d = max(cand, key=lambda c: c[0])[1]; self.x, self.y = d[0], d[1]; matched = True; c = d[2]
        else:   # 看不见：沿速度滑行
            self.miss_t += dt; self.x, self.y = px, py; self.vx *= self.COAST; self.vy *= self.COAST
            if self.miss_t > self.HOLD_S:   # 滑行太久：重新找一个连着出现过几帧的检测（离预测位置近的优先）
                el = [tr for tr in self.tls if tr["last"] == t and tr["n"] >= self.TL_N and tr["cs"] / tr["n"] >= self.TL_C]
                if el:
                    tr = max(el, key=lambda tr: tr["cs"] / tr["n"] - self.DW * np.hypot(tr["x"] - px, tr["y"] - py) / 200)
                    self.x, self.y = tr["x"], tr["y"]; self.mh.clear(); self.vx = self.vy = 0.0; matched = True; c = tr["ce"]
        if matched: self.miss = 0; self.miss_t = 0.0; self.mh.append((t, self.x, self.y))
        else: self.miss += 1
        self.x = float(np.clip(self.x, 0, self.W - 1)); self.y = float(np.clip(self.y, 0, self.H - 1))
        while self.mh and t - self.mh[0][0] > self.VWIN: self.mh.popleft()
        if matched and len(self.mh) >= 4:   # 速度 = 最近 VWIN 秒位置的最小二乘斜率
            a = np.array(self.mh); tt = a[:, 0] - a[:, 0].mean()
            if (tt * tt).sum() > 1e-9:
                vx = (tt * (a[:, 1] - a[:, 1].mean())).sum() / (tt * tt).sum(); vy = (tt * (a[:, 2] - a[:, 2].mean())).sum() / (tt * tt).sum()
                s = np.hypot(vx, vy); k = min(1.0, self.VMAX / s) if s > 0 else 1.0; self.vx, self.vy = vx * k, vy * k
        self.cc = (1 - self.A) * self.cc + self.A * c
        # 挑战者：别处一个持续出现、最近明显更强的检测 -> 换过去
        el = [tr for tr in self.tls if tr["last"] == t and tr["n"] >= self.CH_N and np.hypot(tr["x"] - self.x, tr["y"] - self.y) > self.TL_R
              and tr["ce"] - self.cc >= self.CH_M]
        if el:
            tr = max(el, key=lambda tr: tr["ce"]); self.lock(tr["x"], tr["y"]); self.cc = tr["ce"]; self.mh.append((t, self.x, self.y))
        return out()


def white_blob(f, MINV=200, MAXS=40, AMIN=3000, mask=False):
    """倒计时时的白色图形：找画面中间附近最大的一块纯白（三个颜色都 >= MINV、颜色差 <= MAXS），返回 (中心 x, 中心 y, 面积) 或 None。
    在缩小一半的图上找（约 1 ms），坐标和面积换算回原图。"""
    h = f[::2, ::2]; b, g, r = cv2.split(h)
    mn = cv2.min(cv2.min(b, g), r); mx = cv2.max(cv2.max(b, g), r)
    m = ((mn >= MINV) & (cv2.subtract(mx, mn) <= MAXS)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m, 8)
    H, W = f.shape[:2]; best = None   # (_ = 标签图，mask=True 时返回这一块的半分辨率掩码)
    for i in range(1, n):
        if st[i, 4] * 4 < AMIN: continue
        d = np.hypot(cen[i][0] * 2 - W / 2, cen[i][1] * 2 - H / 2)
        if d < 200 and (best is None or d < best[0]): best = (d, i)
    if best is None: return None
    i = best[1]; r = (float(cen[i][0] * 2), float(cen[i][1] * 2), int(st[i, 4] * 4))
    return r + ((_ == i).astype(np.uint8),) if mask else r


class StayTracker(SimpleYoloTracker):
    """"看不见就原地等、扩大搜索范围，看见了再过去"（2026-12-04，用户的思路；用 3 个失败录像 + 标注调参）。
      - 看得见：跟 G0 px 内最好的检测（置信度高、离得近的优先）；
      - 看不见：位置不动（鼠标就停在原地），搜索半径每秒扩大 GROW_S px（最多 GMAX）；
        半径内出现置信度 >= MINC 的检测，并且在同一处（30 px 内）连着出现 CONF_N 帧，或者置信度 >= HIGHC，就移过去。
    回放（模拟鼠标在真目标 40 px 内的帧）：旧版 52%，CoastTracker 62%，这版 77%（G0 35~50、MINC2 0.15~0.25 都在 74~78%）。
    CONF_N 一定用 2：设成 1 会追一闪而过的错检测（53%），设成 3 第 2 个录像会掉到 9~38%。G0 不要大于 50。
    换目标（2026-12-04 加，第 4 个失败录像 125312：一直跟着旁边一个弱的诱饵，真的在 150 px 外置信度 0.5~0.7）：
      SW_R px 以内有个检测置信度 >= SW_MIN、并且比正在跟的（平滑后的置信度）高 SW_M 以上，在同一处连着 SW_N 帧，就换过去。
      只看 SW_R 以内：远处 300~400 px 突然冒出来的强诱饵（155514 录像）不跟。
    回放 4 个录像：旧版 73/38/45/60%，不加换目标 83/70/78/25%，加了 83/70/78/66%（平均 74%）。
    找回后继续找（2026-12-07 加，用户的思路）：丢了以后找到一个（可能是错的）就过去跟，但搜索不停——
      之后 PROBE_S 秒里仍然看着当时的搜索圈（以原地等的位置为中心，半径至少 P_RMIN），
      圈里另有一个置信度 >= P_MIN、比正在跟的明显强（平滑置信度 + P_M）、同一处连着 P_N 帧的，就移过去。
      P_M 要 0.1：设成 0（不比现在的弱就换）125312 录像从 70% 掉到 38%。
    跟快的目标（2026-12-07 加，040817 录像：目标每帧动 10~35 px，45 px 的门一丢一帧就跟不上，然后一路追诱饵，21%）：
      记下目标最近的速度（像素/秒），"跟上"的门 = G0 + KV × 速度 × 离上次看见的时间（目标这段时间可能走了多远）。
      回放：040817 21% -> 81%（旧版 87%），125312 69%。
    丢了以后搜索圈每秒扩大 GROW_S = 250 px（原来 150），最大 GMAX = 450 px（2026-12-07）：055822/040817/125312 = 82/82/66%；
      不要再大：400 px/s 以上 055822 会掉到 51%（圈太大太快，抓到远处的诱饵）。
    换目标只在正在跟的目标这一帧看得见时才做（2026-12-07，055822 录像：目标短暂消失时换去了诱饵，54% -> 82%）。"""
    G0 = 45.0; GROW_S = 250.0; GMAX = 450.0; CONF_N = 2; MINC2 = 0.2; HIGHC = 0.5; NEAR_W = 0.5
    COUNTDOWN_S = 1.8; LOCK_C = 0.3   # 开始后 1.8 秒（倒计时，白色图形很清楚）：直接锁最强的检测
    WA_MIN = 6000; WA_MAX = 14500; WB_R = 40.0   # 倒计时：白色图形面积（746x498 画面里大约 1.0~1.2 万像素）；每帧最多挪 WB_R px
    SW_R = 200.0; SW_M = 0.1; SW_N = 3; SW_MIN = 0.4; CC_EMA = 0.3; CC_DECAY = 0.85   # 换目标（见上）
    PROBE_S = 2.0; P_N = 3; P_MIN = 0.3; P_M = 0.1; P_RMIN = 150.0                    # 找回后继续找（见上）
    KV = 1.5; VEMA = 0.4; VMAX = 500.0                                                  # 跟快的目标（见上）
    SH_RATE = -115.0; SH_LOST = 0.1; SH_SW = 0.1; SH_PROBE = 0.1   # 轮廓否决（见 _shape）：候选的吻合度要比当前位置高这么多才过去；None = 不检查
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.lost_t = 0.0; self.pend = None; self.tl = None; self.t0 = None
        self.cc = 0.0; self.ch = None; self.wb = None; self.probe = None; self.pc = None; self.vx = self.vy = 0.0; self.seen_t = None
        self.tpl = None; self.nwb = 0; self.angs = []; self.sh = None; self._st = None; self._sg = None   # 轮廓模板 / 倒计时量到的角度 / (转速, 截距)
        # vx, vy = 目标速度；seen_t = 上次看见的时间；probe = (结束时间, 圈中心 x, y, 半径)；pc = 圈里的候选 (x, y, 连着几帧)   # wb = 倒计时时白色图形上一帧的中心   # cc = 正在跟的目标的平滑置信度；ch = 换目标的候选 (x, y, 连着几帧)
        f0 = a[0] if a else k["f0"]; self.H, self.W = f0.shape[:2]; self.radius = self.G0
    def lock(self, x, y):
        """手动锁定（Ctrl+F7）"""
        self.x, self.y = float(x), float(y); self.have = True; self.miss = 0; self.lost_t = 0.0; self.pend = None; self.ch = None; self.pc = None
    def step(self, f, t=None, mouse=None):
        t = time.time() if t is None else t
        lost = self.have and self.t0 is not None and t - self.t0 >= self.COUNTDOWN_S and self.miss > 0
        x0, y0, r0 = self.x, self.y, self.radius
        o = self._stay_step(f, t, mouse)
        if lost and self.miss == 0:   # 刚找回一个：搜索不停，接下来 PROBE_S 秒继续看原来的搜索圈
            self.probe = (t + self.PROBE_S, x0, y0, max(r0, self.P_RMIN)); self.pc = None
        if t - self.t0 < self.COUNTDOWN_S or not self.have:
            self.cc = max([self.cc] + [d[2] for d in self.dets]); return o
        o = self._switch(o)
        if self.probe is not None: o = self._probe(o, t)
        return o
    def _probe(self, o, t):
        end, cx, cy, r = self.probe
        if t > end: self.probe = None; self.pc = None; return o
        o["radius"] = r; o["probe"] = (cx, cy, r)
        far = [d for d in self.dets if np.hypot(d[0] - self.x, d[1] - self.y) > self.G0 and np.hypot(d[0] - cx, d[1] - cy) < r
               and d[2] >= self.P_MIN and d[2] >= self.cc + self.P_M]
        if not far: self.pc = None; return o
        d = max(far, key=lambda d: d[2])
        self.pc = (d[0], d[1], self.pc[2] + 1) if self.pc is not None and np.hypot(d[0] - self.pc[0], d[1] - self.pc[1]) < 40 else (d[0], d[1], 1)
        if self.pc[2] >= self.P_N and self._like(d, t, self.SH_PROBE):   # 圈里另有一个确认过、明显更强、轮廓也更像的：过去
            self.lock(d[0], d[1]); self.cc = d[2]; self.probe = None
            o.update(x=self.x, y=self.y, aim=(self.x, self.y), radius=self.G0); o.pop("probe", None)
        return o
    def _switch(self, o):
        if self.miss > 0: return o   # 正在跟的这一帧没看见（短暂消失）时不换：这时候冒出来的"更强的"多半是诱饵（055822 录像 54% -> 82%）
        dist = lambda d: np.hypot(d[0] - self.x, d[1] - self.y)
        on = [d for d in self.dets if dist(d) < 1.0] if self.miss == 0 else []   # 这一帧跟上了的那个检测
        self.cc = (1 - self.CC_EMA) * self.cc + self.CC_EMA * on[0][2] if on else self.cc * self.CC_DECAY
        far = [d for d in self.dets if self.G0 < dist(d) < self.SW_R and d[2] >= self.SW_MIN]
        if not far: self.ch = None; return o
        d = max(far, key=lambda d: d[2]); up = 1 if d[2] - self.cc >= self.SW_M else 0
        same = self.ch is not None and np.hypot(d[0] - self.ch[0], d[1] - self.ch[1]) < 50
        self.ch = (d[0], d[1], self.ch[2] + up if same else up)
        if self.ch[2] >= self.SW_N and self._like(d, self.tl, self.SH_SW):   # 旁边一直有个明显更强的，轮廓也更像：换过去跟它
            self.lock(d[0], d[1]); self.cc = d[2]; self.ch = None; self.radius = self.G0
            o.update(x=self.x, y=self.y, aim=(self.x, self.y), radius=self.radius)
        return o
    def _stay_step(self, f, t, mouse):
        if mouse is not None: f = self._erase_mouse(f, mouse)
        g = gray(f); self.hist.append((t, g))
        self._st = make_stack(g, self._pick(t, LAG1), self._pick(t, LAG2)); self._sg = None   # 留着叠帧：轮廓吻合度要用里面对齐好的前一帧
        D = [d for d in self._detect(self._st) if d[2] >= self.MINC]
        self.dets = [[float(v) for v in d] for d in D]; D = self.dets
        dt = 0.0 if self.tl is None else t - self.tl; self.tl = t
        out = lambda: dict(x=self.x, y=self.y, aim=(self.x, self.y), conf=0.0, dets=self.dets, radius=self.radius)
        if self.t0 is None: self.t0 = t
        if t - self.t0 < self.COUNTDOWN_S:
            # 倒计时：鼠标放在白色图形正中间（直接从画面找，第一帧就能用，比 YOLO 框的中心准）
            w = white_blob(f, mask=True)
            if w is not None and self.WA_MIN <= w[2] <= self.WA_MAX and (self.wb is None or np.hypot(w[0] - self.wb[0], w[1] - self.wb[1]) < self.WB_R):
                self.wb = (w[0], w[1]); self.lock(w[0], w[1]); self._learn_shape(w, t); return out()
            # 找不到白色图形才用 YOLO；开头 LAG2 秒内没有足够的历史帧，叠出来的图全是乱检测，不用
            strong = [d for d in D if d[2] >= self.LOCK_C] if t - self.t0 >= LAG2 else []
            if strong and self.wb is None: d = max(strong, key=lambda d: d[2]); self.lock(d[0], d[1])
            return out()
        if self.sh is None and self.tpl is not None: self._fit_spin()
        if not self.have:
            if D: d = max(D, key=lambda d: d[2]); self.lock(d[0], d[1])
            return out()
        # 门：目标从上次看见到现在可能走了多远（快的目标门大，慢的还是 G0）
        G = self.G0 + self.KV * np.hypot(self.vx, self.vy) * (0.0 if self.seen_t is None else t - self.seen_t)
        x0, y0 = self.x, self.y
        dist = lambda d: np.hypot(d[0] - self.x, d[1] - self.y)
        near = [d for d in D if dist(d) < G]
        if near:   # 看得见：跟上
            d = max(near, key=lambda d: d[2] - 0.5 * dist(d) / G)
            self.x, self.y = d[0], d[1]; self.lost_t = 0.0; self.pend = None; self.miss = 0; self.radius = G
            self._seen(t, x0, y0)
            return out()
        # 看不见：原地不动，扩大搜索范围
        self.miss += 1; self.lost_t += dt
        self.radius = min(G + self.GROW_S * self.lost_t, self.GMAX)
        cand = [d for d in D if d[2] >= self.MINC2 and dist(d) < self.radius]
        if not cand: self.pend = None; return out()
        d = max(cand, key=lambda d: d[2] - self.NEAR_W * dist(d) / max(self.radius, 1) * 0.5)
        if self.pend is not None and np.hypot(d[0] - self.pend[0], d[1] - self.pend[1]) < 30: self.pend = (d[0], d[1], self.pend[2] + 1)
        else: self.pend = (d[0], d[1], 1)
        if (self.pend[2] >= self.CONF_N or d[2] >= self.HIGHC) and self._like(d, t, self.SH_LOST):   # 看见了（连着几帧，或者很确定），轮廓也像：过去
            self.x, self.y = float(np.clip(d[0], 0, self.W - 1)), float(np.clip(d[1], 0, self.H - 1))
            self.lost_t = 0.0; self.pend = None; self.miss = 0; self.radius = G
            self._seen(t, x0, y0)
        return out()
    def _seen(self, t, x0, y0):
        """看见了目标：更新速度（一下跳太远的不算，速度清零）"""
        if self.seen_t is not None and t > self.seen_t:
            if np.hypot(self.x - x0, self.y - y0) < 150:
                dt = t - self.seen_t
                self.vx = (1 - self.VEMA) * self.vx + self.VEMA * (self.x - x0) / dt
                self.vy = (1 - self.VEMA) * self.vy + self.VEMA * (self.y - y0) / dt
                v = np.hypot(self.vx, self.vy)
                if v > self.VMAX: self.vx *= self.VMAX / v; self.vy *= self.VMAX / v
            else: self.vx = self.vy = 0.0
        self.seen_t = t
    # ---- 轮廓吻合度（2026-12-08，用户的思路）----
    # 倒计时时记下白色图形的轮廓，量出它每一刻转到的角度（所有录像都是顺时针约 115 度/秒，匀速）；
    # 之后图形隐身了，要在几个候选里挑时，按转速算出它现在应该转到的角度，看每个候选位置的运动图边缘跟这个轮廓有多吻合。
    # 运动图 = 当前帧和叠帧里对齐好的前一帧（LAG1）相减。录像回放：在"真目标和诱饵同时被检测到"的帧里，
    # 只看置信度挑对 59%，置信度 + 轮廓吻合度挑对 79%；单看吻合度分真目标/诱饵 AUC 0.72~0.79（置信度 0.61~0.68）。
    # 用法是否决：要移到新候选（跟丢后找回 / 换目标 / 找回后继续找）时，候选的吻合度要比当前位置高 SH_* 才过去。
    def _learn_shape(self, w, t):
        m = w[3]; cx, cy = w[0] / 2, w[1] / 2
        self.nwb += 1
        if self.tpl is None:
            if self.nwb < 3: return                     # 开头几帧白色图形可能还没稳
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cs: return
            C = max(cs, key=len)[:, 0, :].astype(np.float64); C = C[::max(1, len(C) // 160)]
            nb = np.roll(C, -2, 0) - np.roll(C, 2, 0); N = np.stack([nb[:, 1], -nb[:, 0]], 1)
            N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
            self.tpl = dict(P=(C - [cx, cy]) * 2, N=N, crop=self._crop(m, cx, cy)); self.angs = [(t, 0.0)]; return
        # 量角度：把模板转不同角度，和这一帧的白色图形比重合度
        cur = self._crop(m, cx, cy); t0, a0 = self.angs[-1]; pred = a0 + self.SH_RATE * (t - t0); best = None
        for a in np.arange(pred - 15, pred + 15.1, 1.5):
            r = cv2.warpAffine(self.tpl["crop"], cv2.getRotationMatrix2D((60.0, 60.0), float(a), 1.0), (120, 120), flags=cv2.INTER_NEAREST)
            iou = (r & cur).sum() / max((r | cur).sum(), 1)
            if best is None or iou > best[0]: best = (iou, a)
        if best[0] > 0.75: self.angs.append((t, best[1]))
    @staticmethod
    def _crop(m, cx, cy):
        M = np.float32([[1, 0, 60 - cx], [0, 1, 60 - cy]])
        return cv2.warpAffine(m, M, (120, 120), flags=cv2.INTER_NEAREST)
    def _fit_spin(self):
        """倒计时结束：用量到的角度拟合转速；量得太少或者不像（不在 70~160 度/秒之间）就用 SH_RATE"""
        A = np.array(self.angs)
        if len(A) >= 6:
            r, b = np.polyfit(A[:, 0], A[:, 1], 1)
            if -160 <= r <= -70: self.sh = (r, b); return
        t0, a0 = A[-1]; self.sh = (self.SH_RATE, a0 - self.SH_RATE * t0)
    def _like(self, d, t, margin):
        """候选 d 的轮廓吻合度比鼠标现在的位置高 margin 以上（跟丢时现在的位置就是背景，相当于每帧自动扣掉背景水平）。
        还没有轮廓（倒计时没量到）或者 margin 是 None：不检查"""
        if margin is None or self.sh is None or self._st is None: return True
        return self._shape(d, t) - self._shape((self.x, self.y), t) >= margin
    def _shape(self, d, t, R=6, DA=4.0):
        """位置 d 上的轮廓吻合度（数值大约 2.5~4，越大越像）"""
        if self.sh is None or self._st is None: return 0.0
        if self._sg is None:   # 这一帧的运动图梯度，只算一次
            st = self._st.astype(np.float32)
            g = cv2.GaussianBlur(np.abs(st[..., 0] - st[..., 1]), (0, 0), 2.0)
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1); mag = np.sqrt(np.hypot(gx, gy) + 1e-3)
            self._sg = (gx / mag, gy / mag)
        gx, gy = self._sg; H, W = gx.shape; a0 = self.sh[0] * t + self.sh[1]; xs = np.arange(-R, R + 1, 2); best = 0.0
        for a in np.arange(a0 - DA, a0 + DA + 0.1, 2.0):
            M = cv2.getRotationMatrix2D((0.0, 0.0), float(a), 1.0)[:, :2]; Pr = self.tpl["P"] @ M.T; Nr = self.tpl["N"] @ M.T
            Xi = np.clip(np.round(d[0] + xs[None, :, None] + Pr[None, None, :, 0]).astype(int), 0, W - 1)
            Yi = np.clip(np.round(d[1] + xs[:, None, None] + Pr[None, None, :, 1]).astype(int), 0, H - 1)
            best = max(best, float(np.abs(gx[Yi, Xi] * Nr[None, None, :, 0] + gy[Yi, Xi] * Nr[None, None, :, 1]).mean(2).max()))
        return best
