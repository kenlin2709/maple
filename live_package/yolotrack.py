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
