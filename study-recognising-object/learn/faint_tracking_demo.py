"""
Learning demo: tracking a shape that is hard to see.

Generates a synthetic video: a textured background + a shape that moves, rotates, and gradually fades to fully invisible.
Since we draw it ourselves, the true position of every frame is known, so we can measure tracking error frame by frame.

Three core techniques:
  1. Background model: the background is static, so remember it; the "current frame - background" difference reveals faint changes the eye can't see
  2. Matched filter: match the whole shape template over many pixels at once; signal adds up across pixels, noise averages out
  3. Kalman filter: predict motion from history; when there's no measurement (fully invisible), coast on the prediction

Run: python faint_tracking_demo.py
Output: demo_out.mp4 (tracking visualization), demo_montage.png (key-frame montage), per-segment error stats in the terminal
"""
import cv2
import numpy as np

W, H, N = 640, 480, 330
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- synthetic data
def make_background():
    """Multi-scale noise texture, a stand-in for a cluttered background."""
    bg = np.zeros((H, W), np.float32)
    for k, amp in ((61, 60), (21, 35), (7, 20)):
        n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (k, k), 0)
        bg += amp * n / n.std()
    return np.clip(125 + bg, 30, 210)

SHAPE = np.array([[0, -55], [18, -20], [55, -15], [28, 12], [38, 50],
                  [0, 28], [-38, 50], [-28, 12], [-55, -15], [-18, -20]], np.float32)  # irregular star

def rotate_pts(pts, deg):
    t = np.deg2rad(deg)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], np.float32)
    return pts @ R.T

def render_mask(pts, cx, cy, deg, shape=(H, W)):
    """Shape mask (0~1 float, anti-aliased) of the polygon at pose (cx, cy, deg)."""
    p = rotate_pts(pts, deg) + (cx, cy)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
    return m.astype(np.float32) / 255

def ground_truth(i):
    """Frame i: true center, angle, opacity."""
    cx = 320 + 170 * np.sin(i * 0.012)
    cy = 240 + 110 * np.sin(i * 0.019 + 0.8)
    deg = i * 1.5
    if i < 40:
        a = 1.0
    elif i < 200:
        a = 1.0 - 0.95 * (i - 40) / 160      # 1.0 -> 0.05
    elif i < 260:
        a = 0.05 * (1 - (i - 200) / 60)       # 0.05 -> 0
    else:
        a = 0.0                               # fully invisible
    return cx, cy, deg, a

def render_frame(bg, i):
    cx, cy, deg, a = ground_truth(i)
    m = render_mask(SHAPE, cx, cy, deg) * a
    f = bg * (1 - m) + 255 * m                # alpha blend: white shape over background
    f += rng.normal(0, 4, (H, W))             # sensor/compression noise
    return np.clip(f, 0, 255).astype(np.uint8)

# ---------------------------------------------------------------- tracker
class FaintTracker:
    SEARCH = 22          # search radius (px) around the predicted position
    ANGLES = np.arange(-6, 7, 2)  # angle offsets to try (deg)
    RING = 10            # ring width around the shape used as local "background reference"
    MIN_SNR = 6.0        # match signal-to-noise ratio below this -> don't trust, coast on prediction

    def __init__(self, frame):
        # 1) Initialize: the shape is still clearly visible, a plain threshold finds it
        _, th = cv2.threshold(frame, 235, 255, cv2.THRESH_BINARY)
        cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        M = cv2.moments(c)
        cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
        self.shape = c.reshape(-1, 2).astype(np.float32) - (cx, cy)  # the template is the contour itself
        self.radius = int(np.linalg.norm(self.shape, axis=1).max()) + 2
        self.deg, self.omega = 0.0, 0.0   # angle relative to the initial contour, angular velocity

        # Kalman: state [x, y, vx, vy], measurement [x, y]
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        kf.processNoiseCov = np.diag([0.01, 0.01, 0.01, 0.01]).astype(np.float32)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1.0
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.kf = kf

        # Background model: per-pixel running mean, updated only from pixels not covered by the shape
        self.bg_sum = np.zeros((H, W), np.float32)
        self.bg_cnt = np.zeros((H, W), np.float32)
        self._update_bg(frame, cx, cy, self.deg)

    def _update_bg(self, frame, cx, cy, deg):
        cover = render_mask(self.shape, cx, cy, deg) > 0
        cover = cv2.dilate(cover.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0  # extra margin to be safe
        self.bg_sum[~cover] += frame[~cover]
        self.bg_cnt[~cover] += 1

    def _template(self, deg):
        """Matched-filter kernel: inside shape = +1/area, ring = -1/ring area. Convolution result = mean(inside) - mean(ring)."""
        s = 2 * (self.radius + self.RING) + 1
        c = s // 2
        inner = render_mask(self.shape, c, c, deg, (s, s))
        outer = cv2.dilate(inner, np.ones((2 * self.RING + 1,) * 2, np.uint8))
        ring = outer - inner
        T = inner / inner.sum() - ring / ring.sum()
        noise_gain = np.sqrt((T ** 2).sum())  # how much this kernel amplifies white noise, used to compute SNR
        return T.astype(np.float32), noise_gain

    def step(self, frame):
        f = frame.astype(np.float32)
        # Difference image: brighter than background = positive. Pixels never seen yet (bg_cnt == 0) get 0
        bg = np.where(self.bg_cnt > 0, self.bg_sum / np.maximum(self.bg_cnt, 1), f)
        diff = f - bg

        # 3) Kalman prediction
        px, py = self.kf.predict()[:2, 0]
        pdeg = self.deg + self.omega

        # 2) Matched filter: search positions near the prediction × a few angles
        T0, _ = self._template(0)
        half = T0.shape[0] // 2 + self.SEARCH
        x0, y0 = int(px) - half, int(py) - half
        x1, y1 = int(px) + half + 1, int(py) + half + 1
        if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
            return self._coast(frame, px, py, pdeg)
        win = diff[y0:y1, x0:x1]
        sigma = 1.4826 * np.median(np.abs(win - np.median(win)))  # robust noise estimate

        best = None
        for d in self.ANGLES:
            T, gain = self._template(pdeg + d)
            res = cv2.matchTemplate(win, T, cv2.TM_CCORR)
            _, mx, _, loc = cv2.minMaxLoc(res)
            snr = mx / (sigma * gain + 1e-6)
            if best is None or snr > best[0]:
                c = T.shape[0] // 2
                best = (snr, x0 + loc[0] + c, y0 + loc[1] + c, pdeg + d)

        snr, mx_, my_, mdeg = best
        if snr < self.MIN_SNR:
            return self._coast(frame, px, py, pdeg, snr)

        # Have a measurement: Kalman correction + angle update
        self.kf.correct(np.array([[mx_], [my_]], np.float32))
        x, y = self.kf.statePost[:2, 0]
        self.omega = 0.7 * self.omega + 0.3 * (mdeg - self.deg)
        self.deg = mdeg
        self._update_bg(frame, x, y, self.deg)
        return dict(x=x, y=y, deg=self.deg, mode="measure", snr=snr)

    def _coast(self, frame, px, py, pdeg, snr=0.0):
        """No reliable measurement: use the prediction directly (constant velocity + constant angular velocity)."""
        self.kf.statePost = self.kf.statePre.copy()
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.deg = pdeg
        self._update_bg(frame, px, py, pdeg)
        return dict(x=px, y=py, deg=pdeg, mode="coast", snr=snr)

# ---------------------------------------------------------------- run + evaluate
def main():
    bg = make_background()
    frames = [render_frame(bg, i) for i in range(N)]
    trk = FaintTracker(frames[0])
    deg0 = ground_truth(0)[2]

    out = cv2.VideoWriter("demo_out.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    rows, keep = [], {}
    for i in range(1, N):
        r = trk.step(frames[i])
        gx, gy, gdeg, a = ground_truth(i)
        err = np.hypot(r["x"] - gx, r["y"] - gy)
        rows.append((i, a, err, r["mode"], r["snr"]))

        vis = cv2.cvtColor(frames[i], cv2.COLOR_GRAY2BGR)
        side = 2 * trk.radius + 20
        box = cv2.boxPoints(((float(r["x"]), float(r["y"])), (side, side), float(r["deg"])))
        color = (0, 255, 0) if r["mode"] == "measure" else (0, 200, 255)
        cv2.polylines(vis, [np.intp(box)], True, color, 2)
        cv2.circle(vis, (int(gx), int(gy)), 3, (0, 0, 255), -1)  # red dot = ground truth
        cv2.putText(vis, f"#{i} alpha={a:.3f} err={err:.1f}px {r['mode']} snr={r['snr']:.1f}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        out.write(vis)
        if i in (30, 120, 190, 240, 300, 329):
            keep[i] = vis
    out.release()

    m = [cv2.resize(keep[k], (W // 2, H // 2)) for k in sorted(keep)]
    cv2.imwrite("demo_montage.png", np.vstack([np.hstack(m[0:3]), np.hstack(m[3:6])]))

    print(f"{'frames':>10} {'opacity':>14} {'mean err(px)':>12} {'max err':>8} {'measured %':>10}")
    for s in range(0, len(rows), 30):
        seg = rows[s:s + 30]
        errs = [e for _, _, e, _, _ in seg]
        meas = sum(md == "measure" for *_, md, _ in seg) / len(seg)
        print(f"{seg[0][0]:>4}-{seg[-1][0]:<5} {seg[0][1]:>6.3f}->{seg[-1][1]:<6.3f} "
              f"{np.mean(errs):>12.1f} {np.max(errs):>8.1f} {meas:>9.0%}")


if __name__ == "__main__":
    main()
