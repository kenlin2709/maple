"""在真实游戏里运行跟踪：自动找到"谎言探测仪"游戏 -> t5 模型 + 简化跟踪 -> 把鼠标平滑地移到目标上（只移动，不点击）。

用法:
  python live.py                       全自动：屏幕上出现游戏（沙色岩石画面 + 下方"移动鼠标跟随逐渐透明的图形。"提示）就自动跟随
  python live.py --region X Y W H      固定游戏画面区域（只是沙色那块，物理像素），不自动找
  python live.py --select              弹出截图，手动框出游戏画面（只框沙色那块）
  可选: --weights t5_best.pt   --no-erase（不擦除游戏在鼠标处画的绿色准星；默认会擦掉再识别）

自动：识别到游戏 -> 立刻开始跟随（此时还在倒计时，锁定白色旋转图形）；游戏画面消失 0.5 秒后自动停止，
      把鼠标还给你；游戏画面消失过一次后，下一局再自动开始（窗口挪了也能重新找到）。
按键（全局，游戏窗口在前台也有效）:
  Ctrl+F8   手动开始 / 停止跟随（开始时重置跟踪器）
  Ctrl+F7   手动指定目标：先把鼠标放到目标上，再按 Ctrl+F7（跟错时也可以用它纠正）
  Ctrl+F10  退出
"""
import sys, time, argparse, ctypes, cv2, numpy as np
from ctypes import wintypes
from PIL import ImageGrab

try: ctypes.windll.shcore.SetProcessDpiAwareness(2)   # 物理像素：截屏和鼠标坐标一致
except Exception: pass
U = ctypes.windll.user32
OW, OH = 746, 498          # 跟踪器的工作分辨率（训练素材 750x500 缩到这个）
VK_F7, VK_F8, VK_F10 = 0x76, 0x77, 0x79

def key_pressed(vk):       # Ctrl + 这个键：自上次查询以来按过，且 Ctrl 按着（全局）
    return bool(U.GetAsyncKeyState(vk) & 1) and bool(U.GetAsyncKeyState(0x11) & 0x8000)

def cursor():
    p = wintypes.POINT(); U.GetCursorPos(ctypes.byref(p)); return p.x, p.y

class HumanMouse:
    """后台线程（约 250 次/秒）把鼠标平滑地带向跟踪器给的目标点，像人手：
    - 二阶弹簧（接近临界阻尼）：起步加速、到点减速，没有瞬移和折线；
    - 跟踪点只有约 30 次/秒且有抖动：先做速度估计，再按速度略微前馈，减少滞后；
    - 最大速度限制；目标突然跳远（重新锁定）时会像人一样快速扫过去；
    - 低频的手抖（OU 噪声，约 1-2 像素），轨迹不是死板的直线。"""
    def __init__(self, hz=3.0, zeta=0.85, vmax=2500.0, jitter=1.2, lead=0.06):
        import threading
        self.w = 2 * np.pi * hz; self.z = zeta; self.vmax = vmax; self.jit = jitter; self.lead = lead
        self.tgt = None; self.tv = np.zeros(2); self.t_tgt = None
        self.p = None; self.v = np.zeros(2); self.n = np.zeros(2); self.on = False
        self.lock = threading.Lock(); self.alive = True
        try: ctypes.windll.winmm.timeBeginPeriod(1)   # 让 sleep 精确到 1 ms
        except Exception: pass
        threading.Thread(target=self._run, daemon=True).start()
    def start(self):
        with self.lock:
            self.p = np.array(cursor(), float); self.v[:] = 0; self.tgt = None; self.tv[:] = 0; self.on = True
    def stop(self):
        with self.lock: self.on = False
    def set_target(self, x, y):
        now = time.perf_counter(); q = np.array([x, y], float)
        with self.lock:
            if self.tgt is not None and self.t_tgt is not None:
                dt = now - self.t_tgt; d = q - self.tgt
                if 0 < dt < 0.2 and np.hypot(*d) < 80:     # 速度估计（跳得太远 = 重新锁定，不算速度）
                    self.tv = 0.7 * self.tv + 0.3 * d / dt
                else: self.tv[:] = 0
            self.tgt = q; self.t_tgt = now
    def _run(self):
        last = time.perf_counter()
        while self.alive:
            time.sleep(0.004); now = time.perf_counter(); dt = min(now - last, 0.03); last = now
            with self.lock:
                if not self.on or self.tgt is None: continue
                goal = self.tgt + self.tv * (self.lead + min(now - self.t_tgt, 0.1))   # 两帧之间沿速度外推
                a = self.w ** 2 * (goal - self.p) - 2 * self.z * self.w * (self.v - self.tv)
                self.v += a * dt
                sp = np.hypot(*self.v)
                if sp > self.vmax: self.v *= self.vmax / sp
                self.p += self.v * dt
                self.n += -self.n * dt / 0.15 + self.jit * np.sqrt(2 * dt / 0.15) * np.random.randn(2)   # 手抖
                x, y = self.p + self.n
            U.SetCursorPos(int(round(x)), int(round(y)))

def is_play(f):    # 游戏画面（沙色岩石背景）
    m = f.reshape(-1, 3).mean(0); return m[0] < 85 and m[2] > 140 and m[1] > 110

class GameFinder:
    """找真实游戏（"谎言探测仪"窗口）：
    1) 屏幕缩小 4 倍，找大块的沙色（岩石背景）矩形，宽高比约 1.5（= 训练素材 750x500 的画面范围）；
    2) 全分辨率下把四条边修准；
    3) 用游戏区下方提示条里的"移动鼠标跟随逐渐透明的图形。"确认（模板 start_tpl2.png 来自用户截图 real_window.png，
       截图里游戏区宽 603 px，按实际大小缩放模板）。"""
    TPL_W = 603
    def __init__(self, path="start_tpl2.png"):
        import os
        # np.fromfile + imdecode：文件夹路径里有中文也能读
        self.T = cv2.imdecode(np.fromfile(os.path.join(os.path.dirname(os.path.abspath(__file__)), path), np.uint8), 0)
        self.vx, self.vy = U.GetSystemMetrics(76), U.GetSystemMetrics(77)   # 虚拟屏幕左上角（多显示器）
    @staticmethod
    def sand(bgr):
        b, r = bgr[..., 0].astype(np.int16), bgr[..., 2].astype(np.int16)
        return ((r - b > 50) & (r > 100)).astype(np.uint8)
    def find(self, shot=None):
        S = shot if shot is not None else cv2.cvtColor(np.asarray(ImageGrab.grab(all_screens=True).convert("RGB")), cv2.COLOR_RGB2BGR)
        # 先在全分辨率算沙色，再缩小取比例：游戏区四周几像素宽的灰色边框会把它和旁边别的沙色东西隔开
        k = 4; m = (cv2.resize(self.sand(S).astype(np.float32), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) > 0.6).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        for i in np.argsort(-st[:, 4]):
            if i == 0: continue
            x, y, w, h, area = st[i]
            if w * k < 200: break
            if not (1.3 < w / h < 1.7 and area > 0.6 * w * h): continue
            X0, Y0 = max(x * k - 8, 0), max(y * k - 8, 0); X1, Y1 = min((x + w) * k + 8, S.shape[1]), min((y + h) * k + 8, S.shape[0])
            M = self.sand(S[Y0:Y1, X0:X1]); rows = np.where(M.mean(1) > 0.5)[0]; cols = np.where(M.mean(0) > 0.5)[0]
            if not len(rows) or not len(cols): continue
            gx0, gx1, gy0, gy1 = X0 + cols.min(), X0 + cols.max() + 1, Y0 + rows.min(), Y0 + rows.max() + 1
            W, H = gx1 - gx0, gy1 - gy0
            if not 1.4 < W / H < 1.6: continue
            if self.text_score(S, gx0, gx1, gy1, W) > 0.7:
                return [int(self.vx + gx0), int(self.vy + gy0), int(W), int(H)]
        return None
    def text_score(self, S, gx0, gx1, gy1, W):
        sc = W / self.TPL_W; bar = cv2.cvtColor(S[gy1:min(gy1 + int(60 * sc), S.shape[0]), gx0:gx1], cv2.COLOR_BGR2GRAY)
        # 模板来自视频截图（较糊），真实游戏的字更清楚：两边都按同样程度模糊后再比，清晰度差别就不影响了
        sig = 1.2 * max(sc, 1.0); bar = cv2.GaussianBlur(bar, (0, 0), sig); best = 0.0
        for f in (0.92, 0.96, 1.0, 1.04, 1.08):
            T = cv2.resize(self.T, None, fx=sc * f, fy=sc * f, interpolation=cv2.INTER_AREA if sc * f < 1 else cv2.INTER_CUBIC)
            T = cv2.GaussianBlur(T, (0, 0), sig)
            if bar.shape[0] >= T.shape[0] and bar.shape[1] >= T.shape[1]:
                best = max(best, cv2.minMaxLoc(cv2.matchTemplate(bar, T, cv2.TM_CCOEFF_NORMED))[1])
        return best

def make_grab(X, Y, W, H):
    grab = lambda: cv2.cvtColor(np.asarray(ImageGrab.grab(bbox=(X, Y, X + W, Y + H), all_screens=True).convert("RGB")), cv2.COLOR_RGB2BGR)
    try:   # GDI 截屏快 3 倍（借用主脚本里的实现）；不可用就用 PIL
        from gdigrab import GdiGrabber
        gg = GdiGrabber((X, Y, W, H)); ref = grab(); g1 = gg.grab()
        if g1.shape == ref.shape and np.abs(g1.astype(int) - ref).mean() < 3: return gg.grab
    except Exception as e: print("GDI 截屏不可用，用 PIL：", e)
    return grab

def select_region():
    shot = cv2.cvtColor(np.asarray(ImageGrab.grab(all_screens=False).convert("RGB")), cv2.COLOR_RGB2BGR)
    s = min(1.0, 1600 / shot.shape[1], 900 / shot.shape[0])
    small = cv2.resize(shot, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    x, y, w, h = cv2.selectROI("box the GAME PICTURE, then ENTER", small, showCrosshair=False)
    cv2.destroyAllWindows()
    if w < 50 or h < 50: sys.exit("没有框选区域")
    return [int(round(v / s)) for v in (x, y, w, h)]

import os, datetime, collections
LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_debug")
def log(*a, **k):
    """带时间的输出，同时写进 live_debug/live_log.txt"""
    msg = " ".join(str(x) for x in a); ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}", flush=True)
    os.makedirs(LOGDIR, exist_ok=True)
    with open(os.path.join(LOGDIR, "live_log.txt"), "a", encoding="utf-8") as fh: fh.write(f"[{datetime.date.today()} {ts}] {msg}" + chr(10))
def snap(name, f):
    """只存游戏区画面（746x498）到 live_debug/"""
    os.makedirs(LOGDIR, exist_ok=True)
    cv2.imwrite(os.path.join(LOGDIR, datetime.datetime.now().strftime("%H%M%S_") + name + ".jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 85])
def mbgr(f): return "BGR(" + ",".join(f"{v:.0f}" for v in f.reshape(-1, 3).mean(0)) + ")"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--weights", default="t5_best.pt")
    ap.add_argument("--no-erase", action="store_true")
    a = ap.parse_args()
    if not os.path.isabs(a.weights) and not os.path.exists(a.weights):   # 模型默认在脚本旁边，从哪个目录运行都行
        a.weights = os.path.join(os.path.dirname(os.path.abspath(__file__)), a.weights)
    fixed = a.region or (select_region() if a.select else None)
    from yolotrack import SimpleYoloTracker
    SimpleYoloTracker.MASK_R = 20   # 游戏画的绿色准星半径约 16 px（746 尺度），留点余量
    f0 = np.zeros((OH, OW, 3), np.uint8)
    trk = SimpleYoloTracker(f0, a.weights); model = trk.m
    hm = HumanMouse(); finder = GameFinder()
    region = None; grab = None
    def set_region(r):
        nonlocal region, grab
        if r != region:
            region = r; grab = make_grab(*r); log(f"游戏画面: --region {r[0]} {r[1]} {r[2]} {r[3]}", flush=True)
    if fixed:
        set_region(list(fixed))
        if abs((fixed[2] / fixed[3]) / 1.5 - 1) > 0.06:
            log(f"注意：区域宽高比 {fixed[2] / fixed[3]:.2f}，训练素材是 1.50（750x500）。只框沙色那块。")
    log("模型已加载。等游戏出现（沙色画面 + 下方\"移动鼠标跟随……\"提示），出现就自动跟随。", flush=True)
    log("Ctrl+F8 手动开始/停止   Ctrl+F7 锁定鼠标下的目标   Ctrl+F10 退出", flush=True)
    for k in (VK_F7, VK_F8, VK_F10): U.GetAsyncKeyState(k)
    follow = False; need_gone = False; notplay = 0; n = 0; t_fps = time.perf_counter(); t_scan = 0
    recent = collections.deque(maxlen=20); t_begin = 0.0; nfr = 0; snap_start = False
    def begin(msg):
        nonlocal trk, follow, notplay, n, t_fps, t_begin, nfr, snap_start
        trk = SimpleYoloTracker(f0, a.weights, model=model); hm.start(); follow = True; notplay = 0
        n = 0; t_fps = t_begin = time.perf_counter(); nfr = 0; snap_start = True; recent.clear(); log(msg)
    while True:
        if key_pressed(VK_F10): break
        if key_pressed(VK_F8):
            if follow: follow = False; hm.stop(); need_gone = True; log(f"已停止跟随（手动，跟了 {time.perf_counter() - t_begin:.1f} 秒，{nfr} 帧）")
            elif region is None: log("还没找到游戏画面：等游戏出现，或用 --region / --select", flush=True)
            else: begin("手动开始，跟随中")
        if key_pressed(VK_F7) and region is not None:   # 手动锁定：目标 = 现在鼠标所在的位置
            X, Y, W, H = region; cx, cy = cursor(); mx, my = (cx - X) * OW / W, (cy - Y) * OH / H
            if 0 <= mx < OW and 0 <= my < OH:
                if not follow: begin("手动锁定目标，跟随中")
                trk.x, trk.y = mx, my; trk.have = True; trk.miss = 0
                if follow: log("已锁定鼠标下的目标", flush=True)
            else: log("Ctrl+F7：鼠标不在游戏画面里", flush=True)
        # 没在跟随时：每 0.3 秒找一次游戏画面，找到就自动开始（上一局结束后要先等画面消失）
        if not follow:
            if time.perf_counter() - t_scan > 0.3:
                t_scan = time.perf_counter()
                if fixed: r = region if is_play(cv2.resize(grab(), (OW, OH), interpolation=cv2.INTER_AREA)) else None
                else: r = finder.find()
                if r is None: need_gone = False
                elif not need_gone: set_region(r); begin("识别到游戏，自动跟随中")
            if not follow: time.sleep(0.01); continue
        X, Y, W, H = region
        f = cv2.resize(grab(), (OW, OH), interpolation=cv2.INTER_AREA)
        t = time.perf_counter()
        nfr += 1; recent.append((t, f, is_play(f)))
        if snap_start: snap("start", f); log(f"开始后第一帧 {mbgr(f)} 游戏画面={is_play(f)}"); snap_start = False
        notplay = 0 if is_play(f) else notplay + 1      # 自动停止：游戏画面消失（结算/关闭/挪走）0.5 秒
        if notplay > 15:
            follow = False; hm.stop(); need_gone = True
            log(f"游戏画面消失，已停止跟随（跟了 {t - t_begin:.1f} 秒，{nfr} 帧）")
            last_ok = [x for x in recent if x[2]]
            if last_ok: snap("stop_lastplay", last_ok[-1][1])
            snap("stop_first_missing", recent[-16][1] if len(recent) >= 16 else recent[0][1]); snap("stop_last", f)
            log("停止前最后几帧颜色: " + " ".join(mbgr(x[1]) for x in list(recent)[-16::5]) + f"  截图存在 {LOGDIR}")
            continue
        mouse = None
        if not a.no_erase:   # 游戏在鼠标处画绿色准星；鼠标在目标上时会盖住目标 -> 识别前擦掉
            cx, cy = cursor(); mx, my = (cx - X) * OW / W, (cy - Y) * OH / H
            if 0 <= mx < OW and 0 <= my < OH: mouse = (mx, my)
        o = trk.step(f, t, mouse=mouse)
        if trk.have:
            ax, ay = o["aim"]
            hm.set_target(X + ax * W / OW, Y + ay * H / OH)
        n += 1
        if t - t_fps > 5:
            log(f"{n / (t - t_fps):.0f} 帧/秒  跟随中", flush=True); n = 0; t_fps = t
    hm.alive = False; log("退出")

if __name__ == "__main__":
    main()
