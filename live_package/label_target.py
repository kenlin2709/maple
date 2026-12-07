"""给录像标注真目标：慢放录像，按住鼠标左键、用鼠标跟住真的那个图形，记下每一帧它在哪。
用法:  python label_target.py live_debug/rec_xxx.avi      （可以一次给几个录像，按 n 换下一个）

操作:
  按住鼠标左键   记录：鼠标位置 = 真目标位置（每帧记一次；再按住经过同一段会覆盖）
  松开左键       不记录（看不清、不确定的地方就松开，空着比标错好）
  右键按住拖过   删除经过的这些帧的标注
  空格           暂停 / 继续          ← →（或 a / d）单步后退 / 前进（暂停时按住左键单步也会记）
  + / -          快 / 慢（默认每秒 6 帧，录像里 1 秒大约 17~21 帧）
  m              切换"动态视图"：背景对齐后相减，淡掉的图形会亮出来，更容易看清
  o              显示 / 隐藏录像里原来的标记（红圈 = 当时跟的，黄圈 = 模型看到的；默认隐藏，免得被带偏）
  r              回到开头          s 保存          n 保存并换下一个录像          q / Esc 保存并退出
结果: 录像旁边的 rec_xxx_truth.json，坐标是 746x498 游戏画面坐标；再打开会接着上次的标注。
画面上：紫色点 = 这一帧你标的位置，淡紫色线 = 前后几帧的标注轨迹。
"""
import cv2, numpy as np, sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stack import robust_shift, gray

SCALE = 1.5          # 放大显示，跟得更准
WIN = "label target"
K_LEFT, K_RIGHT, K_HOME = 2424832, 2555904, 2359296   # Windows 上 waitKeyEx 的方向键

def clean(f):
    """去掉录像里画上去的标记（红/黄/蓝/绿准星/左上角文字），补成背景"""
    b, g, r = [f[..., k].astype(int) for k in range(3)]
    m = ((r > 180) & (g < 70) & (b < 70)) | ((r > 200) & (g > 180) & (b < 80)) | ((b > 180) & (r < 90) & (g < 150)) \
        | ((g > 170) & (r < 140) & (b < 140) & (g - r > 60))
    m = m.astype(np.uint8) * 255; m[:28, :330] = 255
    return cv2.inpaint(f, cv2.dilate(m, np.ones((5, 5), np.uint8)), 3, cv2.INPAINT_TELEA)

def label_video(path):
    cap = cv2.VideoCapture(path); F = []
    while True:
        ok, f = cap.read()
        if not ok: break
        F.append(f)
    if not F: print("读不到录像:", path); return "next"
    N = len(F); H, W = F[0].shape[:2]
    out = os.path.splitext(path)[0] + "_truth.json"
    pts = {}
    if os.path.exists(out):
        with open(out, encoding="utf-8") as fh: pts = {int(k): v for k, v in json.load(fh)["points"].items()}
        print(f"接着上次的标注：已有 {len(pts)} 帧")
    def save():
        if not changed[0]: return                     # 没改过就不写，免得空窗口把已有的标注盖掉
        if os.path.exists(out):                       # 写之前留一份上次的
            try: os.replace(out, out + ".bak")
            except OSError: pass
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"video": os.path.basename(path), "size": [W, H], "frames": N,
                       "points": {str(k): [round(v[0], 1), round(v[1], 1)] for k, v in sorted(pts.items())}}, fh, ensure_ascii=False, indent=0)
        print(f"已保存 {out}（{len(pts)}/{N} 帧有标注）")
    changed = [False]; C = {}; D = {}
    def cl(i):
        if i not in C: C[i] = clean(F[i])
        return C[i]
    def motion(i):
        if i not in D:
            a = gray(cl(i)); b = gray(cl(max(i - 3, 0)))
            dx, dy = robust_shift(cv2.resize(b, None, fx=.5, fy=.5), cv2.resize(a, None, fx=.5, fy=.5))
            bw = cv2.warpAffine(b, np.float32([[1, 0, 2 * dx], [0, 1, 2 * dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
            d = np.clip(cv2.GaussianBlur(np.abs(a - bw), (0, 0), 2) * 5, 0, 255).astype(np.uint8)
            D[i] = cv2.cvtColor(d, cv2.COLOR_GRAY2BGR)
        return D[i]
    ms = dict(x=W / 2, y=H / 2, l=False, r=False)
    def on_mouse(ev, x, y, flags, _):
        ms["x"], ms["y"] = x / SCALE, y / SCALE
        if ev == cv2.EVENT_LBUTTONDOWN: ms["l"] = True
        elif ev == cv2.EVENT_LBUTTONUP: ms["l"] = False
        elif ev == cv2.EVENT_RBUTTONDOWN: ms["r"] = True
        elif ev == cv2.EVENT_RBUTTONUP: ms["r"] = False
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback(WIN, on_mouse)
    i = 0; play = False; fps = 6.0; mode_motion = False; show_overlay = False; t_next = time.perf_counter(); dirty = False; t_save = time.perf_counter()
    while True:
        # 记录 / 删除当前帧
        if ms["l"] and 0 <= ms["x"] < W and 0 <= ms["y"] < H: pts[i] = [ms["x"], ms["y"]]; dirty = True; changed[0] = True
        if ms["r"] and i in pts: del pts[i]; dirty = True; changed[0] = True
        base = motion(i) if mode_motion else (F[i] if show_overlay else cl(i))
        img = cv2.resize(base, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
        for k in range(i - 12, i + 13):        # 前后几帧的轨迹
            if k in pts and k + 1 in pts:
                p, q = pts[k], pts[k + 1]
                cv2.line(img, (int(p[0] * SCALE), int(p[1] * SCALE)), (int(q[0] * SCALE), int(q[1] * SCALE)), (230, 150, 230), 1, cv2.LINE_AA)
        if i in pts:
            cv2.circle(img, (int(pts[i][0] * SCALE), int(pts[i][1] * SCALE)), 7, (255, 0, 255), -1, cv2.LINE_AA)
        bar_w = img.shape[1]                      # 底部进度条：紫色 = 已标注的帧
        bar = np.full((14, bar_w, 3), 40, np.uint8)
        for k in pts: bar[:, int(k * bar_w / N):int((k + 1) * bar_w / N) + 1] = (200, 0, 200)
        bar[:, int(i * bar_w / N):int(i * bar_w / N) + 2] = (255, 255, 255)
        txt = (f"{os.path.basename(path)}  frame {i + 1}/{N}  {'PLAY' if play else 'PAUSE'} {fps:.0f} fps  "
               f"{'MOTION ' if mode_motion else ''}{'REC' if ms['l'] else ('DEL' if ms['r'] else '')}  labelled {len(pts)}")
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if ms["l"] else (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WIN, np.vstack([img, bar]))
        k = cv2.waitKeyEx(1)
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1: save(); return "quit"
        if k in (ord('q'), 27): save(); cv2.destroyWindow(WIN); return "quit"
        if k == ord('n'): save(); cv2.destroyWindow(WIN); return "next"
        if k == ord('s'): save(); dirty = False
        if k == ord(' '): play = not play; t_next = time.perf_counter()
        if k in (ord('+'), ord('=')): fps = min(fps * 1.5, 30)
        if k in (ord('-'), ord('_')): fps = max(fps / 1.5, 1)
        if k == ord('m'): mode_motion = not mode_motion
        if k == ord('o'): show_overlay = not show_overlay
        if k in (ord('r'), K_HOME): i = 0; play = False
        if k in (K_LEFT, ord('a')): i = max(i - 1, 0); play = False
        if k in (K_RIGHT, ord('d')): i = min(i + 1, N - 1); play = False
        if play and time.perf_counter() >= t_next:
            t_next += 1 / fps
            if i < N - 1: i += 1
            else: play = False
        if dirty and time.perf_counter() - t_save > 15: save(); dirty = False; t_save = time.perf_counter()   # 每 15 秒自动存一次

if __name__ == "__main__":
    vids = sys.argv[1:]
    if not vids:
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_debug")
        vids = sorted(os.path.join(d, p) for p in os.listdir(d) if p.startswith("rec_") and p.endswith(".avi"))
        print("没给录像，依次打开 live_debug 里的:", *[os.path.basename(v) for v in vids], sep="\n  ")
    for v in vids:
        if label_video(v) == "quit": break
