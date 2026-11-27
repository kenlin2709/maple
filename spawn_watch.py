"""
实时看整个游戏画面里什么时候刷怪（背景差分，不用怪物模板）。只看不按键，可以和 spawn_guard / keep_x 一起开。

原理：
    一直截游戏画面（缩小到 SCALE），学一个「没怪时的背景」（OpenCV MOG2，慢慢学）。
    画面里跟背景不一样、大小像一只怪的块 = 候选；再和怪物模板 mob_templates/ 比一下，像怪才算（VERIFY）。前几帧没有、突然冒出来并且连着出现 CONFIRM_FRAMES 帧的块 = 新刷的怪。
    WAVE_GAP 秒内冒出来的新怪算同一波，打一行 log：几只、在哪、离上一波多少秒。

    不看的地方：底下状态栏、小地图、花花图标区域、人物身边（自己的动作和大招特效）、IGNORE 里填的框。
    一帧里变了太多（大招特效铺满屏 / 切图 / 闪屏）：这帧不认也不学。
    镜头挪了（人在走）：背景作废重学，挪完 MOVE_COOLDOWN 秒内冒出来的块不算新刷的。

用法：
    python spawn_watch.py            用第一张图的配置（keep_x_config.json）
    python spawn_watch.py 2          用第二张图的配置（keep_x_2_config.json）
    加 view：开窗口看认到了什么（绿框 = 确认是怪，红框 = 刚算成新刷的，橙框 = 还在比模板，紫框 = 不像怪（特效/宠物/别人），
             青框 = 刚开始 / 镜头刚动时冒出来的，不比模板、不算刷怪，
             灰框 = 不看的区域），窗口里按 q 退出
    加 save：每波刷怪存一张截图到 spawn_shots/（看认得对不对）
    例：python spawn_watch.py view save

Ctrl+C 退出时打印：一共几波、刷怪间隔（中位数 / 平均），刷怪最多的几个位置。
"""
import os
import sys
import threading
import time
from collections import Counter

import cv2
import numpy as np
from PIL import ImageGrab

if "2" in sys.argv[1:]:
    import keep_x_2  # noqa: F401  换成第二张图的配置文件
import keep_x as kx

# ---------------- 可调参数 ----------------
SCALE = 0.25               # 截图缩小到这个比例再算（越小越快，太小小怪会认不到）
LEARN_RATE = 0.003         # 背景学多快（每帧）：太快站着不动的怪会被学进背景，太慢光线/特效残影消得慢
LEARN_RATE_RESET = 0.1     # 镜头挪了、背景重学的那一小段时间里学多快（快点把残影洗掉）
VAR_THRESHOLD = 32         # 和背景差多少算「变了」（MOG2 的 varThreshold），乱认就调大，认不到就调小
MIN_AREA = 600             # 一块至少多大（原始画面像素²）才算怪；小了伤害数字、特效碎片会被当成怪
MAX_AREA = 40000           # 一块最大多大；再大是特效 / 一群怪粘在一起
FLASH_FRAC = 0.8           # 看的区域里超过这么多比例变了 = 特效铺满屏 / 闪屏，这帧不认也不学
CONFIRM_FRAMES = 3         # 新冒出来的块连着出现几帧才算新刷的怪（防一闪而过的特效）
MATCH_R = 60               # 前后两帧的块离得这么近（原始像素）算同一只
LOST_TIME = 0.6            # 一只怪这么多秒没再看到就不跟了
WAVE_GAP = 0.8             # 这么多秒内冒出来的新怪算同一波
WARMUP = 3.0               # 刚开始这么多秒在学背景，不报
MOVE_PX = 2                # 镜头挪了超过这么多原始像素 = 镜头动了，背景重学
MOVE_COOLDOWN = 1.5        # 镜头挪完这么多秒内新冒的块不算刷怪（残影）
STATUS_BAR = 80            # 游戏画面最底下这么多像素是状态栏，不看
CHAR_BOX = (160, 220)      # 人物身边这么大（宽, 高，原始像素，以身体为中心偏上）不看
IGNORE = []                # 另外不看的框，游戏画面里的坐标 [(左, 上, 右, 下), ...]
RED_FRAMES = 30            # view 窗口里新刷的怪红框保持多少帧（之后变绿）
VERIFY = True              # 新冒出来的块还要和怪物模板（mob_templates/）比一下，像怪才算（排除大招特效、宠物、别的玩家）
VERIFY_THRESHOLD = None    # 模板相似度阈值；None = 用 keep_x 的 CHASE_THRESHOLD。别的东西被算成怪就调高，怪认不到就调低
VERIFY_MARGIN = 30         # 比模板时把块的框四边各放大多少像素（块可能只框住了怪的一部分）
VERIFY_WINDOW = 2.0        # 一个块冒出来后这么多秒内一直比模板（怪刚刷出来是淡入的、还盖着大招特效，头几帧比不上）；
                           # 过了还比不上 = 先算不是怪（紫框），但之后每 VERIFY_RECHECK 秒再比一次，比上了就变回怪
VERIFY_RECHECK = 0.5
DIAG_EVERY = 5             # 每隔多少秒打一行诊断（为什么没认到刷怪）；0 = 不打
VERIFY_PER_FRAME = 4       # 每帧最多比几个块（特效多的时候别拖慢帧率）
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spawn_shots")
SAVE_KEEP = 30             # spawn_shots 里只留最近几张
# ----------------------------------------

VIEW = "view" in sys.argv[1:]
SAVE = "save" in sys.argv[1:]


def _stamp():
    t = time.time()
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"


_char_xy = None   # 人物身体在游戏画面里的 (x, y)（相对窗口），后台线程每秒更新


def _char_watcher(cfg):
    global _char_xy
    while True:
        try:
            client = kx._game_client()
            x, y, _ = kx.char_screen(cfg)
            if client is not None and x is not None:
                _char_xy = (x - client[0], y - client[1])
        except Exception:
            pass
        time.sleep(1.0)


def _static_mask(cfg, client, shape):
    """不看的区域（缩小后的图上，255 = 看，0 = 不看），人物身边不在这里（每帧另算）。"""
    h, w = shape
    m = np.full((h, w), 255, np.uint8)
    cx, cy = client[0], client[1]
    boxes = [(0, client[3] - STATUS_BAR, client[2], client[3])] + list(IGNORE)
    for key in ("map_box", "buff_box"):
        if key in cfg:
            l, t, r, b = cfg[key]
            boxes.append((l - cx - 10, t - cy - 10, r - cx + 10, b - cy + 10))
    for l, t, r, b in boxes:
        l, t = max(0, int(l * SCALE)), max(0, int(t * SCALE))
        r, b = min(w, int(r * SCALE) + 1), min(h, int(b * SCALE) + 1)
        if r > l and b > t:
            m[t:b, l:r] = 0
    return m, boxes


def _box_region(cfg, c):
    """自己框过（python spawn_guard.py area）就只看框里那块（游戏画面里的坐标），否则整个画面。"""
    box = cfg.get("detect_box")
    if box:
        kx._rebase(cfg)                          # 窗口挪了，框跟着挪
        box = cfg["detect_box"]
        l, t = max(0, box[0] - c[0]), max(0, box[1] - c[1])
        r, b = min(c[2], box[2] - c[0]), min(c[3], box[3] - c[1])
        if r - l >= 40 and b - t >= 40:
            return l, t, r, b
    return 0, 0, c[2], c[3]


def _crop_mask(mask, rg, shape):
    """整个画面的 mask 裁成 rg 那一块（缩小后的图上），对齐到 shape。"""
    ml, mt = int(rg[0] * SCALE), int(rg[1] * SCALE)
    m = mask[mt:mt + shape[0], ml:ml + shape[1]]
    if m.shape != tuple(shape):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m


def _char_rect():
    if _char_xy is None:
        return None
    x, y = _char_xy
    bw, bh = CHAR_BOX
    return int(x - bw / 2), int(y - bh * 0.75), int(x + bw / 2), int(y + bh * 0.25)


def _new_bg():
    return cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=VAR_THRESHOLD, detectShadows=False)


def _save_shot(img_bgr, rects_new, rects_all, wave_no):
    os.makedirs(SAVE_DIR, exist_ok=True)
    out = img_bgr.copy()
    for l, t, r, b in rects_all:
        cv2.rectangle(out, (l, t), (r, b), (0, 200, 0), 2)
    for l, t, r, b in rects_new:
        cv2.rectangle(out, (l, t), (r, b), (0, 0, 255), 3)
    path = os.path.join(SAVE_DIR, f"wave_{wave_no:05d}.jpg")
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 80])
    files = sorted(f for f in os.listdir(SAVE_DIR) if f.startswith("wave_"))
    for f in files[:-SAVE_KEEP]:
        try:
            os.remove(os.path.join(SAVE_DIR, f))
        except OSError:
            pass


class QuickDetector:
    """单人读秒用：短时间窗口里认「第一只新刷的怪」。窗口开始时截一张参考图，之后每帧和它比，
    新冒出来、连着 confirm 帧都在、又像怪物模板的块 = 刷怪（view 里的红框）。不用学背景，开窗口就能用。"""

    def __init__(self, cfg, confirm=2, diff=40, threshold=None, verify_cost=0.15, area=None):
        self.cfg = cfg
        self.area = area                     # (左右各多宽, 往上多高, 往下多高)：只看人物身边这么大一块；None = 整个画面
        self.verify_cost = verify_cost       # 离 deadline 不到这么多秒就不再比模板（比一次要这么久，比完就过点了）
        self.stats = {}                      # 上一次 run 的耗时：帧数、截图平均毫秒、比模板次数、比模板平均毫秒
        self.confirm = confirm
        self.diff = diff                     # 和参考图差多少（0~255，三个颜色里最大的那个）算变了
        self.thr = threshold if threshold is not None else kx.CHASE_THRESHOLD
        self._mask_key = None
        self._mask = None
        threading.Thread(target=_char_watcher, args=(cfg,), daemon=True).start()
        kx._load_mobs()

    def _grab(self, c, rg):
        l, t, r, b = rg
        full = np.array(ImageGrab.grab(bbox=(c[0] + l, c[1] + t, c[0] + r, c[1] + b)).convert("RGB"))
        return full, cv2.resize(full, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)

    def _region(self, c):
        """这次要看的那一块（游戏画面里的坐标）：自己框过（spawn_guard.py area）就用框的；
        否则人物身边 area 那么大；不知道人物在哪 / area=None 就看整个画面。"""
        if self.cfg.get("detect_box"):
            rg = _box_region(self.cfg, c)
            if rg != (0, 0, c[2], c[3]):
                return rg
        if self.area is None or _char_xy is None:
            return 0, 0, c[2], c[3]
        x, y = _char_xy
        half_w, up, down = self.area
        l, t = max(0, int(x - half_w)), max(0, int(y - up))
        r, b = min(c[2], int(x + half_w)), min(c[3], int(y + down))
        if r - l < 40 or b - t < 40:
            return 0, 0, c[2], c[3]
        return l, t, r, b

    def run(self, deadline, stop=lambda: False):
        """一直认到 deadline（perf_counter）。认到返回 {"x", "y", "score", "after"(开窗后几秒), "frames"}；没认到返回 None。"""
        c = kx._game_client()
        if c is None:
            return None
        t0 = time.perf_counter()
        rg = self._region(c)
        _, ref = self._grab(c, rg)
        st = self.stats = {"frames": 0, "grab": 0.0, "checks": 0, "check": 0.0,
                           "area": f"{rg[2] - rg[0]}x{rg[3] - rg[1]}"}
        if self._mask_key != c:
            self._mask, _ = _static_mask(self.cfg, c, (int(c[3] * SCALE) + 1, int(c[2] * SCALE) + 1))
            self._mask_key = c
        ml, mt = int(rg[0] * SCALE), int(rg[1] * SCALE)
        base_mask = self._mask[mt:mt + ref.shape[0], ml:ml + ref.shape[1]]
        if base_mask.shape != ref.shape[:2]:
            base_mask = cv2.resize(base_mask, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_NEAREST)
        tracks = []                          # [x, y, hits, box, checked]
        frames = 0
        while time.perf_counter() < deadline and not stop():
            tg = time.perf_counter()
            full, small = self._grab(c, rg)
            st["grab"] += time.perf_counter() - tg
            frames += 1
            st["frames"] = frames
            fg = (cv2.absdiff(small, ref).max(axis=2) > self.diff).astype(np.uint8) * 255
            mask = base_mask.copy()
            cr = _char_rect()
            if cr is not None:
                l, t, r, b = (int((v - o) * SCALE) for v, o in zip(cr, (rg[0], rg[1], rg[0], rg[1])))
                mask[max(0, t):max(0, b), max(0, l):max(0, r)] = 0
            fg = cv2.bitwise_and(fg, mask)
            if cv2.countNonZero(fg) / max(1, cv2.countNonZero(mask)) > FLASH_FRAC:
                continue                     # 特效铺满屏：这帧不认
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            fg = cv2.dilate(fg, np.ones((5, 5), np.uint8))
            n, _, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
            seen = []
            for i in range(1, n):
                area = stats[i][4] / (SCALE * SCALE)
                if not MIN_AREA <= area <= MAX_AREA:
                    continue
                x, y = cents[i][0] / SCALE, cents[i][1] / SCALE
                l, t, w, h = (int(v / SCALE) for v in stats[i][:4])
                box = (l, t, l + w, t + h)
                for tr in tracks:
                    if tr not in seen and abs(tr[0] - x) <= MATCH_R and abs(tr[1] - y) <= MATCH_R:
                        tr[0], tr[1], tr[3] = x, y, box
                        tr[2] += 1
                        seen.append(tr)
                        break
                else:
                    tr = [x, y, 1, box, False]
                    tracks.append(tr)
                    seen.append(tr)
            tracks = seen                    # 这帧没出现的不跟了（要连着出现）
            for tr in sorted(tracks, key=lambda tr: -tr[2])[:1]:   # 每帧只比最像的那一个（比模板慢）
                if tr[2] < self.confirm:
                    continue
                if time.perf_counter() > deadline - self.verify_cost:
                    return None                  # 比完就过点了：不比了，按原时间放
                l, t, r, b = tr[3]
                l, t = max(0, l - VERIFY_MARGIN), max(0, t - VERIFY_MARGIN)
                r, b = min(full.shape[1], r + VERIFY_MARGIN), min(full.shape[0], b + VERIFY_MARGIN)
                tv = time.perf_counter()
                hit = kx._match_mobs_box((l, t, r, b), self.thr, image=np.ascontiguousarray(full[t:b, l:r]))
                st["check"] += time.perf_counter() - tv
                st["checks"] += 1
                if hit:
                    best = max(hit, key=lambda h: h[0])
                    return {"x": int(best[1]) + c[0] + rg[0], "y": int(best[2]) + c[1] + rg[1], "score": best[0],
                            "after": time.perf_counter() - t0, "frames": frames}
        return None


def main():
    cfg = kx._read_cfg()
    client = kx._game_client()
    if client is None:
        sys.exit("没找到游戏窗口（或者最小化了）")
    threading.Thread(target=_char_watcher, args=(cfg,), daemon=True).start()
    thr = VERIFY_THRESHOLD if VERIFY_THRESHOLD is not None else kx.CHASE_THRESHOLD
    if VERIFY:
        if not kx._load_mobs():
            sys.exit(f"{kx.MOB_DIR} 里没有怪物模板，没法确认是不是怪（不要确认就把 VERIFY 改成 False）")
        print(f"新冒出来的块要像怪物模板（相似度 ≥ {thr}）才算刷怪")
    rejected = 0
    diag = dict(frames=0, flash=0, resets=0, new=0, old=0, checks=0, mob=0, rej=0, late=0)
    diag_t = time.time()

    bg = _new_bg()
    smask, ign_boxes = None, []
    rg = None
    prev_gray = None
    t_start = time.time()
    moved_at = 0.0
    tracks = []          # {"x","y","first","last","hits","old","box"}
    waves = []           # 每波：(时间, 几只, [x...])
    wave = None          # 正在攒的这一波：{"t", "xs", "rects"}
    spawn_spots = Counter()
    frames, t_fps, fps = 0, time.time(), 0.0
    print(f"[{_stamp()}] 开始看刷怪（游戏画面 {client[2]}x{client[3]}，缩小到 {SCALE}），先学 {WARMUP:.0f} 秒背景"
          + ("，view 窗口里按 q 退出" if VIEW else "，Ctrl+C 退出"))
    try:
        while True:
            c = kx._game_client()
            if c is None:
                time.sleep(0.5)
                continue
            if c != client or smask is None:          # 窗口挪了 / 改大小了：重算不看的区域、背景重学
                client = c
                rg = _box_region(cfg, c)              # 自己框过就只看框里那块
                if smask is None or rg != (0, 0, c[2], c[3]):
                    print(f"[{_stamp()}] 只看" + (f"自己框的 {rg[2] - rg[0]}x{rg[3] - rg[1]}（游戏画面 {rg}）"
                                                 if rg != (0, 0, c[2], c[3]) else f"整个画面 {c[2]}x{c[3]}（没框过，python spawn_guard.py area 可以框）"))
                full = np.array(ImageGrab.grab(bbox=(c[0] + rg[0], c[1] + rg[1], c[0] + rg[2], c[1] + rg[3])).convert("RGB"))
                small = cv2.resize(full, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
                whole, ign_boxes = _static_mask(cfg, client, (int(c[3] * SCALE) + 1, int(c[2] * SCALE) + 1))
                smask = _crop_mask(whole, rg, small.shape[:2])
                ign_boxes = [(l - rg[0], t - rg[1], r - rg[0], b - rg[1]) for l, t, r, b in ign_boxes]
                bg, prev_gray, moved_at = _new_bg(), None, time.time()
            now = time.time()
            full = np.array(ImageGrab.grab(bbox=(c[0] + rg[0], c[1] + rg[1], c[0] + rg[2], c[1] + rg[3])).convert("RGB"))
            bgr = cv2.cvtColor(full, cv2.COLOR_RGB2BGR)
            small = cv2.resize(bgr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

            # 镜头动了没有：前后两帧整体平移了多少
            if prev_gray is not None:
                (dx, dy), resp = cv2.phaseCorrelate(prev_gray, gray)
                if resp > 0.2 and max(abs(dx), abs(dy)) / SCALE >= MOVE_PX:
                    bg, moved_at = _new_bg(), now
                    diag["resets"] += 1
                    for tr in tracks:
                        tr["old"] = True
            prev_gray = gray

            mask = smask.copy()
            cr = _char_rect()
            if cr is not None:
                cr = (cr[0] - rg[0], cr[1] - rg[1], cr[2] - rg[0], cr[3] - rg[1])   # 换到框里的坐标
                l, t, r, b = (int(v * SCALE) for v in cr)
                mask[max(0, t):max(0, b), max(0, l):max(0, r)] = 0

            resetting = now - moved_at < MOVE_COOLDOWN
            fg = bg.apply(small, learningRate=0)      # 先只看不学，确定这帧正常再学
            fg = cv2.bitwise_and(fg, mask)
            frac = cv2.countNonZero(fg) / max(1, cv2.countNonZero(mask))
            flash = frac > FLASH_FRAC
            diag["frames"] += 1
            diag["flash"] += flash
            if not flash:
                bg.apply(small, learningRate=LEARN_RATE_RESET if resetting else LEARN_RATE)

            blobs = []
            if not flash:
                fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
                fg = cv2.dilate(fg, np.ones((5, 5), np.uint8))
                n, _, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
                for i in range(1, n):
                    area = stats[i][4] / (SCALE * SCALE)
                    if MIN_AREA <= area <= MAX_AREA:
                        l, t, w, h = (int(v / SCALE) for v in stats[i][:4])
                        blobs.append((cents[i][0] / SCALE, cents[i][1] / SCALE, (l, t, l + w, t + h)))

            # 跟踪：和上一帧的块对上 = 同一只；对不上 = 新冒出来的
            new_rects = []
            for x, y, box in blobs:
                best, bd = None, MATCH_R
                for tr in tracks:
                    d = ((tr["x"] - x) ** 2 + (tr["y"] - y) ** 2) ** 0.5
                    if d < bd and tr["last"] < now:
                        best, bd = tr, d
                if best is None:
                    tracks.append({"x": x, "y": y, "first": now, "last": now, "hits": 1, "box": box,
                                   "old": now - t_start < WARMUP or resetting, "told": False,
                                   "mob": None if VERIFY else True, "checked": 0.0})
                    diag["new"] += 1
                    if tracks[-1]["old"]:
                        diag["old"] += 1
                else:
                    best.update(x=x, y=y, last=now, box=box)
                    best["hits"] += 1
            if not flash:
                tracks = [tr for tr in tracks if now - tr["last"] <= LOST_TIME]
            budget = VERIFY_PER_FRAME
            for tr in tracks:
                if not tr["old"] and not tr["told"] and tr["hits"] >= CONFIRM_FRAMES and tr["last"] == now:
                    if tr["mob"] is not True:             # 还没确认是怪：比模板（紫框的隔一会儿再比）
                        if tr["mob"] is False and now - tr["checked"] < VERIFY_RECHECK:
                            continue
                        if budget <= 0:
                            continue
                        budget -= 1
                        tr["checked"] = now
                        l, t, r, b = tr["box"]
                        l, t = max(0, l - VERIFY_MARGIN), max(0, t - VERIFY_MARGIN)
                        r, b = min(full.shape[1], r + VERIFY_MARGIN), min(full.shape[0], b + VERIFY_MARGIN)
                        hit = kx._match_mobs_box((l, t, r, b), thr, image=np.ascontiguousarray(full[t:b, l:r]))
                        diag["checks"] += 1
                        if hit:
                            if tr["mob"] is False:
                                diag["late"] += 1
                            tr["mob"] = True
                            diag["mob"] += 1
                        else:
                            if tr["mob"] is None and now - tr["first"] >= VERIFY_WINDOW:
                                tr["mob"] = False         # 先算不是怪（特效 / 宠物 / 别的玩家），之后还会隔一会儿再比
                                rejected += 1
                                diag["rej"] += 1
                            continue
                    tr["told"] = True
                    if now - tr["first"] > 2 * VERIFY_WINDOW:   # 很久以后才认出是怪：不是刚刷的，不算这一波
                        continue
                    tr["red"] = RED_FRAMES
                    new_rects.append(tr["box"])
                    gx = int(tr["x"]) + rg[0]             # log 里还是用游戏画面的坐标
                    if wave is None:
                        wave = {"t": tr["first"], "xs": [], "rects": []}
                    wave["t"] = min(wave["t"], tr["first"])
                    wave["xs"].append(gx)
                    wave["rects"].append(tr["box"])
                    spawn_spots[(gx // 50 * 50, (int(tr["y"]) + rg[1]) // 50 * 50)] += 1

            # 一波攒完了：打 log
            if wave is not None and now - wave["t"] > WAVE_GAP + VERIFY_WINDOW:   # 等淡入的怪确认完再结算这一波
                gap = wave["t"] - waves[-1][0] if waves else None
                waves.append((wave["t"], len(wave["xs"]), wave["xs"]))
                t_txt = time.strftime("%H:%M:%S", time.localtime(wave["t"])) + f".{int(wave['t'] * 1000) % 1000:03d}"
                print(f"[{t_txt}] 刷怪 #{len(waves)}：{len(wave['xs'])} 只，x={sorted(wave['xs'])}"
                      + (f"，距上一波 {gap:.2f}s" if gap is not None else "")
                      + f"（{fps:.0f} 帧/秒，排除了 {rejected} 个不像怪的块）")
                if SAVE:
                    _save_shot(bgr, wave["rects"], [tr["box"] for tr in tracks if tr["last"] == now], len(waves))
                wave = None

            if DIAG_EVERY and now - diag_t >= DIAG_EVERY:
                d = diag
                print(f"[{_stamp()}] 诊断（{DIAG_EVERY}s）：{d['frames']} 帧，特效铺屏跳过 {d['flash']} 帧，镜头动重学 {d['resets']} 次；"
                      f"新块 {d['new']} 个（其中刚开始/镜头刚动算旧的 {d['old']}），比模板 {d['checks']} 次，"
                      f"像怪 {d['mob']}（晚认到 {d['late']}），不像怪 {d['rej']}")
                diag = dict.fromkeys(diag, 0)
                diag_t = now
            frames += 1
            if now - t_fps >= 2:
                fps, frames, t_fps = frames / (now - t_fps), 0, now

            if VIEW:
                show = bgr.copy()
                for l, t, r, b in ign_boxes + ([cr] if cr else []):
                    cv2.rectangle(show, (int(l), int(t)), (int(r), int(b)), (128, 128, 128), 1)
                for tr in tracks:
                    if tr["last"] == now:
                        l, t, r, b = tr["box"]
                        red = tr.get("red", 0) > 0
                        if red:
                            tr["red"] -= 1
                        color = ((0, 0, 255) if red else (0, 200, 0) if tr["mob"]
                                 else (255, 0, 255) if tr["mob"] is False
                                 else (255, 255, 0) if tr["old"] else (0, 165, 255))
                        cv2.rectangle(show, (l, t), (r, b), color, 2)
                state = "FLASH" if flash else ("RESET" if resetting else ("WARMUP" if now - t_start < WARMUP else ""))
                cv2.putText(show, f"{fps:.0f}fps fg={frac:.2f} {state} waves={len(waves)}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                show = cv2.resize(show, None, fx=0.6, fy=0.6)
                fgv = cv2.resize(cv2.cvtColor(fg, cv2.COLOR_GRAY2BGR), (show.shape[1], show.shape[0]),
                                 interpolation=cv2.INTER_NEAREST)
                cv2.imshow("spawn_watch", np.vstack([show, fgv]))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if VIEW:
            cv2.destroyAllWindows()
    _summary(waves, spawn_spots)


def _summary(waves, spots):
    print(f"\n一共 {len(waves)} 波")
    if len(waves) >= 2:
        gaps = np.diff([w[0] for w in waves])
        print(f"刷怪间隔：中位数 {np.median(gaps):.2f}s，平均 {gaps.mean():.2f}s，最短 {gaps.min():.2f}s，最长 {gaps.max():.2f}s")
        counts = [w[1] for w in waves]
        print(f"每波几只：中位数 {np.median(counts):.0f}，平均 {np.mean(counts):.1f}")
    if spots:
        print("刷怪最多的位置（游戏画面坐标，50 像素一格）：")
        for (x, y), n in spots.most_common(10):
            print(f"  x={x}~{x + 50} y={y}~{y + 50}：{n} 次")


if __name__ == "__main__":
    main()
