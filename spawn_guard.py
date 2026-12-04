"""
大招模式 + 守位（单独的入口，守位/按键/爬梯子的逻辑都用 keep_x.py 里的）。

    你先自己放一次大招 SPAWN_KEY（算第一轮），之后每轮（SPAWN_INTERVAL 秒）：
        一直按住大招键，放出 SPAWN_PER_ROUND 下再松开（每 SPAWN_CD 秒放一下，按住约 (下数-1)×SPAWN_CD 秒），
        最后一下硬直结束后，用剩下的间隙归位，下一轮开始前停下。
    同时守位：偏出 TRIGGER 范围就自动走回守位点，掉到下面就爬梯子回守位层。
    不追怪、不转身、不按攻击键（SPAWN_NO_ATTACK）、不吃 buff。
    人物 x 连续 DRIFT_INTERVAL 秒没变（被怪打动过就从头算）就往 DRIFT_DIR 走 DRIFT_PX 像素（守位点不变，走出 TRIGGER 范围照样会走回去）。

    间隙 = 这一轮最后一下放完 SPAWN_CD 秒之后 ～ 下一轮开始前 MOVE_MARGIN 秒
    （7.06 秒一轮、放 3 下：0/2/4 秒放，6 秒硬直结束，间隙约 0.9 秒）。
    间隙用完还没走到，就停下等下一轮放完，下个间隙接着走。

用法（守位点、小地图、梯子都用 keep_x 记的，没设过先运行 python keep_x.py map / ladder）：
    python spawn_guard.py
    python spawn_guard.py area  # 自己框单人读秒要看的画面（F8 左上角、F8 右下角；F10 清除，改回看人物身边）
    python spawn_guard.py gap   # 记录守位平台上的缺口（和 python keep_x.py gap 一样，两边共用）：
                                # 每个缺口：站到一边的边上按 F8，再站到另一边的边上按 F8；可记多个，F10 结束（一个没记就按 F10 = 清除）

热键：
    F1 = 下一轮提前 SPAWN_NUDGE 秒，F2 = 下一轮推后（只管下一轮，整轮一起挪）
    F3 = 以后每轮间隔减 SPAWN_STEP 秒，F4 = 加（一直有效，只改当前模式）
    F8 = 轮流切换 读秒模式（SPAWN_INTERVAL）→ 单人读秒模式（SOLO_INTERVAL）→ 压键模式（PRESS_INTERVAL）→ 长按模式 → 读秒……
         读秒/单人读秒/压键：正在等的这一轮就按新间隔算
         单人读秒：SOLO_DETECT = True 时，每轮到点前 SOLO_DETECT_BEFORE 秒开始认刷怪，认到第一只新刷的怪马上放大招，下一轮从这下接着数；没认到按原时间放
         （SOLO_DETECT = False：旧逻辑，头 1 秒血条不到 6 条推后 0.2 秒，这轮被撞退 3 次提前 0.2 秒）
         长按：一直压住大招键不松；人被打偏出 TRIGGER 范围就松开大招，等硬直结束走回守位点，再接着压住
               （掉下去照样爬回来；到时间按 E、到时间 DRIFT 走也会先松开大招，走完再压住）
    F6 = 切换长按模式里大招键是 hold（一直压住）还是 tap（每 LONG_TAP_INTERVAL 秒点一下），正在长按时马上生效
    中途自己再按一次大招 = 从那次重新开始一轮
    F9 = 暂停/继续，Ctrl+C 退出
"""

import json
import os
import random
import sys
import time

import threading

import keyboard
import numpy as np
from PIL import ImageGrab

import keep_x as kx
import hid_input as kbd

# ---------------- 可调参数（覆盖 keep_x 里的同名参数，只对这个脚本有效） ----------------
SPAWN_KEY = "space"     # 大招的键
SPAWN_INTERVAL = 7.06      # 读秒模式：一轮多长（秒），日志里按毫秒显示
PRESS_INTERVAL = 5.5       # 压键模式：一轮多长（秒）；和读秒模式只有这个不一样
START_MODE = "读秒"         # 开始时用哪个模式："读秒" / "单人读秒" / "压键" / "长按"
MODE_KEY = "f8"            # 按一下轮流切换 读秒 / 压键 / 长按
LONG_REPEAT = None         # 长按模式：每隔多少秒松开再按一下大招键（游戏按住不连放时用，比如 0.1）；None = 一直按住不松
LONG_STYLE = "hold"        # 长按模式里大招键怎么按："hold" = 一直压住不松；"tap" = 每隔 LONG_TAP_INTERVAL 秒点一下（按下 LONG_TAP_HOLD 秒就松）
LONG_STYLE_KEY = "f6"      # 按一下切换 hold / tap（随时可按，正在长按时马上生效）；None = 不设热键
LONG_TAP_INTERVAL = 0.1    # tap：每隔多少秒点一下（硬直里点了游戏不理，点密一点硬直一过就能接上下一下）
LONG_TAP_HOLD = 0.5       # tap：每下按住多久再松开（秒）
LONG_RETAP_AFTER = 0.3     # 长按模式：压住后过多少秒再松开重按一次，防止那一下游戏没吃到（压住时正好在硬直/刚走完路）；None = 不重按
SPAWN_PER_ROUND = 3        # 每轮按住大招键放出几下再松开归位
SPAWN_HOLD = 0.08          # 最后一下放出后再多按住多久才松开（秒）
SPAWN_NO_ATTACK = True     # True = 不按攻击键，只按大招
SPAWN_NUDGE = 0.05         # F1 / F2 每按一下调多少秒
SPAWN_STEP = 0.001         # F3 / F4 每按一下调多少秒
SPAWN_CD = 1.5             # 放一下大招后多少秒动不了；按住不放时每隔这么久放一下
MOVE_MARGIN = 0         # 下一轮开始前多少秒就停下不走（保证按大招时没在走路）

TRIGGER_LEFT = 50          # 偏到守位点左边超过多少像素就走回去
TRIGGER_RIGHT = 30         # 偏到守位点右边超过多少像素就走回去
RANDOM_LEFT = 15            # 走回去的落点最多可以在守位点【左边】多少像素（随机）
RANDOM_RIGHT = 0          # 走回去的落点最多可以在守位点【右边】多少像素（两个都设 0 就每次回同一点）
TOLERANCE = 100             # 走到离落点多少像素以内就停（实际取它和 TRIGGER 里小的那个）；
                           # 要比 RANDOM 小，随机落点才看得出效果
GAP = None                 # 缺口：一个填 (左边 x, 右边 x[, 小地图 y])，多个填 [(左, 右, y), ...]；带 y 的只在那层算（游戏像素，和日志里 x= 一样）；None = 用 gap 命令记下的（和 keep_x 共用）；都没有 = 没缺口
GAP_LEAD = 5               # 在离边还有多少像素时起跳（边是你站着记的，一般填 0～10）
GAP_CARRY = 0.3            # 起跳后方向键再按住多久（保证落到缺口对面）
GAP_PRE_KEY = "s"          # 跳缺口时，跑到离缺口边 GAP_PRE_LEAD 像素以内按一下的键（边跑边按）；None = 不按
GAP_PRE_LEAD = 60          # 离缺口边多少游戏像素时按 GAP_PRE_KEY
GAP_PRE_COOLDOWN = 5       # 按过 GAP_PRE_KEY 后多少秒内再跳缺口不再按（没跳过去重跳时不重复按）
GAP_PRE_AFTER_JUMP = True  # True = 先起跳，紧接着在空中按 GAP_PRE_KEY（方向键不松，连贯）；False = 跑到离边 GAP_PRE_LEAD 时先按再跳
GAP_PRE_JUMP_DELAY = 0.05  # GAP_PRE_AFTER_JUMP 时：按下跳跃后隔多少秒按 GAP_PRE_KEY（太早游戏可能吃不到，太晚不连贯）
DRIFT_INTERVAL = 60        # 人物 x 连续多少秒没变（被怪打动过就从头算）就往 DRIFT_DIR 走一小段；None = 不走
DRIFT_PX = 15              # 每次往右走多少游戏像素
DRIFT_DIR = "left"         # 定时走的方向："left" / "right"
PERIODIC_KEY = "e"         # 定时按一下的键；None = 不按
PERIODIC_INTERVAL = 280    # 每隔多少秒按一次 PERIODIC_KEY（也在间隙里按）
PERIODIC_BEFORE = 0        # 按 E 前等多久（不按攻击键时不用等；间隙只有约 0.9 秒，等太久就永远按不上）
PERIODIC_AFTER = 0         # 按完 E 后等多久
CHECK_INTERVAL = 0.02      # 多久检查一次位置（秒）
PAUSE_KEY = "f9"
# ---- 看经验值自动调大招时间（只在读秒模式下）----
EXP_AUTO = True            # True = 每轮看第一下大招按下到 EXP_READ_AFTER 秒后经验涨了多少，来自动按 F1 / F2
EXP_GOOD = 900            # 一波涨 ≥ 这么多 = 卡上了，不调
EXP_MISS = 350             # 一波涨 ≤ 这么多 = 放快了没打到怪 → 按一次 F2（推后）；在两者之间 = 放慢了 → 按一次 F1（提前）
EXP_HUGE = 20000           # 一波涨超过这么多、或者变少了（升级经验清零）= 不正常，这波不调
EXP_BAD_WAVES = 5          # 连续这么多波不到 EXP_GOOD，就从这波开始每波提前 EXP_CATCHUP 秒，直到卡上为止
EXP_CATCHUP = 0.5          # 上面那种情况每波提前多少秒
EXP_READ_AFTER = 2.5       # 每轮第一下大招按下那一刻读一次经验，按下后这么多秒再读一次，两次相减 = 这一波涨的
EXP_TRIES = 12             # 一次读经验最多读几次（每次隔 0.03 秒）找连续两次一样的；数字一直在涨就用最后一次
EXP_BOX = (800, 40, 1000, 18)   # 在游戏画面里哪块找经验数字：(左 x, 离底边多少像素(上沿), 右 x, 离底边多少像素(下沿))
HP_BOX = (482, 560)        # 在游戏画面里哪段找 HP 数字：(左 x, 右 x)，左边要在「HP」两个字后面
# ---- 单人读秒模式：和读秒一样定时放大招，每轮看碰撞和怪物血条自动按 F1 / F2 ----
SOLO_DETECT = True         # 单人读秒：每轮到点前 SOLO_DETECT_BEFORE 秒开始认刷怪（spawn_watch 的方法），认到第一只新刷的怪就马上放大招，
                           # 下一轮从这一下接着数；没认到就按原来的时间放。False = 用旧的血条/撞退自动调
SOLO_DETECT_BEFORE = 1.0   # 到点前多少秒开始认
SOLO_DETECT_LAG = 0.15     # 认怪有延迟：认到刷怪后，下一轮从认到前这么多秒算起（下次大招提前这么多）
SOLO_DETECT_CONFIRM = 2    # 新冒出来的块连着几帧才去比模板（越少越快，太少特效会混进来）
SOLO_DETECT_DIFF = 40      # 和窗口开始时的画面差多少（0~255）算变了：乱认调大，认不到调小
SOLO_DETECT_THRESHOLD = 0.8    # 怪物模板相似度阈值（keep_x 的 CHASE_THRESHOLD 是 0.7）；乱认就再调高，认不到就调低
SOLO_DETECT_AREA = (500, 250, 80)   # 没自己框（python spawn_guard.py area）时：只看人物身边这么大一块（左右各多宽, 往上多高, 往下多高，像素）：越小越快；None = 整个画面
SOLO_INTERVAL = 7.06       # 单人读秒模式：一轮多长（秒）
SOLO_HITS = 3              # 一轮里人物被怪碰到（被撞退）这么多次 = 大招放慢了 → 提前 SOLO_EARLY 秒
SOLO_EARLY = 0.2           # 被撞够次数时，下一轮直接提前这么多秒
SOLO_LATE = 0.2            # 头 1 秒血条不够时，下一轮直接推后这么多秒
SOLO_KNOCK_PX = 16         # 没按方向键/跳跃时，小地图上人物 x 一下子变了这么多游戏像素 = 被撞退一次（小地图 1 格 = 16）
SOLO_MOVE_GRACE = 0.5      # 松开方向键/跳跃后这么多秒内人还在滑，位置变了不算撞
SOLO_KNOCK_GAP = 0.6       # 一次撞退会连着动好几帧：这么多秒内只算一次
SOLO_BAR_DELAY = 1.0       # 每轮第一下大招按下后先等这么多秒（大招读条、法阵转的时间）再开始数怪物血条
SOLO_BAR_WINDOW = 1.0      # 然后数这么多秒
SOLO_BARS_MIN = 6          # 这段时间里出现过的怪物血条（空血条也算，整个画面都数）不到这么多条 = 放快了没打到 → 按 F2（推后）；和 F1 同时满足时按 F2
SOLO_SAVE_MISS = True      # 判成「血条不够」时把头 1 秒的截图存到 bar_miss 文件夹（查认漏用），False = 不存
SOLO_MISS_KEEP = 5         # bar_miss 里只留最近几轮
SOLO_BAR_MERGE = 30        # 两次认到的血条左右差这么多像素以内、高度差 10 以内，算同一只怪
# --------------------------------------------------------------------------------------


def _apply_settings():
    """把上面的参数写进 keep_x（keep_x 的函数运行时读模块里的全局变量）。"""
    for name in ("SPAWN_KEY", "SPAWN_INTERVAL", "SPAWN_PER_ROUND", "SPAWN_CD", "SPAWN_HOLD", "SPAWN_NO_ATTACK", "SPAWN_NUDGE", "SPAWN_STEP",
                 "TRIGGER_LEFT", "TRIGGER_RIGHT", "RANDOM_LEFT", "RANDOM_RIGHT", "TOLERANCE",
                 "PERIODIC_KEY", "PERIODIC_INTERVAL",
                 "PERIODIC_BEFORE", "PERIODIC_AFTER", "GAP_LEAD", "GAP_CARRY", "GAP_PRE_KEY", "GAP_PRE_LEAD", "GAP_PRE_COOLDOWN", "GAP_PRE_AFTER_JUMP", "GAP_PRE_JUMP_DELAY", "DRIFT_INTERVAL", "DRIFT_PX"):
        setattr(kx, name, globals()[name])
    if GAP:
        kx.GAP = GAP                         # 填了就用这里的，否则 keep_x 用配置里记的
    kx.SPAWN_ENABLED = True
    kx.CHASE_ENABLED = False
    kx._spawn_interval = _intervals.get(_mode, SPAWN_INTERVAL)  # keep_x 导入时已经按它自己的值算过一次
    if _mode == LONG:
        kx._spawn_off.set()                 # 长按模式：定时按大招的线程别按


LONG = "长按"
SOLO = "单人读秒"
MODES = ("读秒", SOLO, "压键", LONG)
_intervals = {"读秒": SPAWN_INTERVAL, SOLO: SOLO_INTERVAL, "压键": PRESS_INTERVAL}   # 各模式现在的间隔（F3 / F4 改的是当前模式）
_mode = START_MODE if START_MODE in MODES else "读秒"


def _toggle_mode(_=None):
    """F8：读秒 → 单人读秒 → 压键 → 长按 → 读秒。先记下当前模式被 F3/F4 调过的间隔，再换成下一个模式的间隔。
    切进长按：定时按大招停掉，主循环接管大招键；切出长按：主循环会先松开大招键。"""
    global _mode
    with kx._spawn_nudge_lock:
        if _mode in _intervals:
            _intervals[_mode] = kx._spawn_interval
        _mode = MODES[(MODES.index(_mode) + 1) % len(MODES)]
        if _mode in _intervals:
            kx._spawn_interval = _intervals[_mode]
    if _mode == LONG:
        kx._spawn_off.set()
        print(f"[{_stamp()}] 切到【长按模式】：一直压住 {SPAWN_KEY.upper()}，偏出守位范围就松开走回去")
    else:
        kx._spawn_off.clear()
        print(f"[{_stamp()}] 切到【{_mode}模式】：每轮 {kx._spawn_interval * 1000:.0f} 毫秒（正在等的这一轮就按新间隔算）")


def _stamp():
    return time.strftime("%H:%M:%S")


# ---------------- 读经验值 ----------------
# 右下角「EXP 803526[11.42%]」：白色像素字，每个字 5×7，间距 6，数字后面紧跟绿色的「[」。
# 9 是照字体风格推的（截图里还没出现过）；推错了会报「认不出的字」并打印出它的样子。
_DIGITS = {
    "0": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": [".###.", "#...#", "....#", "..##.", "....#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "#....", ".###.", "....#", "#...#", ".###."],
    "6": [".###.", "#...#", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "....#", "....#", "...#.", "..#..", "..#.."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "#...#", ".###."],
}
_DIGIT_BITS = {d: np.array([[c == "#" for c in row] for row in rows]) for d, rows in _DIGITS.items()}


def _ascii(cell):
    return "\n".join("".join("#" if v else "." for v in row) for row in cell)


def _match_digit(cell):
    """5×7 的格子认成哪个数字：最多差 1 个像素、而且明显比第二像的更像才算；认不出返回 None。"""
    dist = sorted((int((cell != bits).sum()), d) for d, bits in _DIGIT_BITS.items())
    (d1, best), (d2, _) = dist[0], dist[1]
    return best if d1 <= 1 and d2 >= d1 + 2 else None


def read_exp():
    """读右下角的经验值，返回 (经验, 说明)；读不出来返回 (None, 原因)。"""
    client = kx._game_client()
    if client is None:
        return None, "找不到游戏窗口"
    cx, cy, cw, ch = client
    box = (cx + EXP_BOX[0], cy + ch - EXP_BOX[1], cx + min(EXP_BOX[2], cw), cy + ch - EXP_BOX[3])
    img = np.array(ImageGrab.grab(bbox=box).convert("RGB")).astype(np.int16)
    white = img.min(axis=2) > 170
    green = (img[..., 1] > 150) & (img[..., 0] < 170) & (img[..., 2] < 100)
    gcols = np.where(green.any(axis=0))[0]
    if not len(gcols) or gcols[0] < 6:
        return None, "没找到经验数字后面的绿色「[」（被挡住了？或者 EXP_BOX 不对）"
    gx = int(gcols[0])
    rows = np.where(green[:, gx])[0]               # 「[」的顶和数字的顶对齐（框里上面还有白线，不能按白色找）
    if not len(rows) or rows[0] + 7 > white.shape[0]:
        return None, "没找到经验数字"
    y0 = int(rows[0])
    digits = ""
    x = gx - 6                                   # 从「[」往左一个字一个字认，认到空格子为止
    while x >= 0:
        cell = white[y0:y0 + 7, x:x + 5]
        if not cell.any():
            break
        d = _match_digit(cell)
        if d is None:
            return None, f"认不出的字（已认出后面的 {digits or '无'}）：\n{_ascii(cell)}"
        digits = d + digits
        x -= 6
    if not digits:
        return None, "没找到经验数字"
    return int(digits), digits


def read_hp():
    """读左下角 HP 的当前值（「HP [5928/5948]」里 / 前面那个数），返回 (HP, 说明)；读不出来返回 (None, 原因)。
    两边的「[ ]」是暗色的没法定位，所以从「HP」字样后面找第一个白字，一格一格读到「/」为止。
    数字顶部和经验数字一样，在离底边 34 像素处。"""
    client = kx._game_client()
    if client is None:
        return None, "找不到游戏窗口"
    cx, cy, cw, ch = client
    box = (cx + HP_BOX[0], cy + ch - 34, cx + HP_BOX[1], cy + ch - 27)
    img = np.array(ImageGrab.grab(bbox=box).convert("RGB")).astype(np.int16)
    white = img.min(axis=2) > 170
    cols = np.where(white.any(axis=0))[0]
    if not len(cols):
        return None, "没找到 HP 数字（被挡住了？或者 HP_BOX 不对）"
    best = ""
    for x0 in (cols[0], cols[0] - 1, cols[0] - 2):   # 第一个字是 1 时，白色从格子第 2 列才开始
        digits, x = "", int(x0)
        while x >= 0 and x + 5 <= white.shape[1]:
            d = _match_digit(white[:, x:x + 5])
            if d is None:
                break                                # 读到「/」了
            digits += d
            x += 6
        if len(digits) > len(best):
            best = digits
    if not best:
        return None, f"认不出 HP 数字：\n{_ascii(white[:, cols[0]:cols[0] + 5])}"
    return int(best), best


def _runs(row, minw):
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    return [(s, e) for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if e - s >= minw]


def find_mob_bars(frames=None):
    """在整个游戏画面里找怪物血条，空血条也算（出现血条 = 这只怪被打到了），和人物位置无关。
    血条样子：浅灰 (243,243,243) 的框，高 8 像素（上下两条边隔 7 行），框里是黑（空血）或纯绿（剩的血）。
    血条常被伤害数字挡住一大半，所以只要认到下面任意一种就算：
        ① 上下两条边在同一段 x 上都露出 ≥ 10 像素；② 露出一条 8 像素高的竖边，旁边接着一小段上边或下边。
    返回 [(屏幕 x, 屏幕 y), ...]，每条血条一个点。"""
    client = kx._game_client()
    if client is None:
        return []
    cx, cy, cw, ch = client
    shot = ImageGrab.grab(bbox=(cx, cy, cx + cw, cy + ch)).convert("RGB")
    a = np.array(shot).astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    H = 7
    w = (r == g) & (g == b) & (r >= 236) & (r <= 250)
    inner = ((r < 40) & (g < 40) & (b < 40)) | ((g > 180) & (r < 60) & (b < 60))
    cands = []
    both = w[:-H] & w[H:]                                     # ① 上下边都露出来
    for y in np.where(both.sum(1) >= 10)[0]:
        for s, e in _runs(both[y], 10):
            if inner[y + 1:y + H, s:e].mean() > 0.7:
                cands.append((y, s, e))
    vert = w[:-H].copy()                                      # ② 竖边
    for k in range(1, H + 1):
        vert &= w[k:k + vert.shape[0]]
    for y, x in zip(*np.where(vert)):
        for dx in (1, -1):
            xi = x + dx
            if 0 <= xi < a.shape[1] and inner[y + 1:y + H, xi].all():
                seg = slice(x, x + 6) if dx > 0 else slice(max(0, x - 5), x + 1)
                if w[y, seg].all() or w[y + H, seg].all():
                    cands.append((y, min(x, x + 6 * dx), max(x, x + 6 * dx)))
    bars = []                                                 # 同一高度、离得近的算同一条
    for y, s, e in sorted(cands, key=lambda c: (c[0], c[1])):
        for bb in bars:
            if abs(bb[0] - y) <= 1 and s <= bb[2] + 70 and e >= bb[1] - 70:
                bb[1], bb[2] = min(bb[1], s), max(bb[2], e)
                break
        else:
            bars.append([y, s, e])
    found = [(int(cx + (s + e) // 2), int(cy + y)) for y, s, e in bars]
    if frames is not None:
        frames.append((shot, [(s, y, e) for y, s, e in bars]))   # 给 _save_bar_miss 用
    return found


def _save_bar_miss(frames, most):
    """单人读秒判成「血条不够」时，把头 1 秒的截图存到 bar_miss/（认到的血条用紫框标出来），只留最近 SOLO_MISS_KEEP 轮。"""
    import os, glob
    from PIL import ImageDraw
    try:
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bar_miss")
        os.makedirs(d, exist_ok=True)
        tag = time.strftime("%H%M%S")
        for i, (img, bars) in enumerate(frames):
            dr = ImageDraw.Draw(img)
            for s, y, e in bars:
                dr.rectangle((s - 3, y - 3, e + 3, y + 10), outline=(255, 0, 255), width=2)
            img.save(os.path.join(d, f"{tag}_{i:02d}_{len(bars)}条.png"))
        rounds = sorted({os.path.basename(f)[:6] for f in glob.glob(os.path.join(d, "*.png"))})
        for old in rounds[:-SOLO_MISS_KEEP]:
            for f in glob.glob(os.path.join(d, old + "_*.png")):
                os.remove(f)
        print(f"[{_stamp()}] 单人读秒：这轮 {len(frames)} 张截图存到 bar_miss/{tag}_*.png（累计 {most} 条）")
    except Exception as e:
        print(f"[{_stamp()}] 单人读秒：存截图失败（{e}）")


def bars_test():
    """python spawn_guard.py bars：一直数屏幕上的怪物血条（只识别、不按键），Ctrl+C 退出。"""
    while True:
        t = time.perf_counter()
        bars = find_mob_bars()
        print(f"[{_stamp()}] {len(bars)} 条血条（{(time.perf_counter() - t) * 1000:.0f}ms）：{bars}")
        time.sleep(0.2)


def knock_test():
    """python spawn_guard.py knock：一直看小地图 x，没按方向/跳跃时 x 突然变了就打印「撞退」（只识别、不按键），Ctrl+C 退出。"""
    _, cfg = kx._load()
    if not kx._map_ready(cfg):
        sys.exit("没设置小地图，先运行 python keep_x.py map")
    x_prev, last_move, last_hit = None, 0.0, 0.0
    while True:
        xy = kx.find_map_xy(cfg)
        now = time.perf_counter()
        if _moving():
            last_move = now
        if xy is not None:
            x = xy[0] * kx.MAP_SCALE
            if x_prev is not None and abs(x - x_prev) >= SOLO_KNOCK_PX:
                if now - last_move < SOLO_MOVE_GRACE:
                    print(f"[{_stamp()}] x {x_prev:.0f} → {x:.0f}（在走路，不算）")
                elif now - last_hit >= SOLO_KNOCK_GAP:
                    last_hit = now
                    print(f"[{_stamp()}] 撞退！x {x_prev:.0f} → {x:.0f}")
            x_prev = x
        time.sleep(0.02)


def read_exp_stable():
    """读经验：连续两次读到一样的才算（防止正好读到数字在变的那一下）。
    大招打着的时候经验一直在涨，两次常常不一样，所以最多读 EXP_TRIES 次：
    有连续两次一样的就用它；一直在变就用最后一次认出来的；一次都认不出来才算读不出来。"""
    last, info, prev = None, "", None
    for _ in range(EXP_TRIES):
        v, info = read_exp()
        if v is not None:
            if v == prev:
                return v, info
            prev = last = v
        time.sleep(0.03)
    if last is not None:
        return last, "一直在变，用最后一次读的"
    return None, info


def _exp_watcher():
    """读秒模式下，每轮第一下大招按下那一刻读一次经验，按下后 EXP_READ_AFTER 秒再读一次，两次的差 = 这一波涨了多少：
        ≥ EXP_GOOD            卡上了，不调
        EXP_MISS ~ EXP_GOOD   大招放慢了 → 按一次 F1（下一轮提前 SPAWN_NUDGE 秒）
        ≤ EXP_MISS            放快了没打到怪 → 按一次 F2（推后）
        变少了 / 超过 EXP_HUGE  升级之类，不调
    连续 EXP_BAD_WAVES 波不到 EXP_GOOD → 之后每波（不管涨多少）都提前 EXP_CATCHUP 秒，直到卡上为止。
    压键 / 长按模式不读。暂停 / 掉下去 / 换了模式 / 这轮被打断，这轮不判断。"""
    done_round = None      # 已经处理过的那一轮（第一下按下的时间）
    bad = 0
    while not kx._stop_event.is_set():
        time.sleep(0.01)
        if _mode != "读秒" or _recovering:
            bad = 0                                          # 换了模式 / 掉下去了：重新开始数
            continue
        start = kx._spawn_round_at                           # 这一轮第一下大招按下的时间
        if not start or start == done_round:
            continue                                         # 还没开始 / 这轮处理过了
        done_round = start
        if time.perf_counter() - start > 0.2:
            continue                                         # 不是刚按下的（错过了起点），这轮不判断
        prev, info = read_exp_stable()                       # 按下那一刻的经验
        if prev is None:
            print(f"[{_stamp()}] 经验：按下大招时读不出来，这波不调（{info}）")
            continue
        while time.perf_counter() < start + EXP_READ_AFTER and not kx._stop_event.is_set():
            time.sleep(0.01)
        if (kx._pause_event.is_set() or _mode != "读秒" or _recovering or kx._spawn_round_at != start
                or time.perf_counter() - start > EXP_READ_AFTER + 0.5):
            continue                                         # 中途暂停 / 换模式 / 掉下去 / 你重按了大招
        exp, info = read_exp_stable()
        if exp is None:
            print(f"[{_stamp()}] 经验：{EXP_READ_AFTER:g} 秒后读不出来，这波不调（{info}）")
            continue
        delta = exp - prev
        if delta < 0 or delta > EXP_HUGE:
            print(f"[{_stamp()}] 经验：这波 {delta:+d}（{prev} → {exp}），变化不正常（升级？），不调")
            continue
        if delta >= EXP_GOOD:
            bad = 0
            print(f"[{_stamp()}] 经验：这波 +{delta}，卡上了")
            continue
        bad += 1
        if bad >= EXP_BAD_WAVES:
            print(f"[{_stamp()}] 经验：这波 +{delta}，连续 {bad} 波没卡上 → 提前 {EXP_CATCHUP} 秒（直到卡上为止）")
            kx._spawn_add_nudge(-EXP_CATCHUP)
        elif delta > EXP_MISS:
            print(f"[{_stamp()}] 经验：这波 +{delta}（< {EXP_GOOD}），大招放慢了 → F1 提前"
                  f"（连续 {bad}/{EXP_BAD_WAVES} 波没卡上）")
            kx._spawn_add_nudge(-kx.SPAWN_NUDGE)
        else:
            print(f"[{_stamp()}] 经验：这波 +{delta}（≤ {EXP_MISS}），放快了没打到 → F2 推后"
                  f"（连续 {bad}/{EXP_BAD_WAVES} 波没卡上）")
            kx._spawn_add_nudge(kx.SPAWN_NUDGE)


class _SoloTrigger:
    """挂到 keep_x._spawn_trigger：单人读秒模式下，每轮到点前 SOLO_DETECT_BEFORE 秒开始认刷怪，认到马上放。"""
    before = SOLO_DETECT_BEFORE
    lag = SOLO_DETECT_LAG

    def __init__(self, cfg):
        import spawn_watch
        self.det = spawn_watch.QuickDetector(cfg, confirm=SOLO_DETECT_CONFIRM, diff=SOLO_DETECT_DIFF,
                                             threshold=SOLO_DETECT_THRESHOLD, area=SOLO_DETECT_AREA)

    def active(self):
        return SOLO_DETECT and _mode == SOLO and not _recovering

    def _cost(self):
        st = self.det.stats
        if not st.get("frames"):
            return ""
        txt = f"看 {st.get('area', '?')}，{st['frames']} 帧，截图 {st['grab'] / st['frames'] * 1000:.0f}ms/帧"
        if st["checks"]:
            txt += f"，比模板 {st['checks']} 次 {st['check'] / st['checks'] * 1000:.0f}ms/次"
        return f"（{txt}）"

    def __call__(self, target):
        try:
            hit = self.det.run(target, stop=kx._interrupted)
        except Exception as e:
            print(f"[{_stamp()}] 单人读秒：识别出错，按原时间放（{e}）")
            return False
        if hit is None:
            print(f"[{_stamp()}] 单人读秒：到点前 {self.before:g} 秒没认到刷怪，按原时间放{self._cost()}")
            return False
        early = target - time.perf_counter()
        print(f"[{_stamp()}] 单人读秒：认到刷怪（x={hit['x']}，相似度 {hit['score']:.2f}，开始认后 {hit['after']:.2f}s），"
              f"马上放（比原时间早 {early:.2f}s），下一轮再提前 {self.lag:g}s{self._cost()}")
        return True


def _solo_watcher(cfg):
    """单人读秒模式：每轮第一下大招按下后盯着这一轮（直到下一轮开始）：
        大招按下后 SOLO_BAR_DELAY 秒起、SOLO_BAR_WINDOW 秒内怪物血条最多也没到 SOLO_BARS_MIN 条 → 放快了没打到 → 推后 SOLO_LATE 秒，这轮就定了
        这一轮人物被撞退了 SOLO_HITS 次（没按方向/跳跃，小地图 x 突然变了）→ 放慢了 → 提前 SOLO_EARLY 秒
        （不看 HP：大招自己也扣 HP）
        两个都满足按 F2（血条那秒数完才会按 F1，所以 F2 一定优先）。暂停 / 掉下去 / 换了模式 / 这轮被打断就不判断。"""
    done = None
    while not kx._stop_event.is_set():
        time.sleep(0.01)
        if _mode != SOLO or _recovering or SOLO_DETECT:      # SOLO_DETECT：改用到点前认刷怪，不用血条/撞退调
            continue
        start = kx._spawn_round_at
        if not start or start == done or time.perf_counter() - start > 0.3:
            continue                                         # 还没开始 / 这轮看过了 / 不是刚开始的（错过了）
        done = start
        try:
            _solo_round(cfg, start)
        except Exception as e:                               # 截图偶尔失败：这轮不判断
            print(f"[{_stamp()}] 单人读秒：这轮识别出错，不调（{e}）")


_MOVE_KEYS = ("left", "right", kx.JUMP_KEY)


def _moving():
    """方向键或跳跃键现在按着（你按的、脚本按的都算）。"""
    for k in _MOVE_KEYS:
        try:
            if k and kx.keyboard.is_pressed(k):
                return True
        except Exception:
            pass
    return False


_knocks = 0                    # 从开始运行到现在一共被撞退了几次（后台 _knock_watcher 在数）


def _knock_watcher(cfg):
    """单人读秒模式下，后台一直看小地图 x：没按方向/跳跃、x 突然变了 = 被撞退，打 log 并计数。
    暂停 / 掉下去爬回来 / 爬梯子吃 buff 时不算。"""
    global _knocks
    x_prev, last_move, last_hit = None, 0.0, 0.0
    while not kx._stop_event.is_set():
        time.sleep(0.02)
        if (_mode != SOLO or kx._pause_event.is_set() or _recovering or kx._on_route.is_set()
                or kx._fell.is_set()):
            x_prev = None
            continue
        try:
            xy = kx.find_map_xy(cfg)
        except Exception:
            continue
        now = time.perf_counter()
        if _moving():
            last_move = now
        if xy is None:
            continue
        x = xy[0] * kx.MAP_SCALE
        if (x_prev is not None and now - last_move >= SOLO_MOVE_GRACE and now - last_hit >= SOLO_KNOCK_GAP
                and abs(x - x_prev) >= SOLO_KNOCK_PX):
            _knocks += 1
            last_hit = now
            print(f"[{_stamp()}] 被怪撞退了（x {x_prev:.0f} → {x:.0f}）")
        x_prev = x


def _solo_round(cfg, start):
    use_map = kx._map_ready(cfg)
    if not use_map:
        print(f"[{_stamp()}] 单人读秒：没设置小地图，没法看撞退，这轮只看血条")
    knocks0 = _knocks                                        # 这轮开始时的总撞退次数
    hits = 0
    frames = [] if SOLO_SAVE_MISS else None                  # 头 1 秒的截图（血条不够时存下来查）
    seen = []                                                # 头 1 秒里出现过的血条（按位置去重，被数字挡住一下也不怕）
    most = 0
    bars_done = False
    end = start + kx._spawn_interval - 0.05                  # 下一轮开始前结束
    while time.perf_counter() < end:
        if (kx._stop_event.is_set() or kx._pause_event.is_set() or _mode != SOLO or _recovering
                or kx._spawn_round_at != start):
            return                                           # 这轮被打断了（你自己重按大招也算新一轮）
        if not bars_done:
            if time.perf_counter() < start + SOLO_BAR_DELAY:
                pass                                         # 大招还在读条，还没打出来
            elif time.perf_counter() < start + SOLO_BAR_DELAY + SOLO_BAR_WINDOW:
                for bx, by in find_mob_bars(frames):
                    for p in seen:
                        if abs(p[0] - bx) <= SOLO_BAR_MERGE and abs(p[1] - by) <= 10:
                            p[0], p[1] = bx, by      # 同一只怪（可能走了几步）
                            break
                    else:
                        seen.append([bx, by])
                most = len(seen)
            else:
                bars_done = True
                if most < SOLO_BARS_MIN:
                    print(f"[{_stamp()}] 单人读秒：大招按下后 {SOLO_BAR_DELAY:g}~{SOLO_BAR_DELAY + SOLO_BAR_WINDOW:g} 秒只认到 {most} 条血条（< {SOLO_BARS_MIN}），"
                          f"放快了没打到 → 推后 {SOLO_LATE:g} 秒")
                    kx._spawn_add_nudge(SOLO_LATE)
                    if frames:
                        threading.Thread(target=_save_bar_miss, args=(frames, most), daemon=True).start()
                    return
        if _knocks - knocks0 > hits:
            hits = _knocks - knocks0
            print(f"[{_stamp()}] 单人读秒：这轮第 {hits} 次被撞")
        if bars_done and hits >= SOLO_HITS:
            print(f"[{_stamp()}] 单人读秒：这轮被碰到 {hits} 次，大招放慢了 → 提前 {SOLO_EARLY:g} 秒"
                  + f"（数到 {most} 条血条）")
            kx._spawn_add_nudge(-SOLO_EARLY)
            return
        time.sleep(0.02)


def exp_test():
    """python spawn_guard.py exp：读一次经验就退出（看认得准不准）。"""
    exp, info = read_exp()
    print(f"经验 {exp}" if exp is not None else f"读不出来：{info}")


def _window():
    """现在这个间隙还能走多少秒；正按着大招 / 在硬直里 / 马上要开始下一轮了返回 0。"""
    now = time.perf_counter()
    if now < kx._spawn_lock_until:
        return 0.0
    if _mode == LONG or _recovering:         # 长按模式 / 掉下去回位中（不放大招）：硬直过了就随便走
        return float("inf")
    nxt = kx._spawn_next
    if nxt is None:                          # 还没开始计时（等你先放第一下）：随便走
        return float("inf")
    if nxt < now:                            # 这一下刚过（watcher 还没更新下一下的时间）
        return 0.0
    return max(0.0, nxt - now - MOVE_MARGIN)


def _walk(key, seconds):
    """走一小段：先松开攻击键，走完再按回去。"""
    was_holding = kx._holding
    kx.release_hold_key()
    time.sleep(kx.RELEASE_DELAY)
    kx._hold(key, seconds)
    if was_holding and not kx._interrupted():
        kx.press_hold_key()


def _jump_gap(key, x, goal=None):
    """跳过缺口（keep_x.jump_gap，去 goal 路上有多个就连着跳），跳完把攻击键按回去。"""
    was_holding = kx._holding
    kx.jump_gap(key, x, goal)
    if was_holding and not kx._interrupted():
        kx.press_hold_key()


_recovering = False   # 掉下去了：爬上来、走回守位点之前不放任何技能
_goal = None   # 正在往回走的落点（跨间隙保留：这个间隙没走到，下个间隙接着走）
_waiting = False   # 已经打印过「先停，等下个间隙」了


def _guard(cfg):
    """守位：偏出 TRIGGER 就走回守位点。不等间隙/硬直：直接按住方向键，坐标走到了就松开。"""
    global _goal, _waiting
    base = kx.target_pos(cfg)
    if _goal is None:
        x, info = kx.find_pos()
        if x is None:
            return
        dx = x - base
        if abs(dx) <= (TRIGGER_RIGHT if dx > 0 else TRIGGER_LEFT):
            return
        if not kx._confirm(x, base, True):
            return
        _goal = base + random.randint(-kx.RANDOM_LEFT, kx.RANDOM_RIGHT)
        print(f"[{_stamp()}] 偏出守位范围 x={x}（守位点 {base}，偏差 {dx:+d}），直接走回 {_goal}")
    arrive = min(TOLERANCE, TRIGGER_LEFT, TRIGGER_RIGHT)
    for _ in range(kx.MAX_STEPS):
        if kx._interrupted() or kx._falling():
            return
        x, info = kx.find_pos()
        if x is None:
            print(f"[{_stamp()}] {info}，先不走")
            _goal = None
            return
        dx = x - _goal
        db = x - base
        if abs(dx) <= arrive and abs(db) <= (TRIGGER_RIGHT if db > 0 else TRIGGER_LEFT):   # 还得在守位点的 TRIGGER 里，否则马上又算偏了
            print(f"[{_stamp()}] 回到守位点 x={x}")
            _goal = None
            return
        key = "left" if dx > 0 else "right"
        if abs(dx) <= arrive:                  # 离落点够近、离守位点还偏：朝守位点走
            key = "left" if db > 0 else "right"
        if kx.crosses_gap(x, _goal):           # 中间有缺口：跑到起跳点跳过去（多个就连着跳）
            _jump_gap(key, x, _goal)
            time.sleep(kx.SETTLE)
            continue
        sign = 1 if key == "right" else -1
        stop_x = kx.gap_stop(x, key, max(_goal - sign * (arrive // 2), base - sign * (arrive // 2), key=lambda v: v * sign))   # 停在到位范围中间；朝缺口走最多到起跳点
        if (stop_x - x) * sign <= 0:
            print(f"[{_stamp()}] x={x} 往 {key} 再走就掉进缺口，不走")
            _goal = None
            return
        print(f"[{_stamp()}] x={x} 落点={_goal} 偏差={dx:+d} → 按住 {key} 走到 x={stop_x}")
        was_holding = kx._holding
        nx, took, reached = kx.hold_until(key, x, stop_x, brake=True)
        print(f"[{_stamp()}]   松开 {key}：x={nx}（按了 {took:.2f}s{'' if reached else '，没走到'}）")
        if was_holding and not kx._interrupted():
            kx.press_hold_key()
        time.sleep(kx.SETTLE)
    print(f"[{_stamp()}] 按了很多次还没到位")
    _goal = None


# ---------------- 长按模式 ----------------
_long_since = None   # 长按模式：从什么时候开始压住大招键（perf_counter）；没压着 = None
_long_tap = 0.0      # LONG_REPEAT：上次松开再按的时间
_long_back = False   # 被打偏了，正在等硬直结束 / 走回守位点
_long_retapped = False   # LONG_RETAP_AFTER：这次压住后已经补按过一次了
_long_down = False   # 大招键现在是不是按着（hold 压着；tap 点完就松，平时是 False）


def _long_tap_once():
    """tap：点一下大招键。"""
    global _long_tap
    _key_down_checked(SPAWN_KEY)
    time.sleep(LONG_TAP_HOLD)
    kbd.keyUp(SPAWN_KEY)
    _long_tap = time.perf_counter()


def _toggle_long_style(_=None):
    """LONG_STYLE_KEY：切换 hold / tap。真正按/松键在主循环里做（_long_apply_style），这里只改设置。"""
    global LONG_STYLE
    LONG_STYLE = "tap" if LONG_STYLE == "hold" else "hold"
    desc = "一直压住" if LONG_STYLE == "hold" else f"每 {LONG_TAP_INTERVAL} 秒点一下"
    print(f"[{_stamp()}] 长按模式的大招键改成【{LONG_STYLE}】：{desc}")


def _long_apply_style():
    """长按中途切了 hold / tap：hold → 压住；tap → 先松开，接着按 tap 节奏点。"""
    global _long_down, _long_retapped
    if _long_since is None:
        return
    if LONG_STYLE == "hold" and not _long_down:
        _key_down_checked(SPAWN_KEY)
        _long_down, _long_retapped = True, True
    elif LONG_STYLE == "tap" and _long_down:
        kbd.keyUp(SPAWN_KEY)
        _long_down = False


def _long_press():
    """压住大招键（已经压着、在暂停、上一下的硬直还没过就什么也不做）。"""
    global _long_since, _long_tap, _long_retapped, _long_down
    now = time.perf_counter()
    if _long_since is not None or kx._interrupted() or now < kx._spawn_lock_until:
        return
    kx._spawn_self_until = float("inf")      # 脚本自己按的，别让 keep_x 当成你按的去重新计时
    if LONG_STYLE == "tap":
        _long_tap_once()
    else:
        _key_down_checked(SPAWN_KEY)
        _long_down = True
    _long_since = _long_tap = time.perf_counter()
    kx._spawn_lock_until = float("inf")      # 压着的时候人一直在放大招，走不了
    _long_retapped = False
    print(f"[{_stamp()}] 长按：{'压住' if LONG_STYLE == 'hold' else '开始连点'} {SPAWN_KEY.upper()}")


def _long_release():
    """松开大招键，按压了多久算出硬直到什么时候结束（没压着就什么也不做）。"""
    global _long_since, _long_down
    if _long_since is None:
        return
    if _long_down:
        kbd.keyUp(SPAWN_KEY)
        _long_down = False
    now = time.perf_counter()
    casts, kx._spawn_lock_until = kx._spawn_casts(_long_since, now)
    kx._spawn_self_until = now + kx.SPAWN_SELF_GRACE
    print(f"[{_stamp()}] 长按：{'松开' if LONG_STYLE == 'hold' else '停止连点'} {SPAWN_KEY.upper()}（{now - _long_since:.1f} 秒，约 {casts} 下）")
    _long_since = None


def _key_down_checked(key):
    """按下 key，再用键盘钩子确认系统真的收到了「按下」，没收到就重按（最多 3 次）。"""
    for attempt in range(3):
        kbd.keyDown(key)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.05:
            try:
                if keyboard.is_pressed(key):
                    return True
            except Exception:
                return True                  # 钩子不可用：没法确认，就当按上了
            time.sleep(0.005)
        print(f"[{_stamp()}] 长按：{key.upper()} 按下去系统没收到，重按（第 {attempt + 1} 次）")
        kbd.keyUp(key)
        time.sleep(0.02)
    return False


def _long_retap():
    """LONG_RETAP_AFTER：压住后补按一次（防止那一下游戏没吃到）；
    LONG_REPEAT：游戏按住不连放时，每隔一会儿松开再按一下。"""
    global _long_tap, _long_retapped
    if _long_since is None:
        return
    _long_apply_style()
    if LONG_STYLE == "tap":                  # tap：到点就再点一下
        if time.perf_counter() - _long_tap >= LONG_TAP_INTERVAL:
            _long_tap_once()
        return
    if (LONG_RETAP_AFTER and _long_since is not None and not _long_retapped
            and time.perf_counter() - _long_since >= LONG_RETAP_AFTER):
        kbd.keyUp(SPAWN_KEY)
        time.sleep(kx.SPAWN_REPEAT_UP)
        _key_down_checked(SPAWN_KEY)
        _long_tap = time.perf_counter()
        _long_retapped = True
        return
    if not LONG_REPEAT or _long_since is None or time.perf_counter() - _long_tap < LONG_REPEAT:
        return
    kbd.keyUp(SPAWN_KEY)
    time.sleep(kx.SPAWN_REPEAT_UP)
    kbd.keyDown(SPAWN_KEY)
    _long_tap = time.perf_counter()


def _displaced(cfg):
    """确认人偏出了守位范围（连认几帧，防止一帧认错）。"""
    base = kx.target_pos(cfg)
    x, _ = kx.find_pos()
    if x is None:
        return False
    dx = x - base
    if abs(dx) <= (TRIGGER_RIGHT if dx > 0 else TRIGGER_LEFT):
        return False
    if not kx._confirm(x, base, True):
        return False
    print(f"[{_stamp()}] 长按：被打偏了 x={x}（守位点 {base}，偏差 {dx:+d}），松开大招走回去")
    return True


def _long_tick(cfg, need=None):
    """长按模式的一步。need = 要松开大招腾出多少秒空当（到时间按 E / 定时 DRIFT），None = 不用。
    返回 True = 大招已松开、硬直也过了、空当够 need 秒，可以去按 E / 走了。"""
    global _long_back
    if _long_back:                           # 正在回去：_guard 直接按住方向键走（不等硬直）
        _guard(cfg)
        if _goal is None and _window() >= kx.MIN_HOLD:
            _long_back = False
            print(f"[{_stamp()}] 长按：回到守位范围，重新压住大招")
        return False
    if need is not None:                     # 到时间按 E / DRIFT：先松开大招等硬直过去
        _long_release()
        return _window() >= need
    if _displaced(cfg):
        _long_release()
        _long_back = True
        return False
    _long_press()
    _long_retap()
    return False


def _long_stop():
    """离开长按模式 / 暂停 / 爬梯子：松开大招，不再算在回去的路上。"""
    global _long_back
    _long_release()
    _long_back = False


def _recover(cfg):
    """掉下去爬上来后：不放技能，一直走回守位点；回到守位范围就恢复放技能。"""
    global _recovering
    _guard(cfg)
    if _goal is not None or kx._interrupted():
        return
    x, _ = kx.find_pos()
    if x is None:
        return
    dx = x - kx.target_pos(cfg)
    if abs(dx) <= (TRIGGER_RIGHT if dx > 0 else TRIGGER_LEFT):
        _recovering = False
        kx._spawn_hold.clear()
        print(f"[{_stamp()}] 回到守位点 x={x}，恢复放技能")


def _drift():
    """往 DRIFT_DIR 走 DRIFT_PX 像素：不等间隙/硬直，直接按住方向键，坐标走够了就松开。
    返回 False = 认不到位置，下一圈再试。"""
    print(f"[{_stamp()}] x 已经 {kx.still_for():.0f} 秒没变了")
    return kx.drift_walk(DRIFT_DIR, DRIFT_PX)


def main():
    global _recovering
    _apply_settings()

    def toggle_pause(_):
        if kx._pause_event.is_set():
            kx._pause_event.clear()
            print("▶ 继续")
        else:
            kx._pause_event.set()
            print(f"⏸ 已暂停，按 {PAUSE_KEY.upper()} 继续")

    hooks = [keyboard.on_press_key(PAUSE_KEY, toggle_pause, suppress=True)]
    if MODE_KEY:
        hooks.append(keyboard.on_press_key(MODE_KEY, _toggle_mode, suppress=True))
    if LONG_STYLE_KEY:
        hooks.append(keyboard.on_press_key(LONG_STYLE_KEY, _toggle_long_style, suppress=True))
    _, cfg = kx._load()
    gaps = kx.GAP or cfg.get("gaps") or cfg.get("gap")
    if gaps:
        gaps = [gaps] if isinstance(gaps[0], (int, float)) else gaps
        print(f"缺口 {'、'.join(f'{g[0]}～{g[1]}' + (f'(y={g[2]})' if len(g) > 2 else '') for g in gaps)}：走回守位点要经过就在离边 {GAP_LEAD}px 处起跳（多个连着跳）")
    where = "小地图黄点" if kx._map_ready(cfg) else "名牌"
    print(f"大招守位：3 秒后开始（按{where}定位，守位点 = {kx.target_pos(cfg)}，"
          f"范围 -{TRIGGER_LEFT} ～ +{TRIGGER_RIGHT}），请切到游戏窗口……"
          f"{PAUSE_KEY.upper()} 暂停/继续，Ctrl+C 退出")
    print(f"当前【{_mode}模式】" + (f"：每轮 {_intervals[_mode] * 1000:.0f} 毫秒" if _mode in _intervals else "：一直压住大招")
          + (f"，{MODE_KEY.upper()} 轮流切换 读秒({SPAWN_INTERVAL * 1000:.0f}ms) / 单人读秒({SOLO_INTERVAL * 1000:.0f}ms)"
             f" / 压键({PRESS_INTERVAL * 1000:.0f}ms) / 长按" if MODE_KEY else "")
          + (f"，{LONG_STYLE_KEY.upper()} 切换长按的 hold / tap（现在 {LONG_STYLE}）" if LONG_STYLE_KEY else ""))
    time.sleep(3)
    hooks += kx.start_spawn_watcher()
    kx.start_fall_watcher(cfg)
    kx.start_still_watcher()                             # 看人物 x 多久没变（drift 用）
    if SOLO_DETECT:
        kx._spawn_trigger = _SoloTrigger(cfg)              # 单人读秒：到点前认刷怪，认到马上放
    threading.Thread(target=_solo_watcher, args=(cfg,), daemon=True).start()   # 只在单人读秒模式下干活
    if kx._map_ready(cfg):
        threading.Thread(target=_knock_watcher, args=(cfg,), daemon=True).start()   # 撞退 log（只在单人读秒模式下打）
    if EXP_AUTO:
        threading.Thread(target=_exp_watcher, daemon=True).start()
        print(f"经验自动调：每波 ≥{EXP_GOOD} 不调，{EXP_MISS}~{EXP_GOOD} 按 F1，≤{EXP_MISS} 按 F2，"
              f"连续 {EXP_BAD_WAVES} 波没卡上就每波提前 {EXP_CATCHUP} 秒直到卡上")
    next_periodic = time.time()                          # 开始先按一次
    try:
        while not kx._stop_event.is_set():
            if kx._pause_event.is_set():
                _long_stop()
                kx.release_hold_key()
                time.sleep(0.05)
                continue
            if kx._fell.is_set() or kx.below_guard(cfg) is not None:   # 掉下去了：爬回守位层
                _long_stop()
                kx.release_hold_key()
                if not _recovering:
                    print(f"[{time.strftime('%H:%M:%S')}] 不在守位层，爬回去（回到守位点之前不放技能）")
                _recovering = True
                kx._spawn_hold.set()                     # 爬梯子、走回守位点时都不放大招（回到守位点才放开）
                kx._on_route.set()
                kx._fell.clear()
                try:
                    back = kx.climb_to_guard(cfg)
                finally:
                    kx._release_moves()
                    kx._on_route.clear()
                if not back:
                    time.sleep(1)
                continue
            if _recovering:                              # 爬上来了：先走回守位点，期间不放大招、不按 E
                kx.release_hold_key()
                _recover(cfg)
                end = time.time() + CHECK_INTERVAL
                while time.time() < end and not kx._interrupted():
                    time.sleep(0.02)
                continue
            kx.press_hold_key()                          # SPAWN_NO_ATTACK 时什么也不做
            if _mode == LONG:                            # 长按模式：压住大招，偏了才松开走回去
                due_e = bool(PERIODIC_KEY) and time.time() >= next_periodic
                due_d = (bool(DRIFT_INTERVAL and DRIFT_PX) and _goal is None and not _long_back
                         and kx.still_for() >= DRIFT_INTERVAL)
                if due_d and not due_e:                  # 定时走：松开大招，不等硬直，直接按住方向键走
                    _long_release()
                    if _drift():                         # 下一圈自动重新压住大招
                        kx.still_reset()
                elif _long_tick(cfg, PERIODIC_BEFORE + PERIODIC_AFTER + 0.1 if due_e else None):
                    kx.press_periodic_key()
                    next_periodic = time.time() + PERIODIC_INTERVAL
                end = time.time() + CHECK_INTERVAL
                while time.time() < end and not kx._interrupted():
                    time.sleep(0.02)
                continue
            _long_stop()                                 # 刚从长按模式切出来：先松开大招
            _guard(cfg)                                  # 偏出 TRIGGER 就利用间隙走回守位点
            if (PERIODIC_KEY and time.time() >= next_periodic and not kx._interrupted()
                    and _window() >= PERIODIC_BEFORE + PERIODIC_AFTER + 0.1):   # 也在间隙里按，别被硬直吃掉
                kx.press_periodic_key()
                next_periodic = time.time() + PERIODIC_INTERVAL
            if (DRIFT_INTERVAL and DRIFT_PX and _goal is None and kx.still_for() >= DRIFT_INTERVAL
                    and not kx._interrupted() and _drift()):   # 认不到位置就下一圈再试
                kx.still_reset()
            end = time.time() + CHECK_INTERVAL
            while time.time() < end and not kx._interrupted():
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        kx._stop_event.set()
        _long_stop()
        kx.release_hold_key()
        kx._release_moves()
        for key in ("left", "right", "up", "down", kx.JUMP_KEY, PERIODIC_KEY, SPAWN_KEY):
            if key:
                try:
                    kbd.keyUp(key)
                except Exception:
                    pass
        kbd.release_all()
        for h in hooks:
            keyboard.unhook(h)
    print("已停止运行")


def grab_detect_area():
    """自己框单人读秒要看的画面：鼠标移到左上角按 F8，再移到右下角按 F8。按 F10 清除（改回看人物身边）。"""
    import json
    import pyautogui

    cfg = kx._read_cfg()
    print("框单人读秒要看的画面（刷怪的地方）：鼠标移到【左上角】按 F8；想清除自己框的（改回看人物身边）按 F10")
    while True:
        key = keyboard.read_key()
        if key in ("f8", "f10"):
            break
    if key == "f10":
        cfg.pop("detect_box", None)
        print(f"已清除，改回看人物身边 {SOLO_DETECT_AREA}")
    else:
        x1, y1 = pyautogui.position()
        time.sleep(0.3)
        print("鼠标移到【右下角】按 F8")
        keyboard.wait("f8")
        x2, y2 = pyautogui.position()
        left, right = sorted((x1, x2))
        top, bottom = sorted((y1, y2))
        if right - left < 40 or bottom - top < 40:
            sys.exit("框太小了（至少 40x40），请重新框")
        cfg["detect_box"] = [left, top, right, bottom]
        path = os.path.join(os.path.dirname(kx.CONFIG_PATH), "spawn_area.png")
        ImageGrab.grab(bbox=(left, top, right, bottom)).save(path)
        print(f"已保存：单人读秒只看 {right - left}x{bottom - top} 这块（截图在 {path}，可以打开看看对不对）")
    with open(kx.CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)


if __name__ == "__main__":
    {"area": grab_detect_area, "gap": kx.grab_gap, "exp": exp_test, "bars": bars_test, "knock": knock_test}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
