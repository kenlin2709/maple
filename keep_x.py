"""
保持角色在固定的 X 坐标：截屏找到角色头顶的名牌（或勋章），
偏离目标 X 太远时按 ← / → 走回去。

安装：pip install pyautogui pydirectinput keyboard opencv-python pyserial
按键通过 hid_input.py 发送：插了 CH9329 模块就走硬件 USB 键盘，没插就退回 pydirectinput。
用法：
    python keep_x.py map     # 第一步：框住小地图，并把当前黄点位置记为守位目标（守位只看小地图）
    python keep_x.py grab    # 可选：重新截名牌模板（换了角色/名牌才需要）。不用再按位置记，
                             # 追怪/转身时会在整个游戏画面里找名牌定人物位置；认不到就用小地图推算
    python keep_x.py ladder  # 记录梯子：依次站到每个梯子底下按 F8（按爬的顺序），F10 结束（会清掉之前的 bottom / buffspot 记录）
    python keep_x.py portal  # 记录 portal：站到 portal 上按 F8；再自己传送上去、走到要爬的绳子正下方按 F8（F10 结束）
    python keep_x.py gap     # 记录守位平台上的缺口（可多个）：每个缺口站到一边的边上按 F8，再到另一边的边上按 F8；F10 结束（一个没记就按 F10 = 清除）
                             # 走回守位点 / 追怪 / 定时右走要经过缺口时会在边上起跳跳过去（不会走进缺口）
    python keep_x.py buffspot # 设置吃 buff 的点位：站到吃 buff 的位置按 F8（不设就在第一个梯子旁边吃）
    python keep_x.py bottom  # 记录最下面一层回去的梯子：站到最下面一层的梯子底下按 F8（可多个），F10 结束
    python keep_x.py buff    # 截右上角「花花」buff 图标（刚吃完 buff、图标还是全彩色的时候截）
吃 buff：花花图标变灰、出现黄色秒数后会倒数 59 秒，剩 BUFF_GO_AT 秒时 ↓+Alt 往下跳 DROP_COUNT 次，
         走到第一个梯子旁等 BUFF_WAIT 秒吃 buff，再按顺序爬梯子回来守位。没截花花图标时，改成每 BUFF_INTERVAL 秒一次。
    python keep_x.py grab2   # 可选：截第二个模板（比如勋章），主名牌认不到时用它再认一次
    python keep_x.py test    # 只识别不按键，实时显示识别到的位置和偏差
    python keep_x.py         # 开始守位：偏了就自动按方向键修正
    python keep_x.py grabmob # 截一张怪物模板存到 mob_templates（可多截几张不同动作）
    python keep_x.py body    # 名牌不在人物正下方时：鼠标指人物身体中间按 F8，记下名牌和人物的左右差距
守位时：面前没怪、背后有怪，就原地转身打（只转身，不走过去）。
追怪（CHASE_ENABLED）：人只在守位范围（守位点 -TRIGGER_LEFT ～ +TRIGGER_RIGHT）里走动，
         识别「守位范围左右各加攻击范围 ATTACK_REACH」内的怪：攻击范围内没怪就在守位范围里往怪那边走，
         识别范围外的怪不管，范围内没怪了就走回守位点。
         守位优先：人出了守位范围（被打飞等），先不打怪，走回守位范围后再继续打。怪物模板放 mob_templates（可带透明背景、可放子文件夹）。
    python keep_x.py chasetest # 只识别不按键，看守位范围内认到哪些怪（调 CHASE_THRESHOLD 用）
    python keep_x.py mobview   # 开一个窗口显示游戏画面，把认到的怪框起来（绿=认到，黄=差一点），q/Esc 关闭
大招模式（SPAWN_ENABLED）：不追怪、不转身，只守位置。守位开始后你先自己放一次大招 SPAWN_KEY，之后脚本每隔 SPAWN_INTERVAL 秒帮你按一次。
         F1 = 下一下提前 0.05 秒，F2 = 下一下推后 0.05 秒（只调下一下，间隔不变，之后从这下接着数）；
         F3 = 以后每次间隔减 0.05 秒，F4 = 以后每次间隔加 0.05 秒（一直有效，下一下就用新间隔）；
         中途自己再按一次 = 从那次重新计时。
暂停/继续：按 F9（暂停时会松开 Ctrl，继续时重新按住）。
吃 buff 开/关：按 F7（守位时随时切换，初始状态看 BUFF_ENABLED）。
紧急停止：STOP_KEY（现在暂时取消了，用 F9 暂停，或在终端按 Ctrl+C）。

grab 步骤（可选）：把鼠标移到名牌左上角按 F8，再移到右下角按 F8。
建议截「凶凶小麦」名牌：它是唯一的。「高级冒险家勋章」别的玩家也有，可能认错人。

其他脚本也可以直接调用：
    from keep_x import align
    align()      # 修正一次位置后返回
"""

import ctypes
import json
import os
import random
import sys
import threading
import time

import cv2
import keyboard
import numpy as np
import hid_input as kbd   # 按键输出：CH9329 硬件键盘，找不到时自动用 pydirectinput
from PIL import Image, ImageGrab

# Windows 显示缩放不是 100% 时，保证截图坐标和鼠标坐标一致
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()


# ---------------- 可调参数 ----------------
TRIGGER_LEFT = 40       # 角色偏到目标【左边】超过多少像素才开始复位
TRIGGER_RIGHT = 20 # 角色偏到目标【右边】超过多少像素才开始复位
RANDOM_LEFT = 0         # 复位落点最多可以在目标 X【左边】多少像素
RANDOM_RIGHT = 10        # 复位落点最多可以在目标 X【右边】多少像素（两个都设 0 就每次回同一点）
TOLERANCE = 100           # 开始复位后，走到 ±多少像素以内算到位（要小于两个 TRIGGER）
CHECK_INTERVAL = 0.02     # 守位模式下多久检查一次（秒）
LOG_INTERVAL = 0.3        # 同样的日志（比如「身前有怪，打」）最多每隔多少秒打印一次；越小打印越勤
MATCH_THRESHOLD = 0.56    # 识别相似度阈值（0~1），老认不到就调低，认错就调高
SEARCH_HALF_HEIGHT = 150 # 只在目标 Y 上下这么多像素的横条里找，加快速度、减少误认
SEARCH_HALF_WIDTH = 300  # 只在目标 X 左右这么多像素内找名牌，0 = 整个屏幕宽度（要大于 TRIGGER，否则偏远了会认不到）
MAX_JUMP = 240            # 两次识别之间位置最多能跳多少像素（再加上走路距离），跳更远就当认错了人
MAX_JUMP_MEMORY = 10      # 超过这么多秒没认到，就不再限制跳动，重新从最像的开始认
USE_MINIMAP = True       # True = 位置看小地图上的黄点（不会被挡、不受镜头影响）；False = 看名牌
MAP_SCALE = 16           # 小地图 1 像素 ≈ 游戏里多少像素。这样 TRIGGER/TOLERANCE/PX_PER_SEC 还是按游戏像素填
MAP_MIN_AREA = 10        # 黄点至少多少个像素（小地图上队长标记的小黄十字只有 5 个像素，排除掉）
LOST_X = 1100            # 认不到名牌时，当作角色在这个屏幕 x（比如 1100）；None = 认不到就不动
LOG_SCORE = True         # 每次识别名牌都打印相似度和 x；False = 不打印
MATCH_THRESHOLD2 = None  # 第二模板的相似度阈值；None = 和 MATCH_THRESHOLD 一样
PX_PER_SEC = 145         # 角色每秒大约走多少像素，用来估算按键时长
MIN_HOLD = 0.03          # 每次按方向键最短按多久（秒）
MAX_HOLD = 2         # 每次最长按多久，避免一次走过头
SETTLE = 0            # 松开后等角色停稳再重新识别（雪地会滑，可调大）
CONFIRM_FRAMES = 3       # 连续几次识别都超过 TRIGGER 且位置一致才开始复位，防止一帧认错就乱走
CONFIRM_JITTER = 100     # 这几次识别的 x 相差不超过多少像素才算一致
MAX_STEPS = 15           # 一次修正最多按几下，防止来回抖
RELEASE_DELAY = 0      # 松开 Ctrl 后等多久再走（等攻击动作放完，否则方向键按了不动）
FACE_LOWER_HP = False     # 复位后朝向哪边：True=朝怪物血量少的一边，False=朝血量多的一边，None=不转向
TURN_TAP = 0.1          # 转向时方向键点按多久（秒），转不过去就调大，多走了几步就调小
BAR_SEARCH_ABOVE = 250   # 在名牌上方多少像素内找怪物血条
BAR_SEARCH_BELOW = 50    # 在名牌下方多少像素内找怪物血条
BAR_SEARCH_RANGE = 500   # 只数角色左右各多少像素内的血条，0 = 整个屏幕宽度
BAR_STALE = 0.6          # 血条位置和血量都一动不动超过这么多秒，就当是死怪残留的血条，不算（还会误追死怪就调小，活怪被漏掉就调大）
PERIODIC_KEY = "e"       # 守位时定时按一下的键；不需要就设为 None
PERIODIC_INTERVAL = 120   # 每隔多少秒按一次 PERIODIC_KEY
PERIODIC_BEFORE = 0.5    # 按 E 前松开 Ctrl 后先等多久（等攻击动作放完）
BUFF_ENABLED = False      # 吃 buff 开关：False = 不下去吃 buff（掉下去了照样会爬回守位点）
BUFF_INTERVAL = 120      # 没截花花图标时：每隔多少秒下去吃一次 buff；None = 关闭
BUFF_COUNTDOWN = 58      # 花花变灰后倒数多少秒 buff 消失
BUFF_GO_AT = 10           # 倒数剩多少秒时下去
BUFF_DIGIT_MIN = 12      # 花花图标下半部分黄色像素超过这么多 = 出现黄色秒数，开始倒数
BUFF_MATCH = 0.45        # 在右上角找花花图标的相似度阈值
BUFF_CHECK_EVERY = 1     # 每隔多少秒看一次花花图标
JUMP_KEY = "alt"         # 跳跃键
DROP_COUNT = 2           # 往下跳几次（↓+跳跃键）
DROP_WAIT = 0.8          # 每次下跳后等多久落地（秒）
DROP_SIDE_KEY = "left"   # 下跳时同时按住的方向键（从按 ↓+跳 到落地）；None = 不按
BUFF_WAIT = 120            # 没截花花图标时：走到第一个梯子后固定等多久（秒）
PICKUP_KEY = "d"         # 吃完 buff，从第一个梯子顶上走到第二个梯子这一段：先按住方向键再按住这个键捡东西；None = 不按
PICKUP_AFTER = 0.02      # 按下方向键后隔多久再按下 D（秒）
BUFF_WAIT_MAX = 120       # 有花花图标时：最多等多久；图标稳定恢复后就马上走
BUFF_CONFIRM = 0.8       # 花花要连续多少秒都是正常彩色（没有黄色秒数、没在闪）才算吃到了。
                         # 快结束时图标会闪烁，闪的那一下可能看不到黄色秒数，不能当成吃到
LEVEL_MATCH_MAX = 12     # 认层：离哪个已知层（守位层、各梯子底下）最近就算哪层，但最多差这么多小地图像素
                         # （吃 buff 那层的突起实际有 9px，平地和梯子底下差这么多也要算同一层）
FALL_CHECK = 0.03        # 后台每隔多少秒看一次小地图 y，掉下去了马上停技能、停走路（不用等主循环）
LEVEL_TOL = 6            # 小地图 y 差多少像素以内算同一层（一层地面有约 70px 的突起 ≈ 小地图 4.4px，要比它大）
CLIMB_MIN_RISE = 7       # 爬完梯子后黄点至少要比起跳前高这么多（小地图像素）才算爬上去；
                         # 要大于起跳高度和突起高度，否则跳一下、走上突起都会被当成爬上去了
LADDER_TOL = 10          # 走到离梯子 x 多少游戏像素以内就开始爬
CLIMB_TIMEOUT = 8        # 爬一个梯子最多多少秒
JUMP_AHEAD = 50          # 在离梯子多少游戏像素的地方朝梯子起跳（同时按住 ↑ 抓梯子）
CLIMB_RETRIES = 1        # 没抓到梯子最多重试几次
STEP_RISE = 2            # 梯子记录点（梯子底下）比现在站的地方高出这么多（小地图像素，1 = 16 游戏像素）= 梯子在台阶上：
                         # 先跳上台阶、走到梯子底下，再原地 ↑ + 跳 抓梯子（不再退后助跑，免得从台阶上掉下去）
STEP_TOL = 1             # 黄点 y 离梯子记录点这么近（小地图像素）就算已经站上台阶了
STEP_STUCK = 0.15        # 往台阶走时这么多秒没前进 = 被台阶挡住，跳
STEP_TIMEOUT = 5         # 跳上台阶最多花多少秒
WALK_LEAD = 12           # 连贯走路时提前多少游戏像素松开方向键（松开后还会滑一点）
WALK_TIMEOUT = 10        # 一口气跑最多多少秒
STUCK_JUMP_AFTER = 0.3   # 跑的时候卡住多少秒没前进（被突起挡住），就边跑边跳一下
PORTAL_UP_HOLD = 0.4     # 进 portal：↑ 按住多久
PORTAL_WAIT = 1.5        # 进 portal 后等多久再看小地图（传送有过场）
PORTAL_RETRIES = 3       # 没传送成功最多重试几次
PRESS_NEXT_AT = 6        # 爬绳子离顶还有多少小地图像素时，提前按下去下一个目标的方向键
PERIODIC_AFTER = 0.5     # 按完 E 后等多久再按回 Ctrl（等技能放完）
FACE_BACK = False          # 面前没怪、背后有怪时原地转身；False = 关闭
FACE_RANGE = 300         # 只看角色左右多少像素内的怪
BODY_OFFSET_X = None     # 人物身体中心 = 名牌中心 x + 这个值；None = 用 body 模式记下的值（没记过就是 0）
TURN_MAX = 1.0          # 转身时方向键一直按着，直到名牌开始动（= 真的转过去开始走了）就松开；最多按这么久
TURN_MOVE_PX = 2        # 名牌在屏幕上动了这么多像素就算开始走了
TURN_COOLDOWN = 0.5      # 转身后至少隔多久才能再转，防止来回转
MOB_THRESHOLD = 0.7      # 转身用的怪物模板相似度阈值（现在是带透明遮罩匹配，0.3 太松会乱认），认不到就调低，乱认就调高
HOLD_KEY = "ctrl"        # 守位时的攻击键，走路时停下、走完再继续；不需要就设为 None
ATTACK_MODE = "hold"      # "tap" = 连点攻击键（攻击间隙方向键马上生效，走位/转向更准）；"hold" = 一直按住
TAP_DOWN = 0.08          # 连点时每次按下多久（秒）
TAP_UP = 0.10            # 连点时每次松开多久（秒）；打得慢了就调小，走位/转向不灵就调大
CHASE_ENABLED = False     # 追怪：攻击范围内没怪、但守位点附近有怪时，走过去打（要用小地图定位）
ATTACK_REACH = 60       # 攻击范围：怪离人物身体这么多像素以内就停下来打，不再往前走
# 追怪的范围由守位范围决定：
#   人能走动的范围 = 守位点 - TRIGGER_LEFT ～ 守位点 + TRIGGER_RIGHT（在这里面不会触发复位）
#   识别怪的范围   = 上面的范围左右再各加 ATTACK_REACH（站在守位范围边上能打到的怪）
#   识别范围外、画面里看得到的怪：也朝它走，但最多走到守位范围边上（不会超出 TRIGGER），在边上朝着它打
CHASE_LOOK = 500         # 识别范围外左右再多看这么多像素找怪（只用来决定往哪走）；越大扫描越慢，设 0 = 范围外的怪不管
CHASE_STEP = 0.6         # 追怪时每次最多走多少秒，然后重新看怪在哪
CHASE_THRESHOLD = 0.7    # 追怪用的怪物模板相似度阈值（带透明遮罩匹配），认不到就调低，乱认就调高
MOB_SCALE = 0.25         # 找怪时先把截图和模板缩小到这个比例，越小越快（太小会认不准）
MOB_MIN_SIDE = 28        # 模板缩小后最短边至少这么多像素；小怪（比如企鹅）会自动少缩一点，不然太小了到处乱认
MOB_DEDUP = 0.92         # 两张动作帧相似度超过这个就只留一张（动作帧大多差不多，少比几张快很多）
MOB_SCAN_INTERVAL = 0.02 # 守位时后台每隔多少秒找一次怪（找怪在后台线程里跑，不卡守位/走路）
MOB_WORKERS = 16         # 找怪时同时用几个线程比模板（越多越快，CPU 核数以内）
MOB_GRAY_MARGIN = 0.1    # 找怪先用灰度粗筛，阈值比 CHASE_THRESHOLD 低这么多（实测灰度最多比彩色低 0.05，留够余量不漏怪）
MOB_FOCUS = True         # 只比最近认到过的那几种怪的模板（快很多）；新刷出别种怪，最多晚 MOB_FOCUS_FULL 秒认到
MOB_FOCUS_FULL = 2.0     # 每隔多少秒用全部模板找一次（发现新种类的怪）
MOB_FOCUS_KEEP = 5.0     # 一种怪多少秒没认到，就不再比它的模板（等下次全部找时再发现）
MOB_VERIFY_CAP = 200     # 粗筛出的候选超过这么多个，就不逐个细比了，直接整张彩色比
MOB_USE_BARS = True      # 怪和人物重叠、模板认不出来时，用怪头上的绿色血条补上（被打的怪才有血条）
MOB_MEMORY = 0           # 人物身边的怪突然认不到了（被人物挡住），还当它在那里多少秒，防止扔下怪走回守位点；0 = 关掉
MOB_TOP = 0.5            # 怪物模板只用上面这么多（0.5 = 上半身）：脚下常被掉落的物品盖住；1.0 = 整只
MOB_ONLY = ("Skeleton",) # 只用文件名里带这些字的模板（现在打骷髅：OfficerSkeleton_ / SkeletonSoldier_）；() = 全部都用。换图记得改
MOB_SKIP = ()            # 文件名里带这些字的模板完全不用
MOB_DEAD = ("die",)      # 文件名里带这些字的是死亡动画：认到了就当这只怪已经死了（不追、不朝它转身、不记它）
# ---- 大招模式：你先按一次大招，之后每隔 SPAWN_INTERVAL 秒帮你按一次 ----
SPAWN_ENABLED = False     # 守位时开不开大招模式
SPAWN_KEY = "space"      # 大招的键；None = 不开
SPAWN_INTERVAL = 7.06        # 每隔多少秒按一次（秒）；SPAWN_PER_ROUND > 1 时 = 一轮多长
SPAWN_PER_ROUND = 1          # 每轮放几下大招：一直连按大招键，放出这么多下再停
SPAWN_REPEAT = 0.1           # 一轮里每隔多少秒松开再按一次大招键（游戏里按住不放不会再放）；None = 一直按住
SPAWN_REPEAT_UP = 0.03       # 每次松开多久再按下（秒）
SPAWN_SELF_GRACE = 0.5       # 脚本按完大招后这么多秒内听到的大招键，当成脚本自己按的（不算你按的、不重新计时）
SPAWN_CD = 2.0               # 放一下大招后多少秒动不了（按住不放时，每隔这么久放一下）
SPAWN_NO_ATTACK = True   # True = 大招模式下不按攻击键 HOLD_KEY，只按大招
SPAWN_HOLD = 0.08        # 按住多久再松开（秒）
SPAWN_EARLIER_KEY = "f1" # 按一下：下一下提前 SPAWN_NUDGE 秒（只管下一下，可连按叠加）
SPAWN_LATER_KEY = "f2"   # 按一下：下一下推后 SPAWN_NUDGE 秒
SPAWN_NUDGE = 0.05       # F1 / F2 每按一下调多少秒
SPAWN_SHORTER_KEY = "f3" # 按一下：以后每次间隔减 SPAWN_STEP 秒（一直有效）
SPAWN_LONGER_KEY = "f4"  # 按一下：以后每次间隔加 SPAWN_STEP 秒
SPAWN_STEP = 0.001        # F3 / F4 每按一下调多少秒
DRIFT_INTERVAL = 60      # 人物 x 连续多少秒没变（没被怪打动、没走过）就往 DRIFT_DIR 走一小段；None = 不走（守位点不变，走出 TRIGGER 范围照样会自动走回去）
DRIFT_PX = 10         # 每次走多少游戏像素（按键时长 = DRIFT_PX / PX_PER_SEC）
DRIFT_DIR = "left"       # 定时走的方向："left" / "right"
DRIFT_STILL_TOL = 10     # x 变化不超过多少游戏像素算「没变」（小地图黄点识别有约 8 像素抖动）
BRAKE_LEFT = 20          # 守位走回去时提前多少像素松开往左键（松开后还会滑一段，加上小地图 16 像素一格的误差）
BRAKE_RIGHT = 30         # 同上，往右（往右的读数偏晚，要提前得多一点）
BRAKE_LEARN = True       # 每次走完看实际停在哪，自动调 BRAKE_LEFT / BRAKE_RIGHT（只在这次运行里有效，日志里会打出来，好用的值可以抄回上面）
MOVE_TIMEOUT = 10        # 守位走路 / 定时走时方向键最多按住多少秒（大招硬直里人不动，要够等硬直过去）
_DIR_CN = {"left": "左", "right": "右"}
GAP = None               # 缺口：一个填 (左边 x, 右边 x[, 小地图 y])，多个填 [(左, 右, y), ...]；带 y 的只在那层算（游戏像素，和日志里 x= 一样）；None = 用 python keep_x.py gap 记下的；都没有 = 没缺口
GAP_LEAD = 5             # 在离边还有多少像素时起跳（边是你站着记的，一般填 0～10）
GAP_CARRY = 0.3          # 起跳后方向键再按住多久（保证落到缺口对面）
GAP_PRE_KEY = "z"        # 跳缺口时，跑到离缺口边 GAP_PRE_LEAD 像素以内按一下的键（边跑边按）；None = 不按
GAP_PRE_LEAD = 30        # 离缺口边多少游戏像素时按 GAP_PRE_KEY
GAP_PRE_COOLDOWN = 5     # 按过 GAP_PRE_KEY 后多少秒内再跳缺口不再按（没跳过去重跳时不重复按）
GAP_PRE_AFTER_JUMP = True  # True = 先起跳，紧接着在空中按 GAP_PRE_KEY（方向键不松，连贯）；False = 跑到离边 GAP_PRE_LEAD 时先按再跳
GAP_PRE_JUMP_DELAY = 0.05  # GAP_PRE_AFTER_JUMP 时：按下跳跃后隔多少秒按 GAP_PRE_KEY（太早游戏可能吃不到，太晚不连贯）
_gap_pre_last = {}       # 每个缺口上次按 GAP_PRE_KEY 的时间
# ----------------------------------------

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(HERE, "keep_x_template.png")
CONFIG_PATH = os.path.join(HERE, "keep_x_config.json")
TEMPLATE2_PATH = os.path.join(HERE, "keep_x_template2.png")
BUFF_PATH = os.path.join(HERE, "keep_x_buff.png")
MOB_DIR = os.path.join(HERE, "mob_templates")
STOP_KEY = None          # 停止键，比如 "esc"；None = 暂时不设停止键（用 F9 暂停，或在终端按 Ctrl+C 退出）
PAUSE_KEY = "f9"         # 守位时按一下暂停，再按一下继续
BUFF_KEY = "f7"          # 守位时按一下切换吃 buff 开/关（初始状态 = BUFF_ENABLED）；None = 不设热键

_stop_event = threading.Event()
_pause_event = threading.Event()
_holding = False   # HOLD_KEY 当前是否被脚本按住
_no_attack = False # 大招模式开起来且 SPAWN_NO_ATTACK：不按攻击键
_spawn_mode = False  # 大招模式开着：不追怪、不转身，只守位置
_facing = None     # 角色朝向：最后一次按的左右方向键，None = 还不知道
_last_turn = 0.0
_mob_templates = None
_template = None
_template2 = None    # 第二模板（没截过就是 None）
_config = None


def _load():
    global _template, _config
    if _config is None:
        if not os.path.exists(CONFIG_PATH):
            sys.exit("还没有设置，请先运行：python keep_x.py map（小地图）或 grab（名牌）")
        _config = _read_cfg()
        if os.path.exists(TEMPLATE_PATH):
            _template = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_GRAYSCALE)
    else:
        _rebase(_config)              # 游戏窗口挪了：所有屏幕上的点跟着挪
    return _template, _config


def _screen_size():
    """屏幕宽高。直接问系统，不用为了拿尺寸截一整屏（截一整屏要 30~40 毫秒）。"""
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    return ImageGrab.grab().size


# ---------- 屏幕坐标跟着游戏窗口走 ----------
# 配置里的屏幕坐标（小地图框、名牌位置、花花图标框）都是按记录时的游戏窗口位置记的，
# 同时记下当时游戏窗口画面左上角 win_origin。窗口挪了，就把这些点平移同样的距离。
_SCREEN_X = ("target_x",)
_SCREEN_Y = ("target_y",)
_SCREEN_BOX = ("map_box", "buff_box", "detect_box")          # [左, 上, 右, 下]
_game_hwnd = None


GAME_WINDOW_CLASS = "UnityWndClass"   # 游戏窗口的类名（冒险岛怀旧服是 Unity 做的）


def _find_game_window():
    """找游戏窗口，返回窗口句柄；找不到返回 None。
    标题带「冒险岛」的不一定是游戏（浏览器标签页标题里也可能有），所以优先认 Unity 游戏窗口，
    浏览器窗口一律不要；都不是 Unity 的话，取标题带「冒险岛」、画面最大的那个。"""
    if sys.platform != "win32":
        return None
    import ctypes.wintypes as wt
    user32 = ctypes.windll.user32
    found = []      # [(是不是 Unity 窗口, 画面面积, 句柄)]

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def each(hwnd, _):
        if user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(ctypes.c_void_p(hwnd), buf, 256)
            if "冒险岛" in buf.value:
                cls = ctypes.create_unicode_buffer(256)
                user32.GetClassNameW(ctypes.c_void_p(hwnd), cls, 256)
                if cls.value.startswith(("Chrome_WidgetWin", "MozillaWindowClass")):   # 浏览器（Chrome/Edge/火狐）
                    return True
                rc = wt.RECT()
                user32.GetClientRect(ctypes.c_void_p(hwnd), ctypes.byref(rc))
                if rc.right > 200 and rc.bottom > 200:
                    found.append((cls.value == GAME_WINDOW_CLASS, rc.right * rc.bottom, hwnd))
        return True

    user32.EnumWindows(each, 0)
    return max(found)[2] if found else None


def _game_client():
    """游戏窗口画面部分的屏幕坐标 (左, 上, 宽, 高)；找不到 / 最小化了返回 None。"""
    global _game_hwnd
    if sys.platform != "win32":
        return None
    import ctypes.wintypes as wt
    user32 = ctypes.windll.user32
    if not _game_hwnd or not user32.IsWindow(ctypes.c_void_p(_game_hwnd)):
        _game_hwnd = _find_game_window()
    if not _game_hwnd or user32.IsIconic(ctypes.c_void_p(_game_hwnd)):
        return None
    rc = wt.RECT()
    user32.GetClientRect(ctypes.c_void_p(_game_hwnd), ctypes.byref(rc))
    pt = wt.POINT(0, 0)
    user32.ClientToScreen(ctypes.c_void_p(_game_hwnd), ctypes.byref(pt))
    return pt.x, pt.y, rc.right, rc.bottom


def _rebase(cfg):
    """把 cfg 里的屏幕坐标换算到游戏窗口现在的位置（就地修改），返回是否挪了。
    老配置没有 win_origin：当作就是按现在的窗口位置记的。找不到游戏窗口就不动。"""
    client = _game_client()
    if client is None:
        return False
    with _rebase_lock:                # 后台找怪线程和主循环都会调，别挪两次
        return _shift(cfg, [client[0], client[1]])


_rebase_lock = threading.Lock()


def _shift(cfg, now):
    old = cfg.get("win_origin")
    cfg["win_origin"] = now
    if old is None or old == now:
        return False
    dx, dy = now[0] - old[0], now[1] - old[1]
    for k in _SCREEN_X:
        if k in cfg:
            cfg[k] += dx
    for k in _SCREEN_Y:
        if k in cfg:
            cfg[k] += dy
    for k in _SCREEN_BOX:
        if k in cfg:
            l, t, r, b = cfg[k]
            cfg[k] = [l + dx, t + dy, r + dx, b + dy]
    global _last_x
    if _last_x is not None:
        _last_x += dx                 # 名牌上次的位置也跟着挪，不然会当成认错人
    print(f"游戏窗口挪了 ({dx:+d}, {dy:+d})，小地图、名牌、花花图标的位置已跟着挪")
    return True


def _read_cfg():
    """读配置文件，并换算到游戏窗口现在的位置；没有配置文件返回 {}。"""
    if not os.path.exists(CONFIG_PATH):
        return {}
    with open(CONFIG_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    first = "win_origin" not in cfg
    _rebase(cfg)
    if first and "win_origin" in cfg:          # 老配置：记下现在的窗口位置，以后窗口挪了就能跟着挪
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f)
        print(f"已记下游戏窗口位置 {cfg['win_origin']}，以后挪窗口，记过的点会自动跟着挪")
    return cfg


def _grab_gray(bbox):
    img = ImageGrab.grab(bbox=bbox)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)


def _candidates(region, tpl, offset, n=5, threshold=None):
    """在 region 里找最多 n 个相似度过阈值的位置，返回 [(相似度, 屏幕 x), ...]，从高到低。"""
    th, tw = tpl.shape
    if region.shape[0] < th or region.shape[1] < tw:
        return [], 0.0
    result = cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED)
    best = float(result.max())
    out = []
    for _ in range(n):
        _, score, _, loc = cv2.minMaxLoc(result)
        if score < (MATCH_THRESHOLD if threshold is None else threshold):
            break
        out.append((float(score), offset + loc[0] + tw // 2))
        x0 = max(0, loc[0] - tw)                 # 把这个位置附近抹掉，再找下一个
        result[:, x0:loc[0] + tw] = -1
    return out, best


_last_x = None       # 上一次认到的角色 x
_last_x_time = 0.0


def _find_x_raw(tpl=None, shift=0, threshold=None, label="名牌"):
    """返回 (名牌中心 x, 相似度)。找不到返回 (None, 相似度)。
    tpl/shift 用于第二模板：认到的位置 + shift = 主名牌中心 x，这样两种模板给出的 x 一致。
    画面里有好几个像的地方时（别的玩家的名牌/图标），选离上次位置近、走得到的那个；
    跳得比角色能走的还远就当认错。"""
    global _last_x, _last_x_time
    main_tpl, cfg = _load()
    tpl = main_tpl if tpl is None else tpl
    if tpl is None or "target_y" not in cfg:   # 没截过名牌（只用小地图）
        return None, 0.0
    screen_w, screen_h = _screen_size()
    top = max(0, cfg["target_y"] - SEARCH_HALF_HEIGHT)
    bottom = min(screen_h, cfg["target_y"] + SEARCH_HALF_HEIGHT)
    if SEARCH_HALF_WIDTH:
        left = max(0, cfg["target_x"] - SEARCH_HALF_WIDTH)
        right = min(screen_w, cfg["target_x"] + SEARCH_HALF_WIDTH)
    else:
        left, right = 0, screen_w
    cands, best = _candidates(_grab_gray((left, top, right, bottom)), tpl, left + shift, threshold=threshold)
    if not cands and (left, right) != (0, screen_w):
        # 被怪打飞出了搜索范围：整屏再找一次，好走回来
        cands, best = _candidates(_grab_gray((0, top, screen_w, bottom)), tpl, shift, threshold=threshold)
    if not cands:
        return None, best

    now = time.time()
    if _last_x is not None and now - _last_x_time < MAX_JUMP_MEMORY:
        reach = MAX_JUMP + PX_PER_SEC * 2 * (now - _last_x_time)   # 这段时间最多能走多远
        near = [c for c in cands if abs(c[1] - _last_x) <= reach]
        if not near:                            # 最像的几个都跳得太远：当认错，这次不动
            _log(f"{label}位置跳到 {cands[0][1]}（上次 {_last_x}，相似度 {cands[0][0]:.2f}），"
                 f"跳太远当成认错了别人，这次不动")
            return None, cands[0][0]
        score, x = near[0]
    else:
        score, x = cands[0]
    _last_x, _last_x_time = x, now
    return x, score


def _load_template2():
    """读取第二模板，返回 (模板, 配置)；没截过第二模板时模板为 None。"""
    global _template2
    _, cfg = _load()
    if _template2 is None and os.path.exists(TEMPLATE2_PATH):
        _template2 = cv2.imread(TEMPLATE2_PATH, cv2.IMREAD_GRAYSCALE)
    return _template2, cfg


def find_x():
    """返回 (名牌中心 x, 相似度)。认不到时如果设了 LOST_X，就当角色在 LOST_X；否则返回 (None, 相似度)。"""
    x, score = _find_x_raw()
    note = f"名牌相似度 {score:.2f}"
    tpl2, cfg = _load_template2()
    if x is None and tpl2 is not None:      # 主名牌认不到：用第二模板再认一次
        x, score2 = _find_x_raw(tpl2, 0, MATCH_THRESHOLD2, "第二模板")   # 直接用第二模板中心的 x
        note += f"，第二模板 {score2:.2f}" + ("（用它）" if x is not None else "")
        if x is not None:
            score = score2
    if LOG_SCORE:
        print(f"[{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d}] "
              f"{note}  x={x if x is not None else '认不到'}")
    if x is None and LOST_X is not None:
        _log(f"没认到名牌（相似度 {score:.2f}），按预测坐标 x={LOST_X} 处理")
        return LOST_X, score
    return x, score


def _map_ready(cfg):
    return USE_MINIMAP and "map_box" in cfg and "map_target" in cfg


def find_map_xy(cfg):
    """在小地图区域找自己的黄点，返回黄点中心在小地图里的 (x, y)（小数）；找不到返回 None。"""
    l, t, r, b = cfg["map_box"]
    img = np.array(ImageGrab.grab(bbox=(l, t, r, b)).convert("RGB")).astype(np.int16)
    red, green, blue = img[..., 0], img[..., 1], img[..., 2]
    yellow = ((red > 190) & (green > 180) & (blue < 90)).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(yellow, connectivity=8)
    blobs = [(stats[i][4], float(cents[i][0]), float(cents[i][1]))
             for i in range(1, n) if stats[i][4] >= MAP_MIN_AREA]
    if not blobs:
        return None
    _, x, y = max(blobs)                 # 最大的黄色块就是自己
    return x, y


def find_map_dot(cfg):
    """黄点在小地图里的 x；找不到返回 None。"""
    xy = find_map_xy(cfg)
    return None if xy is None else xy[0]


_pos_y = None      # find_pos 最近读到的小地图 y
_pos_y_at = 0.0    # 什么时候读到的


def current_y(max_age=1.0):
    """现在的小地图 y（find_pos 刚读过就直接用，否则重新读）；没小地图 / 认不到返回 None。"""
    if _pos_y is not None and time.time() - _pos_y_at <= max_age:
        return _pos_y
    _, cfg = _load()
    if not _map_ready(cfg):
        return None
    xy = find_map_xy(cfg)
    return None if xy is None else xy[1]


def find_pos():
    """返回 (位置, 说明)。用小地图时位置 = 黄点 x × MAP_SCALE；否则就是名牌的屏幕 x。认不到时位置为 None。"""
    _, cfg = _load()
    if _map_ready(cfg):
        global _pos_y, _pos_y_at
        xy = find_map_xy(cfg)
        if xy is None:
            return None, "小地图上没找到黄点"
        dot, _pos_y, _pos_y_at = xy[0], xy[1], time.time()   # 顺便记下 y（缺口按层区分要用）
        return int(round(dot * MAP_SCALE)), f"黄点 {dot:.1f}"
    x, score = find_x()
    return x, f"相似度={score:.2f}"


def target_pos(cfg):
    if _map_ready(cfg):
        return int(round(cfg["map_target"] * MAP_SCALE))
    return cfg["target_x"]


def grab_map():
    """框住小地图，并把现在黄点的位置记为守位目标。"""
    import pyautogui

    cfg = _read_cfg()
    print("站到想守的位置。鼠标移到【小地图画面】左上角按 F8（只框地图本身，不要框标题栏）")
    keyboard.wait("f8")
    x1, y1 = pyautogui.position()
    time.sleep(0.3)
    print("鼠标移到小地图右下角按 F8")
    keyboard.wait("f8")
    x2, y2 = pyautogui.position()
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if right - left < 20 or bottom - top < 20:
        sys.exit("框太小了，请重新 map")
    cfg["map_box"] = [left, top, right, bottom]
    xy = find_map_xy(cfg)
    if xy is None:
        sys.exit("小地图里没找到黄点，确认框住了小地图、自己的黄点在里面")
    dot = xy[0]
    cfg["map_target"] = dot
    cfg["map_target_y"] = xy[1]          # 守位那一层的高度
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    global _config
    _config = cfg
    print(f"已保存：小地图 {cfg['map_box']}，守位目标 = 黄点 x {dot:.1f}（≈ 游戏 {dot * MAP_SCALE:.0f}px）")


def _interrupted():
    """按了 Esc 停止或 F9 暂停。"""
    return _stop_event.is_set() or _pause_event.is_set()


_fell = threading.Event()       # 后台看到掉下去了：走路马上停、技能马上停，等主循环去爬回来
_on_route = threading.Event()   # 正在爬梯子 / 吃 buff（自己要上下层），这时不算掉下去


def _falling():
    """掉下去了、还没开始爬回去：这时守位层上的走路都要马上停。"""
    return _fell.is_set() and not _on_route.is_set()


def _fall_watcher(cfg):
    while not _stop_event.is_set():
        if not (_on_route.is_set() or _pause_event.is_set() or _fell.is_set()):
            try:
                y = below_guard(cfg)
            except Exception:
                y = None
            if y is not None:
                _fell.set()
                _spawn_hold.set()               # 技能马上停（正在按的大招也会马上松开）
                print(f"[{time.strftime('%H:%M:%S')}] 掉下去了（小地图 y={y:.1f}），马上停技能")
        time.sleep(FALL_CHECK)


def start_fall_watcher(cfg):
    """后台每 FALL_CHECK 秒看一次小地图 y（主循环在走路/确认位置时也能马上发现掉下去了）。"""
    if _map_ready(cfg):
        threading.Thread(target=_fall_watcher, args=(cfg,), daemon=True).start()


_pickup_held = False


def pickup_on():
    """开始捡东西：方向键已经按着，隔 PICKUP_AFTER 秒再按住 D，两个一起按着走。"""
    global _pickup_held
    if PICKUP_KEY and not _pickup_held:
        time.sleep(PICKUP_AFTER)
        kbd.keyDown(PICKUP_KEY)
        _pickup_held = True


def pickup_off():
    global _pickup_held
    if _pickup_held:
        kbd.keyUp(PICKUP_KEY)
        _pickup_held = False


def _key_down(key):
    """按下一个键。捡东西时换了方向：D 要在新方向键之后按，所以先松开 D，按新方向，再按住 D。
    按左右键都记下朝向（吃 buff、爬梯子时走路也会改变朝向）。"""
    global _facing
    if key in ("left", "right"):
        _facing = key
    if key in ("left", "right") and _pickup_held:
        pickup_off()
        kbd.keyDown(key)
        pickup_on()
    else:
        kbd.keyDown(key)


def _key_up(key):
    kbd.keyUp(key)


def _hold(key, seconds):
    global _facing
    if key in ("left", "right"):
        _facing = key
    _key_down(key)
    end = time.time() + seconds
    while time.time() < end and not _interrupted() and not _falling():
        time.sleep(0.005)
    _key_up(key)


_tap_on = threading.Event()   # 连点线程是否在点
_tap_lock = threading.Lock()  # 一次「按下-松开」期间持有，保证停止时攻击键一定是松开的
_tap_thread = None


def _tapper():
    """后台连点 HOLD_KEY：按下 TAP_DOWN 秒，松开 TAP_UP 秒，循环。"""
    while True:
        if not _tap_on.wait(0.05):
            continue
        with _tap_lock:
            if not _tap_on.is_set():
                continue
            kbd.keyDown(HOLD_KEY)
            end = time.time() + TAP_DOWN
            while time.time() < end and _tap_on.is_set():
                time.sleep(0.005)
            kbd.keyUp(HOLD_KEY)
        end = time.time() + TAP_UP
        while time.time() < end:
            time.sleep(0.005)


def press_hold_key():
    """开始攻击：hold 模式按住 HOLD_KEY，tap 模式开始连点（已在攻击则什么也不做）。"""
    global _holding, _tap_thread
    if _no_attack:
        return
    if HOLD_KEY and not _holding:
        if ATTACK_MODE == "tap":
            if _tap_thread is None:
                kbd.using_hardware()   # 先在主线程初始化键盘输出
                _tap_thread = threading.Thread(target=_tapper, daemon=True)
                _tap_thread.start()
            _tap_on.set()
        else:
            kbd.keyDown(HOLD_KEY)
        _holding = True


def release_hold_key():
    """停止攻击，返回时攻击键一定已松开（没在攻击则什么也不做）。"""
    global _holding
    if HOLD_KEY and _holding:
        if ATTACK_MODE == "tap":
            _tap_on.clear()
            with _tap_lock:      # 等正在进行的那一下松开
                pass
        else:
            kbd.keyUp(HOLD_KEY)
        _holding = False


def _tag_near(prev):
    """只在上次名牌位置附近的小块里找名牌（比整个画面找快很多），返回屏幕 (x, y) 或 None。"""
    main_tpl, _ = _load()
    if main_tpl is None:
        return None
    th, tw = main_tpl.shape
    l, t = int(prev[0] - tw // 2 - 60), int(prev[1] - th // 2 - 15)
    gray = _grab_gray((l, t, l + tw + 120, t + th + 30))
    res = cv2.matchTemplate(gray, main_tpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    if score < MATCH_THRESHOLD:
        return None
    return l + loc[0] + tw // 2, t + loc[1] + th // 2


def _turn(want):
    """转身：松开 Ctrl，按住方向键，一直按到名牌开始动（攻击动作放完、真的转过去开始走了）就松开，再按回 Ctrl。
    不用固定等多久：攻击动作多长都行，转过去就停，只多走两三个像素。
    返回 True = 看到人动了（确实转过去了）；False = 没认到名牌或按了 TURN_MAX 秒还没动（算没转过去，朝向不变，马上再转）。"""
    global _facing
    was_holding = _holding
    before = _facing
    release_hold_key()
    start = _name_tag_xy()
    if start is not None:
        start = _tag_near(start)              # 起点也用小块找，和后面比较的找法一样，免得两种找法差几个像素被当成动了
    moved = False
    _key_down(want)
    try:
        if start is None:                     # 认不到名牌：只能按固定时长
            end = time.time() + TURN_TAP
            while time.time() < end and not _interrupted():
                time.sleep(0.005)
        else:
            end = time.time() + TURN_MAX
            misses = 0
            while time.time() < end and not _interrupted():
                cur = _tag_near(start)
                if cur is None:
                    misses += 1
                    if misses >= 3:           # 名牌被挡住/跑出小块了：别一直按着走远
                        break
                    continue
                misses = 0
                if abs(cur[0] - start[0]) >= TURN_MOVE_PX:
                    moved = True
                    break
    finally:
        _key_up(want)
    _facing = want if moved else before       # 只有看到人动了才算转过去了
    if was_holding and not _interrupted():
        press_hold_key()
    return moved


def align(verbose=True):
    """把角色移回目标 X。到位返回 True，认不到或修不好返回 False。
    如果调用前 HOLD_KEY 处于按住状态，走路时会先松开，修正完再按回去。"""
    was_holding = _holding
    try:
        return _align(verbose)
    finally:
        if was_holding and not _interrupted():
            press_hold_key()


_char_tag_y = None   # 上次认到名牌时，名牌在游戏画面里的 y（相对窗口），认不到名牌时用它定找怪高度


def _name_tag_xy():
    """在整个游戏画面里找自己的名牌（keep_x_template.png，不用 grab 记位置），
    返回名牌中心的屏幕 (x, y)；没有模板或认不到返回 None。主名牌认不到就试第二模板。"""
    main_tpl, _ = _load()
    tpl2, _ = _load_template2()
    l, t, r, b = _game_rect()
    gray = None
    for tpl, th in ((main_tpl, MATCH_THRESHOLD), (tpl2, MATCH_THRESHOLD2 or MATCH_THRESHOLD)):
        if tpl is None:
            continue
        if gray is None:
            gray = _grab_gray((l, t, r, b))
        if gray.shape[0] < tpl.shape[0] or gray.shape[1] < tpl.shape[1]:
            continue
        res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score >= th:
            return l + loc[0] + tpl.shape[1] // 2, t + loc[1] + tpl.shape[0] // 2
    return None


def _camera_x(cfg):
    """认不到名牌时，用小地图算人物在屏幕上的 x（名牌中心那条竖线）。
    镜头跟着人物走、走到地图边上就停：人物在地图中间时在画面正中，靠边时偏向那一边。
    镜头移动有点延迟，人在跑的时候会差几十像素。"""
    client = _game_client()
    xy = find_map_xy(cfg)
    if client is None or xy is None:
        return None
    l, _, w, _ = client
    map_w = (cfg["map_box"][2] - cfg["map_box"][0]) * MAP_SCALE
    cx = xy[0] * MAP_SCALE
    cam = min(max(cx, w / 2), max(w / 2, map_w - w / 2))   # 镜头中心，不超出地图两边
    return int(l + w / 2 + (cx - cam))


def char_screen(cfg):
    """人物在屏幕上的位置：返回 (身体中心 x, 名牌 y, 怎么找到的)；找不到返回 (None, None, 原因)。
    先在整个游戏画面里找名牌；认不到就用小地图算 x，y 用上次认到名牌的高度（没有就按画面 65% 高度）。"""
    global _char_tag_y
    client = _game_client()
    tag = _name_tag_xy()
    if tag is not None:
        if client is not None:
            _char_tag_y = tag[1] - client[1]
        return tag[0] + body_offset(cfg), tag[1], "名牌"
    if not _map_ready(cfg):
        return None, None, "认不到名牌，也没设置小地图"
    x = _camera_x(cfg)
    if x is None or client is None:
        return None, None, "认不到名牌，小地图也没找到黄点"
    y = client[1] + (_char_tag_y if _char_tag_y is not None else int(client[3] * 0.65))
    return x + body_offset(cfg), y, "小地图推算"


_bar_tracks = []                 # 跟踪每条血条：{"x", "w", "since", "last", "dead"}
_bar_lock = threading.Lock()


def _filter_bars(xs, dead_xs=()):
    """去掉死怪残留的血条：怪死后血条还会在原地停一会儿。
    ① 位置和长度连续 BAR_STALE 秒没变（活怪被打会掉血、会走动）；② 曾经在死亡动画头上认到过的。"""
    now = time.time()
    keep = []
    with _bar_lock:
        _bar_tracks[:] = [t for t in _bar_tracks if now - t["last"] <= 0.3]
        for x, w in xs:
            t = next((t for t in _bar_tracks if abs(t["x"] - x) <= 3 and abs(t["w"] - w) <= 1), None)
            if t is None:
                t = {"x": x, "w": w, "since": now, "last": now, "dead": False}
                _bar_tracks.append(t)
            t["x"], t["last"] = x, now
            if any(abs(x - d) <= 40 for d in dead_xs):
                t["dead"] = True
            if not t["dead"] and now - t["since"] < BAR_STALE:
                keep.append((x, w))
    return keep


def find_bars(cfg, y=None, dead_xs=()):
    """找屏幕上怪物的绿色血条，返回 [(血条中心 x, 剩余绿色长度), ...]。y = 名牌高度，不给就自己找人物。
    dead_xs = 这次认到的死亡动画的屏幕 x，它们头上的血条以后一直不算。死怪残留的血条会被去掉（见 _filter_bars）。"""
    if y is None:
        _, y, _ = char_screen(cfg)
        if y is None:
            return []
    screen_w, screen_h = _screen_size()
    top = max(0, y - BAR_SEARCH_ABOVE)
    bottom = min(screen_h, y + BAR_SEARCH_BELOW)
    img = np.array(ImageGrab.grab(bbox=(0, top, screen_w, bottom))).astype(np.int16)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    green = (g > 180) & (r < 60) & (b < 60)          # 血条是纯绿 (0,243,0)，树叶是暗绿
    dark = (r < 40) & (g < 40) & (b < 40)
    n, _, stats, _ = cv2.connectedComponentsWithStats(green.astype(np.uint8), connectivity=8)
    xs = []
    for i in range(1, n):
        left, y, w, h, _ = stats[i]
        if not (2 <= h <= 8) or w > 120:              # 血条的绿色部分是一条细横条
            continue
        if y == 0 or not dark[y - 1, left:left + w].mean() > 0.8:   # 绿条上方紧贴一行黑边
            continue
        right = left + w                               # 往右走过空血（黑色）找到血条框右端
        row = y + h // 2
        while right < screen_w and (dark[row, right] or green[row, right]) and right - left < 150:
            right += 1
        xs.append(((left + right) // 2, int(w)))
    return _filter_bars(xs, dead_xs)


def face_by_bars(char_x, cfg, verbose):
    """比较角色左右两边怪物剩余血量（绿色长度之和），转向血量少（或多）的一边。
    只有一边有血条就朝那边；两边都没有或一样多就不转。"""
    if FACE_LOWER_HP is None or _interrupted():
        return
    bars = [(bx, w) for bx, w in find_bars(cfg)
            if not BAR_SEARCH_RANGE or abs(bx - char_x) <= BAR_SEARCH_RANGE]
    left = [w for bx, w in bars if bx < char_x]
    right = [w for bx, w in bars if bx >= char_x]
    hp_l, hp_r = sum(left), sum(right)
    info = f"左边 {len(left)} 只/血量 {hp_l}，右边 {len(right)} 只/血量 {hp_r}"
    if not left and not right:
        if verbose:
            print("附近没有血条，不转向")
        return
    if not left or not right:          # 只有一边有怪：朝有怪的一边
        turn = "left" if left else "right"
    elif hp_l == hp_r:
        if verbose:
            print(f"{info}，一样多，不转向")
        return
    else:
        lower = "left" if hp_l < hp_r else "right"
        turn = lower if FACE_LOWER_HP else ("right" if lower == "left" else "left")
    if verbose:
        print(f"{info} → 朝 {turn}")
    if _holding:
        release_hold_key()
        time.sleep(RELEASE_DELAY)
    _hold(turn, TURN_TAP)
    time.sleep(0.05)


def _confirm(first_x, target, verbose):
    """再识别几次，确认确实偏出了 TRIGGER，而不是某一帧认错了位置。"""
    xs = [first_x]
    for _ in range(CONFIRM_FRAMES - 1):
        time.sleep(0.05)
        x, info = find_pos()
        if x is None:
            if verbose:
                print(f"确认时{info}，不移动")
            return False
        dx = x - target
        if abs(dx) <= (TRIGGER_RIGHT if dx > 0 else TRIGGER_LEFT):
            return False
        xs.append(x)
    if max(xs) - min(xs) > CONFIRM_JITTER:
        if verbose:
            print(f"几次识别位置不一致 {xs}，可能认错了，不移动")
        return False
    return True


# ---------- 守位平台上的缺口（可以有多个）：要经过就在边上起跳跳过去 ----------
def gap_list(y="now"):
    """人物所在那层的缺口 [[左, 右], ...]（游戏像素，从左到右排好）；没缺口返回 []。
    每个缺口可以带小地图 y：(左, 右, y)，只在那层（差 LEVEL_TOL 以内）才算；不带 y = 哪层都算。
    y = "now"：用人物现在的 y；y = 数字：看那一层；y = None：不分层，全部返回。认不到现在的 y 也全部返回。
    参数 GAP 优先（一个 (左, 右[, y]) 或多个 [(左, 右[, y]), ...]），否则用 python keep_x.py gap 记的。"""
    g = GAP
    if not g:
        cfg = _load()[1]
        g = cfg.get("gaps") or cfg.get("gap")
    if not g:
        return []
    if isinstance(g[0], (int, float)):        # 只有一个缺口 (左, 右[, y])
        g = [g]
    if y == "now" and any(len(e) > 2 and e[2] is not None for e in g):
        y = current_y()
    elif y == "now":
        y = None
    out = []
    for e in g:
        gy = e[2] if len(e) > 2 else None
        if y is None or gy is None or abs(gy - y) <= LEVEL_TOL:
            out.append(sorted(e[:2]))
    return sorted(out)


def gap_takeoff(key, gap):
    """往 key 方向跳过缺口 gap 时的起跳点：往右 = 左边的边再往回 GAP_LEAD，往左 = 右边的边再往回 GAP_LEAD。"""
    return gap[0] - GAP_LEAD if key == "right" else gap[1] + GAP_LEAD


def gap_ahead(x, key, y="now"):
    """往 key 方向走，前面最近的缺口（中点在前面的，只看 y 那层，见 gap_list）；没有返回 None。"""
    sign = 1 if key == "right" else -1
    ahead = [g for g in gap_list(y) if ((g[0] + g[1]) / 2 - x) * sign > 0]
    return min(ahead, key=lambda g: ((g[0] + g[1]) / 2 - x) * sign) if ahead else None


def next_gap(x, goal, y="now"):
    """从 x 走到 goal 第一个要经过的缺口（只看 y 那层，见 gap_list）；不用经过返回 None。"""
    g = gap_ahead(x, "right" if goal > x else "left", y)
    if g and ((g[0] + g[1]) / 2 - goal) * ((g[0] + g[1]) / 2 - x) < 0:
        return g
    return None


def crosses_gap(x, goal, y="now"):
    """从 x 走到 goal 要不要经过缺口（只看 y 那层，见 gap_list）。"""
    return next_gap(x, goal, y) is not None


def gap_limit_hold(x, key, hold):
    """朝缺口那边走时，最多走到起跳点，别走进缺口掉下去。返回限制后的按键时长。"""
    g = gap_ahead(x, key)
    if not g:                                   # 前面没缺口：不限
        return hold
    sign = 1 if key == "right" else -1
    room = (gap_takeoff(key, g) - x) * sign
    return min(hold, max(MIN_HOLD, room / PX_PER_SEC)) if room > 0 else min(hold, MIN_HOLD)


def _jump_one(key, x, g):
    """（方向键已按住）跑到缺口 g 的起跳点起跳，再按 GAP_CARRY 秒落到对面。返回最后读到的 x。"""
    sign = 1 if key == "right" else -1
    takeoff = gap_takeoff(key, g)
    print(f"[{time.strftime('%H:%M:%S')}] x={x} 跳过缺口 {g[0]}～{g[1]}（在 x={takeoff} 起跳，往 {key}）")
    edge = g[0] if key == "right" else g[1]
    gid = tuple(g)
    pre_done = not GAP_PRE_KEY or time.time() - _gap_pre_last.get(gid, 0.0) < GAP_PRE_COOLDOWN
    t0 = time.time()
    while not _interrupted() and not _falling():
        if not pre_done and not GAP_PRE_AFTER_JUMP and (edge - x) * sign <= GAP_PRE_LEAD:   # 离缺口边 GAP_PRE_LEAD 以内：边跑边按一下（方向键不松）
            print(f"[{time.strftime('%H:%M:%S')}] x={x} 离缺口边 {(edge - x) * sign}px，按一下 {GAP_PRE_KEY.upper()}")
            _hold(GAP_PRE_KEY, 0.05)
            pre_done = True
            _gap_pre_last[gid] = time.time()
        if (takeoff - x) * sign <= 0 or time.time() - t0 >= 3:
            break
        time.sleep(0.01)
        nx, _ = find_pos()
        if nx is not None:
            x = nx
    if _interrupted() or _falling():
        return x
    if not pre_done and GAP_PRE_AFTER_JUMP:   # 先跳，跳起来马上按 GAP_PRE_KEY（方向键一直按着，不停顿）
        _key_down(JUMP_KEY)
        time.sleep(GAP_PRE_JUMP_DELAY)
        print(f"[{time.strftime('%H:%M:%S')}] x={x} 起跳后按 {GAP_PRE_KEY.upper()}")
        _key_down(GAP_PRE_KEY)
        time.sleep(0.05)
        _key_up(GAP_PRE_KEY)
        _key_up(JUMP_KEY)
        _gap_pre_last[gid] = time.time()
    else:
        _hold(JUMP_KEY, 0.08)
    end = time.time() + GAP_CARRY
    while time.time() < end and not _interrupted():
        time.sleep(0.005)
    nx, _ = find_pos()
    return nx if nx is not None else x


def jump_gap(key, x, goal=None):
    """按住方向键跳过前面的缺口（方向键不松）。给了 goal：去 goal 路上的缺口一个接一个连着跳，中间不松方向键。
    会先松开攻击键（不按回去）。"""
    g = next_gap(x, goal) if goal is not None else gap_ahead(x, key)
    if not g:
        return
    if goal is not None:
        key = "right" if goal > x else "left"
    if _holding:
        release_hold_key()
        time.sleep(RELEASE_DELAY)
    _key_down(key)
    try:
        while g and not _interrupted() and not _falling():
            x = _jump_one(key, x, g)
            g = next_gap(x, goal) if goal is not None else None
    finally:
        _key_up(key)


def gap_need(x, key):
    """跳过前面的缺口大概要多少秒（跑到起跳点 + 跳过去）；前面没缺口返回 0。"""
    g = gap_ahead(x, key)
    return abs(x - gap_takeoff(key, g)) / PX_PER_SEC + GAP_CARRY + 0.1 if g else 0.0


def gap_stop(x, key, stop_x):
    """朝缺口那边走时，停的位置最多到前面最近缺口的起跳点（别走进缺口掉下去）。"""
    g = gap_ahead(x, key)
    if g:
        sign = 1 if key == "right" else -1
        t = gap_takeoff(key, g)
        if (stop_x - t) * sign > 0:
            return t
    return stop_x


_brake = None   # {"left": 像素, "right": 像素}：提前多少松开方向键（第一次用时从 BRAKE_LEFT / BRAKE_RIGHT 来，BRAKE_LEARN 时边走边调）


def hold_until(key, x0, stop_x, brake=False):
    """按住方向键 key，一直读坐标，走到 stop_x（或走过）就松开；不等大招/硬直，硬直里人不动，硬直一过自然就走了。
    brake = True：提前「刹车距离」松开（松开后人还会滑一段），BRAKE_LEARN 时按实际停下的位置调刹车距离。
    MOVE_TIMEOUT 秒还没走到也松开。会先松开攻击键（不按回去）。返回 (最后的 x, 按了多少秒, 走到没有)。"""
    global _brake
    sign = 1 if key == "right" else -1
    if _brake is None:
        _brake = {"left": BRAKE_LEFT, "right": BRAKE_RIGHT}
    b = _brake[key] if brake else 0
    release_at = stop_x - sign * min(b, max(0, (stop_x - x0) * sign - 1))   # 刹车距离不超过要走的距离（至少点一下）
    if _holding:
        release_hold_key()
    _key_down(key)
    t0 = time.time()
    x = x0
    reached = False
    try:
        while not _interrupted() and not _falling() and time.time() - t0 < MOVE_TIMEOUT:
            nx, _ = find_pos()
            if nx is not None:
                x = nx
                if (x - release_at) * sign >= 0:
                    reached = True
                    break
            time.sleep(0.01)
    finally:
        _key_up(key)
    took = time.time() - t0
    if brake and BRAKE_LEARN and reached and (stop_x - x0) * sign >= b + 16 and not _interrupted():
        time.sleep(0.25)                          # 等滑完再看停在哪
        xf, _ = find_pos()
        if xf is not None:
            over = (xf - stop_x) * sign           # 正 = 走过头，负 = 没走到
            nb = max(0, min(80, round(b + 0.5 * over)))
            if nb != b:
                print(f"[{time.strftime('%H:%M:%S')}]   刹车：往 {key} 停在 x={xf}（目标 {stop_x}，{over:+d}px），"
                      f"刹车距离 {b} → {nb}")
                _brake[key] = nb
            x = xf
    return x, took, reached


_still_since = None   # 人物 x 从什么时候起一直没变（time.time()）；None = 现在不算（暂停 / 掉下去 / 认不到）
_still_x = None       # 开始不动时的 x
_still_lock = threading.Lock()


def still_reset():
    """重新开始计「没动」的时间（刚走完 drift 等）。"""
    global _still_since, _still_x
    with _still_lock:
        _still_since, _still_x = None, None


def still_for():
    """人物 x 已经连续多少秒没变了。"""
    with _still_lock:
        return 0.0 if _still_since is None else time.time() - _still_since


def _still_watcher():
    """后台一直看人物 x：变化超过 DRIFT_STILL_TOL（被怪打动、自己走了）就从头计时。
    暂停 / 掉下去 / 爬梯子吃 buff 时不计。"""
    global _still_since, _still_x
    while not _stop_event.is_set():
        time.sleep(0.1)
        if _pause_event.is_set() or _fell.is_set() or _on_route.is_set():
            still_reset()
            continue
        try:
            x, _ = find_pos()
        except Exception:
            continue
        if x is None:
            continue
        with _still_lock:
            if _still_x is None or abs(x - _still_x) > DRIFT_STILL_TOL:
                _still_x, _still_since = x, time.time()


def start_still_watcher():
    if DRIFT_INTERVAL and DRIFT_PX:
        threading.Thread(target=_still_watcher, daemon=True).start()


def drift_walk(key, px, label="定时"):
    """定时走一小段：直接按住方向键，坐标走够 px 就松开（hold_until）。往缺口那边走最多走到起跳点。
    返回 True = 这次算走完了（走够了 / 被缺口挡住不走 / 超时），False = 认不到位置，下次再试。"""
    x0, _ = find_pos()
    if x0 is None:
        return False
    sign = 1 if key == "right" else -1
    stop_x = gap_stop(x0, key, x0 + sign * px)
    dist = (stop_x - x0) * sign
    if dist <= 0:
        print(f"[{time.strftime('%H:%M:%S')}] {label}往{_DIR_CN[key]}走：x={x0} 再走就到缺口了，这次不走")
        return True
    was_holding = _holding
    print(f"[{time.strftime('%H:%M:%S')}] {label}往{_DIR_CN[key]}走 {dist}px：x={x0}，按住 {key} 等坐标变化")
    x, took, reached = hold_until(key, x0, stop_x)
    moved = (x - x0) * sign
    if reached:
        print(f"[{time.strftime('%H:%M:%S')}] {label}走完：x={x0}→{x}（{moved:+d}px，按了 {took:.2f}s）")
    else:
        print(f"[{time.strftime('%H:%M:%S')}] {label}走：按了 {took:.2f}s 只走了 {moved:+d}px（x={x0}→{x}），先松开")
    if was_holding and not _interrupted():
        press_hold_key()
    return True


def _align(verbose):
    _, cfg = _load()
    base = target_pos(cfg)   # 触发判断始终以记录的守位目标为准
    target = base            # 复位时要走到的落点，确认触发后换成随机点
    key = None
    for step in range(MAX_STEPS):
        if _interrupted() or _falling():
            return False
        x, info = find_pos()
        if x is None:
            if verbose:
                print(f"{info}，本次不移动")
            return False
        dx = x - target
        # 还没开始走：偏差没超过对应一侧的 TRIGGER 就不动；已经在走：走到 TOLERANCE 以内才停
        if step == 0:
            limit = TRIGGER_RIGHT if dx > 0 else TRIGGER_LEFT
            if abs(dx) > limit:
                if not _confirm(x, base, verbose):
                    return False
                target = base + random.randint(-RANDOM_LEFT, RANDOM_RIGHT)
                dx = x - target
        else:
            # 到位标准不能比触发阈值还松，否则会停在离目标很远的地方
            limit = min(TOLERANCE, TRIGGER_RIGHT if dx > 0 else TRIGGER_LEFT)
        db = x - base
        if abs(dx) <= limit and abs(db) <= (TRIGGER_RIGHT if db > 0 else TRIGGER_LEFT):   # 还得在守位点的 TRIGGER 里，否则马上又算偏了
            if key:  # 刚走过路，转向后 align 会重新按住 Ctrl
                if verbose:
                    print("到位")
                if not FACE_BACK:   # 开了 FACE_BACK 时由 face_back 负责转身
                    sx, _, _ = char_screen(cfg)   # 判断怪在左在右要用角色在屏幕上的 x
                    if sx is not None:
                        face_by_bars(sx, cfg, verbose)
            return True
        key = "left" if dx > 0 else "right"
        if abs(dx) <= limit:                   # 离落点够近、离守位点还偏：朝守位点走
            key = "left" if db > 0 else "right"
        if crosses_gap(x, target):             # 中间有缺口：跑到边上跳过去（多个就连着跳）
            jump_gap(key, x, target)
            time.sleep(SETTLE)
            continue
        sign = 1 if key == "right" else -1
        arrive = min(TOLERANCE, TRIGGER_LEFT, TRIGGER_RIGHT)
        stop_x = gap_stop(x, key, max(target - sign * (arrive // 2), base - sign * (arrive // 2), key=lambda v: v * sign))   # 停在到位范围中间，留点松键后的滑步
        if (stop_x - x) * sign <= 0:               # 再往前就是缺口：走不了
            if verbose:
                print(f"x={x} 往 {key} 再走就掉进缺口，不走")
            return False
        if verbose:
            tag = f"触发（阈值 {limit}）" if step == 0 else f"继续走（到 ±{TOLERANCE} 内才停）"
            print(f"[{tag}] x={x} 落点={target}（基准 {base}） 偏差={dx:+d} {info} → 按住 {key} 走到 x={stop_x}")
        nx, took, reached = hold_until(key, x, stop_x, brake=True)
        if verbose:
            print(f"  松开 {key}：x={nx}（按了 {took:.2f}s{'' if reached else '，没走到'}）")
        time.sleep(SETTLE)
    if verbose:
        print("按了很多次还没到位，检查 PX_PER_SEC / SETTLE 参数")
    return False


def _load_mobs():
    """读取 mob_templates（含子文件夹）里的怪物模板，每张再加一张左右翻转的。
    返回 [(缩小后的 RGB, 遮罩, 原始宽, 原始高, 缩放比例), ...]。PNG 带透明背景时，透明部分不参与匹配；
    没有透明通道的（grabmob 截的）整张都参与。大怪缩到 MOB_SCALE；小怪缩小后最短边不够 MOB_MIN_SIDE
    就少缩一点（0.5 或原图）。差不多的动作帧只留一张。"""
    global _mob_templates
    if _mob_templates is None:
        kept = []          # [(名字, 缩放, RGB, 遮罩)]
        total = 0
        for root, _, files in os.walk(MOB_DIR):
            for name in sorted(files):
                if (not name.lower().endswith(".png") or any(w in name.lower() for w in MOB_SKIP)
                        or (MOB_ONLY and not any(w.lower() in name.lower() for w in MOB_ONLY))):
                    continue
                dead = any(w in name.lower() for w in MOB_DEAD)
                rgba = np.array(Image.open(os.path.join(root, name)).convert("RGBA"))
                alpha = rgba[..., 3] > 128
                if not alpha.any():
                    continue
                total += 1
                ys, xs = np.where(alpha)                       # 裁掉四周全透明的部分
                rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                full_h, full_w = rgba.shape[:2]
                if MOB_TOP < 1.0:                              # 只要上半部分（脚下常被掉落物盖住）；full_h 还记整只的高
                    rgba = rgba[:max(8, int(round(full_h * MOB_TOP)))]
                crop_h = rgba.shape[0]
                scale = next((s for s in (MOB_SCALE, 0.5, 1.0)
                              if s >= MOB_SCALE and min(crop_h, full_w) * s >= MOB_MIN_SIDE), 1.0)
                small = cv2.resize(rgba, (max(4, int(full_w * scale)), max(4, int(crop_h * scale))),
                                   interpolation=cv2.INTER_AREA)
                rgb = np.ascontiguousarray(small[..., :3])
                mask = cv2.merge([(small[..., 3] > 128).astype(np.uint8)] * 3)
                if any(_same_frame(rgb, mask, r, m) for _, s, r, m, _, _, d in kept if s == scale and d == dead):
                    continue
                kind = _mob_kind(root, name)
                kept.append((kind, scale, rgb, mask, full_w, full_h, dead))
        _mob_templates = []
        for kind, scale, rgb, mask, full_w, full_h, dead in kept:
            for r, m in ((rgb, mask), (rgb[:, ::-1].copy(), mask[:, ::-1].copy())):
                gray = cv2.cvtColor(r, cv2.COLOR_RGB2GRAY)          # 灰度版：先用它快速粗筛候选位置
                _mob_templates.append((r, m, full_w, full_h, scale, dead, gray, np.ascontiguousarray(m[..., 0]), kind))
        n_dead = sum(k[6] for k in kept)
        kinds = sorted({k[0] for k in kept})
        print(f"怪物模板：{total} 张，去掉差不多的动作帧后用 {len(kept)} 张（其中死亡动画 {n_dead} 张；"
              f"加上左右翻转共 {len(_mob_templates)} 张），{len(kinds)} 种怪：{'、'.join(k or '（没名字）' for k in kinds)}")
    return _mob_templates


def _mob_kind(root, name):
    """模板属于哪种怪：子文件夹 + 文件名去掉动作部分（「黑色石头人move_0.png」→「黑色石头人」）。"""
    import re
    stem = re.sub(r"[A-Za-z]+\d*_\d+$", "", os.path.splitext(name)[0])
    sub = os.path.relpath(root, MOB_DIR)
    return stem if sub == "." else os.path.join(sub, stem)


_mob_seen = {}            # {怪的种类: 最后一次认到它的时间}
_mob_full_time = 0.0      # 最后一次用全部模板找怪的时间
_mob_seen_lock = threading.Lock()


def _focus_templates(templates):
    """MOB_FOCUS：每隔 MOB_FOCUS_FULL 秒用全部模板找一次，中间只用最近 MOB_FOCUS_KEEP 秒内认到过的那几种怪的模板。
    返回 (这次用的模板, 是不是全部)。"""
    global _mob_full_time
    now = time.time()
    with _mob_seen_lock:
        recent = {k for k, t in _mob_seen.items() if now - t <= MOB_FOCUS_KEEP}
        if not MOB_FOCUS or not recent or now - _mob_full_time >= MOB_FOCUS_FULL:
            _mob_full_time = now
            return templates, True
    return [t for t in templates if t[8] in recent], False


def _same_frame(rgb_a, mask_a, rgb_b, mask_b):
    """两张模板是不是几乎一样（大小差不多、遮罩内相似度超过 MOB_DEDUP）。"""
    (ha, wa), (hb, wb) = rgb_a.shape[:2], rgb_b.shape[:2]
    if abs(ha - hb) > 3 or abs(wa - wb) > 3:
        return False
    # 小的那张在大的那张里滑一滑（最多差 3 像素），取最像的位置
    big, small, small_mask = (rgb_a, rgb_b, mask_b) if ha * wa >= hb * wb else (rgb_b, rgb_a, mask_a)
    if big.shape[0] < small.shape[0] or big.shape[1] < small.shape[1]:
        h, w = min(ha, hb), min(wa, wb)
        big, small, small_mask = big[:h, :w], small[:h, :w], small_mask[:h, :w]
    res = cv2.matchTemplate(np.ascontiguousarray(big), np.ascontiguousarray(small), cv2.TM_CCOEFF_NORMED,
                            mask=np.ascontiguousarray(small_mask))
    return float(np.nan_to_num(res, nan=-1, posinf=-1, neginf=-1).max()) >= MOB_DEDUP


_pool = None


def _mob_pool():
    """找怪用的线程池（OpenCV 比模板时会放开 GIL，多线程能真的并行）。"""
    global _pool
    if _pool is None:
        from concurrent.futures import ThreadPoolExecutor
        _pool = ThreadPoolExecutor(max(1, MOB_WORKERS))
    return _pool


def _match_mobs_box(bbox, threshold, image=None):
    """在屏幕区域 bbox=(左, 上, 右, 下) 里找怪，返回 [(相似度, 中心 x, 中心 y, 宽, 高, 是否死亡动画), ...]（屏幕坐标），
    同一只怪只留最像的那个（最像死亡动画 = 这只怪在死）。image：已经截好的这块区域（RGB 数组），不传就现截。"""
    left, top, right, bottom = (int(v) for v in bbox)
    if right - left < 20 or bottom - top < 20:
        return []
    full = image if image is not None else np.array(ImageGrab.grab(bbox=(left, top, right, bottom)).convert("RGB"))
    templates, _ = _focus_templates(_load_mobs())
    scaled = {}                                                 # 每种缩放比例的截图只缩一次（彩色 + 灰度）
    for scale in {t[4] for t in templates}:
        img = full if scale == 1.0 else cv2.resize(
            full, (max(1, int(full.shape[1] * scale)), max(1, int(full.shape[0] * scale))),
            interpolation=cv2.INTER_AREA)
        scaled[scale] = (img, cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))

    def clean(res):
        return np.nan_to_num(res, nan=-1, posinf=-1, neginf=-1).astype(np.float32)

    def peaks(res, th, tw, thr):
        # 只要局部最高点（周围半只怪范围内最像的那个），不然一只怪会有一大片点
        peak = cv2.dilate(res, np.ones((max(3, th // 2), max(3, tw // 2)), np.uint8))
        return np.where((res >= thr) & (res >= peak))

    def match_one(t):
        tpl, mask, full_w, full_h, scale, dead, gtpl, gmask, kind = t
        region, gregion = scaled[scale]
        th, tw = tpl.shape[:2]
        if region.shape[0] < th or region.shape[1] < tw:
            return []
        hit = lambda score, x, y: (score, left + (x + tw / 2) / scale, top + y / scale + full_h / 2, full_w, full_h, dead, kind)   # y = 整只怪的中心（模板可能只有上半身）
        # ① 灰度快速粗筛（比彩色快 4 倍），阈值放低 MOB_GRAY_MARGIN，保证彩色能认到的这里都不漏
        gres = clean(cv2.matchTemplate(gregion, gtpl, cv2.TM_CCOEFF_NORMED, mask=gmask))
        ys, xs = peaks(gres, th, tw, threshold - MOB_GRAY_MARGIN)
        if len(ys) > MOB_VERIFY_CAP:                            # 候选太多（画面很像），还是整张彩色比
            res = clean(cv2.matchTemplate(region, tpl, cv2.TM_CCOEFF_NORMED, mask=mask))
            ys, xs = peaks(res, th, tw, threshold)
            return [hit(float(res[y, x]), x, y) for y, x in zip(ys, xs)]
        # ② 只在候选位置附近（±3 像素）用彩色精确比，分数和原来整张彩色比的一样
        out = []
        pad = 3
        for y, x in zip(ys, xs):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            crop = region[y0:min(region.shape[0], y + th + pad), x0:min(region.shape[1], x + tw + pad)]
            res = clean(cv2.matchTemplate(crop, tpl, cv2.TM_CCOEFF_NORMED, mask=mask))
            _, score, _, (dx, dy) = cv2.minMaxLoc(res)
            if score >= threshold:
                out.append(hit(float(score), x0 + dx, y0 + dy))
        return out

    hits = [h for part in _mob_pool().map(match_one, templates) for h in part]   # 多线程一起比模板
    mobs, kinds = [], set()
    for score, mx, my, w, h, dead, kind in sorted(hits, key=lambda h: h[0], reverse=True):
        if all(abs(mx - m[1]) > w * 0.6 or abs(my - m[2]) > h * 0.6 for m in mobs):
            mobs.append((score, int(mx), int(my), int(w), int(h), dead))
            if score >= CHASE_THRESHOLD:
                kinds.add(kind)
    now = time.time()
    with _mob_seen_lock:                                        # 记下认到了哪几种怪
        for kind in kinds:
            _mob_seen[kind] = now
    return mobs


def _match_mobs(left, right, y, threshold):
    """在屏幕 x 从 left 到 right、名牌高度 y 附近的横条里找怪，返回 [(相似度, 怪中心屏幕 x, 怪宽度, 是否在死), ...]。"""
    screen_w, screen_h = _screen_size()
    left, right = max(0, int(left)), min(screen_w, int(right))
    top = max(0, int(y) - BAR_SEARCH_ABOVE)
    bottom = min(screen_h, int(y) + BAR_SEARCH_BELOW)
    found = _match_mobs_box((left, top, right, bottom), threshold)
    mobs = []
    for score, mx, _, w, _, dead in found:                      # 横条里只按 x 区分怪
        if all(abs(mx - m[1]) > w * 0.6 for m in mobs):
            mobs.append((score, mx, w, dead))
    return mobs


def _game_rect():
    """游戏窗口画面部分的屏幕坐标 (左, 上, 右, 下)；找不到返回整个屏幕。"""
    client = _game_client()
    if client is not None:
        x, y, w, h = client
        return x, y, x + w, y + h
    w, h = _screen_size()
    return 0, 0, w, h


def mob_view():
    """开一个窗口实时显示游戏画面，把认到的怪框起来：
    绿框 = 相似度够（会追/会转身），黄框 = 差一点（CHASE_THRESHOLD 的 80% 以上，调阈值参考），
    紫色竖线 = 认到的怪物血条（怪和人物重叠、模板认不出时靠它）。
    青色横条 = 守位时实际找怪的高度范围（人物名牌高度附近），红色竖线 = 认为的人物位置，
    粉色竖线 = 攻击范围（人物左右各 ATTACK_REACH）。在窗口里按 q 或 Esc 关闭。"""
    _load_mobs()
    cfg = _read_cfg()
    low = CHASE_THRESHOLD * 0.8
    win = "mob view (q / Esc to close)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    placed = False
    print(f"识别窗口已打开：绿框 ≥ {CHASE_THRESHOLD}，黄框 {low:.2f}~{CHASE_THRESHOLD}。在窗口里按 q / Esc 关闭")
    # 识别（模板匹配、找名牌、找血条）放在后台线程里跑，窗口只管截图和画框，帧率就不被识别拖慢
    state = {"mobs": [], "cost": 0.0, "char": (None, None, ""), "dot": None, "bars": [], "fps": 0.0, "stop": False}

    def worker():
        while not state["stop"]:
            _rebase(cfg)                                       # 窗口挪了，青色横条跟着挪
            rect = _game_rect()
            t0 = time.time()
            mobs = _match_mobs_box(rect, low)
            cost = time.time() - t0
            cx, cy, how = char_screen(cfg)
            dot = find_map_xy(cfg) if cy is not None and _map_ready(cfg) else None
            bars = find_bars(cfg, cy) if MOB_USE_BARS and cy is not None else []
            state.update(mobs=mobs, cost=cost, char=(cx, cy, how), dot=dot, bars=bars)

    threading.Thread(target=worker, daemon=True).start()
    frames, fps_t0 = 0, time.time()
    while True:
        rect = _game_rect()
        l, t, r, b = rect
        img = np.array(ImageGrab.grab(bbox=rect).convert("RGB"))
        show = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        mobs, cost, bars, dot = state["mobs"], state["cost"], state["bars"], state["dot"]
        cx, cy, how = state["char"]
        y1 = y2 = None
        if cy is not None:                                     # 守位时的找怪横条 + 人物位置
            y1, y2 = cy - BAR_SEARCH_ABOVE - t, cy + BAR_SEARCH_BELOW - t
            cv2.rectangle(show, (0, y1), (show.shape[1] - 1, y2), (255, 255, 0), 1)
            cv2.line(show, (int(cx - l), y1), (int(cx - l), y2), (0, 0, 255), 2)
            cv2.putText(show, "me (tag)" if how == "名牌" else "me (minimap)", (int(cx - l) + 4, y2 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            for side in (-1, 1):                               # 粉色 = 攻击范围（ATTACK_REACH）：怪进了这两条线之间就停下来打
                ax = int(cx - l + side * ATTACK_REACH)
                cv2.line(show, (ax, y1), (ax, y2), (180, 105, 255), 2)
                cv2.putText(show, f"reach {ATTACK_REACH}", (ax + 3 if side > 0 else ax - 85, y1 + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 105, 255), 1)
            if dot is not None:                                # 守位范围（白）和识别怪的范围（橙），换算到屏幕上
                z = chase_zone(cfg)
                to_x = lambda gx: int(cx - l + gx - dot[0] * MAP_SCALE)
                for gx, color, label in ((z["move_l"], (255, 255, 255), "guard"), (z["move_r"], (255, 255, 255), "guard"),
                                         (z["detect_l"], (0, 140, 255), "detect"), (z["detect_r"], (0, 140, 255), "detect")):
                    cv2.line(show, (to_x(gx), y1), (to_x(gx), y2), color, 1)
                    cv2.putText(show, label, (to_x(gx) + 3, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
                gx0 = to_x(z["guard"])
                cv2.line(show, (gx0, y1), (gx0, y2), (255, 255, 255), 2)
        good = 0
        for score, mx, my, w, h, dead in mobs:
            ok = score >= CHASE_THRESHOLD
            good += ok and not dead
            color = (160, 160, 160) if dead else (0, 255, 0) if ok else (0, 220, 255)   # 灰框 = 死亡动画
            p1 = (int(mx - w / 2 - l), int(my - h / 2 - t))
            p2 = (int(mx + w / 2 - l), int(my + h / 2 - t))
            cv2.rectangle(show, p1, p2, color, 2)
            cv2.putText(show, f"{'dead ' if dead else ''}{score:.2f}", (p1[0] + 2, p1[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        for bx, _ in bars if y1 is not None else []:            # 紫色竖线 = 认到的怪物血条（重叠时靠它）
            x = int(bx - l)
            if 0 <= x < show.shape[1]:
                cv2.line(show, (x, max(0, y1)), (x, y2), (255, 0, 255), 2)
        frames += 1
        if time.time() - fps_t0 >= 1:
            state["fps"], frames, fps_t0 = frames / (time.time() - fps_t0), 0, time.time()
        cv2.putText(show, f"mobs {good} (+{len(mobs) - good} weak)  bars {len(bars)}  detect {cost:.2f}s  {state['fps']:.0f} fps",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(win, show)
        if not placed:                                         # 窗口放到游戏右边，别挡住游戏
            screen_w = _screen_size()[0]
            room = screen_w - r - 10                           # 游戏右边还剩多宽
            vw = r - l if room < 400 else min(r - l, room)
            cv2.resizeWindow(win, vw, (b - t) * vw // max(1, r - l))
            cv2.moveWindow(win, r + 5 if room >= 400 else l, max(0, t))
            placed = True
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    state["stop"] = True
    cv2.destroyAllWindows()


def find_mobs(cfg, char_x, char_y):
    """角色左右 FACE_RANGE 内的怪，返回 (有血条的怪, 只被模板认到的怪)，
    都是相对角色的 x 偏移列表（负数在左，正数在右）。"""
    hits = _match_mobs(char_x - FACE_RANGE - 150, char_x + FACE_RANGE + 150, char_y, MOB_THRESHOLD)
    dead = [mx - char_x for _, mx, _, is_dead in hits if is_dead]
    bars = [bx - char_x for bx, _ in find_bars(cfg, char_y, [char_x + d for d in dead]) if abs(bx - char_x) <= FACE_RANGE
            and all(abs(bx - char_x - d) > 40 for d in dead)]          # 在死的怪头上的血条不算
    mobs = []
    for _, mx, _, is_dead in hits:
        if is_dead:
            continue
        d = mx - char_x
        if abs(d) <= FACE_RANGE and all(abs(d - b) > 40 for b in bars):   # 已经有血条的怪不重复算
            mobs.append(d)
    return bars, mobs


_mob_memory = []    # [(怪的游戏 x, 最后一次真的看到它的时间)]，只记人物身边的怪


def find_chase_mobs(cfg):
    """找识别范围（守位范围 + 攻击范围，见 chase_zone）以内的怪。
    返回 (人物游戏 x, [怪的游戏 x, ...], 说明, [其中这次真的看到的怪])；认不到人物返回 (None, [], 说明, [])。
    「真的看到」= 模板或血条认到的；只靠记忆补上的怪不算（转身只看真的看到的）。
    游戏 x 用小地图换算；屏幕上的距离 = 游戏里的距离，所以 怪游戏 x = 人物游戏 x + (怪屏幕 x - 人物屏幕 x)。"""
    xy = find_map_xy(cfg)
    if xy is None:
        return None, [], "小地图上没找到黄点", []
    char_sx, char_sy, how = char_screen(cfg)
    if char_sx is None:
        return None, [], how, []
    char_game = xy[0] * MAP_SCALE
    guard = target_pos(cfg)
    # 守位范围换算到屏幕上，左右再多找半只怪的宽度（怪中心在范围内、身体可能露在外面）
    z = chase_zone(cfg)
    gl, _, gr, _ = _game_rect()
    zone_l = max(gl, char_sx + (z["detect_l"] - char_game) - 150 - CHASE_LOOK)
    zone_r = min(gr, char_sx + (z["detect_r"] - char_game) + 150 + CHASE_LOOK)
    found = _match_mobs(zone_l, zone_r, char_sy, CHASE_THRESHOLD)
    mobs = [char_game + (mx - char_sx) for _, mx, _, dead in found if not dead]
    dying = [char_game + (mx - char_sx) for _, mx, _, dead in found if dead]   # 在放死亡动画的怪：当它没了
    extra = []
    # 怪和人物重叠时模板认不出来：
    # ① 被打的怪头上有绿色血条，人挡不住它，用血条补上
    if MOB_USE_BARS:
        for bx, _ in find_bars(cfg, char_sy, [mx for _, mx, _, dead in found if dead]):
            if zone_l <= bx <= zone_r:
                gx = char_game + (bx - char_sx)
                if all(abs(gx - m) > 40 for m in mobs + dying):
                    mobs.append(gx)
                    extra.append("血条")
    # ② 刚才在人物身边认到的怪，这次突然认不到了：多半是被人物挡住了，再算它 MOB_MEMORY 秒
    now = time.time()
    near = ATTACK_REACH + 30
    seen = list(mobs)                                          # 这次真的看到的（模板 + 血条）
    memory = [(gx, t) for gx, t in _mob_memory if MOB_MEMORY > 0 and now - t <= MOB_MEMORY
              and all(abs(gx - m) > 80 for m in seen + dying)] # 过期的、这次又看到了的（怪会走，放宽到 80px）、在死的都去掉
    for gx, _ in memory:
        if abs(gx - char_game) <= near:
            mobs.append(gx)
            extra.append("记忆")
    memory += [(m, now) for m in seen if abs(m - char_game) <= near]   # 身边看到的怪刷新记忆时间
    _mob_memory[:] = memory
    inside = sorted(int(m) for m in mobs if z["detect_l"] <= m <= z["detect_r"])
    seen_inside = sorted(int(m) for m in seen if z["detect_l"] <= m <= z["detect_r"])
    outside = sorted(int(m) for m in seen if not z["detect_l"] <= m <= z["detect_r"])
    info = (f"人物 x={char_game:.0f}，守位点 {guard}，识别范围 {z['detect_l']}~{z['detect_r']}，范围内怪 {inside}"
            + (f"（其中 {extra.count('血条')} 只靠血条、{extra.count('记忆')} 只靠记忆）" if extra else "")
            + (f"，范围外怪 {outside}" if outside else "")
            + (f"，{len(dying)} 只在死（不算）" if dying else ""))
    if not inside and outside:
        # 范围内没怪、范围外看得到怪：交给 chase_step 朝它走（最多走到守位范围边上）
        return char_game, outside, info + "（范围外，只朝它走、不出守位范围）", outside
    return char_game, inside, info, seen_inside


_chase_turn = 0.0
_scan = {"time": 0.0, "result": None, "running": False}   # 后台找怪的最新结果
_last_move_end = 0.0      # 追怪最后一次走路/转身结束的时间：比它早的找怪结果已经过时了
_returning = False        # 正在回守位点（跑出守位范围了）：回到守位范围之前不追怪
CHASE_EDGE_MARGIN = 10    # 追怪最多走到离守位范围边缘还差这么多像素，留点余量（松开方向键还会滑一点，别一滑就出界）


def chase_zone(cfg):
    """追怪用到的范围（游戏像素）：
    move_l ~ move_r     人能走动的范围 = 守位点 - TRIGGER_LEFT ～ 守位点 + TRIGGER_RIGHT
    detect_l ~ detect_r 识别怪的范围   = 走动范围左右各加 ATTACK_REACH"""
    guard = target_pos(cfg)
    move_l, move_r = guard - TRIGGER_LEFT, guard + TRIGGER_RIGHT
    return {"guard": guard, "move_l": move_l, "move_r": move_r,
            "detect_l": move_l - ATTACK_REACH, "detect_r": move_r + ATTACK_REACH}


def _scanner(cfg):
    """后台线程：每 MOB_SCAN_INTERVAL 秒找一次守位范围内的怪，结果放进 _scan。"""
    _load_mobs()
    while not _stop_event.is_set():
        t0 = time.time()
        if not _pause_event.is_set():
            try:
                result = find_chase_mobs(cfg)
            except Exception as e:                            # 截图偶尔失败：这次当没找到
                result = (None, [], f"找怪出错：{e}", [])
            _scan["result"], _scan["time"] = result, t0       # 记截图开始的时间
        time.sleep(max(0.0, MOB_SCAN_INTERVAL - (time.time() - t0)))


def start_scanner(cfg):
    if CHASE_ENABLED and not _spawn_mode and _map_ready(cfg) and not _scan["running"]:
        _scan["running"] = True
        threading.Thread(target=_scanner, args=(cfg,), daemon=True).start()
        z = chase_zone(cfg)
        print(f"追怪：后台每 {MOB_SCAN_INTERVAL} 秒找一次怪。守位点 {z['guard']}，人在 {z['move_l']}~{z['move_r']} 内走动，"
              f"识别 {z['detect_l']}~{z['detect_r']} 内的怪（守位范围 + 攻击范围 {ATTACK_REACH}）")


_WAIT_SCAN = "等后台找怪结果"


def _latest_chase_mobs(cfg):
    """后台在找怪就用它的最新结果（要比上次走路/转身晚截的，最多等 0.5 秒）；没开后台就现找。
    还没等到新结果时，说明是 _WAIT_SCAN。"""
    if not _scan["running"]:
        return find_chase_mobs(cfg)
    deadline = time.time() + 0.5
    while _scan["time"] <= _last_move_end and time.time() < deadline and not _interrupted():
        time.sleep(0.01)
    if _scan["result"] is None or _scan["time"] <= _last_move_end:
        return None, [], _WAIT_SCAN, []
    return _scan["result"]


def _chase_face(want, info, verbose):
    """追怪时转向 want（左/右）。已经朝着就不按；转身只有看到名牌动了才算成功（_turn 里记朝向），
    没成功朝向不变，下一步（过 TURN_COOLDOWN 后）会再转。返回是否按了键。"""
    global _chase_turn, _last_move_end
    if want == _facing:
        _log(f"追怪：{info} → 身前有怪，打")
        return False
    if time.time() - _chase_turn < TURN_COOLDOWN:
        return False
    moved = _turn(want)
    if moved:                                  # 没转过去不记时间：不用等冷却，下一步马上再转
        _chase_turn = _last_move_end = time.time()
    if verbose:
        print(f"追怪：{info} → 身前没怪、身后有怪，转身 {want}："
              + ("看到人动了，转身成功" if moved else "人没动，没转过去，马上再转"))
    return True


def chase_step(verbose=True):
    """追怪走一步。识别范围（守位范围 + 攻击范围）内没怪：返回 False，交给 align 回守位点。
    有怪：最近的怪在 ATTACK_REACH 内就朝它站着打；不在就朝它走一段（不走出守位范围）。返回 True。"""
    global _chase_turn, _last_move_end, _returning
    if not CHASE_ENABLED or _spawn_mode or _interrupted() or _falling():
        return False
    _, cfg = _load()
    if not _map_ready(cfg):
        return False
    z = chase_zone(cfg)
    # 守位优先：人出了守位范围（TRIGGER_LEFT / TRIGGER_RIGHT，比如被怪打飞），先不打怪，交给 align 走回去
    xy = find_map_xy(cfg)
    if xy is not None:
        pos = xy[0] * MAP_SCALE
        off = pos - z["guard"]
        out = not (z["move_l"] <= pos <= z["move_r"])
        if out and not _returning:
            _returning = True
            print(f"[{time.strftime('%H:%M:%S')}] 守位优先：离守位点 {off:+.0f}，出了守位范围 "
                  f"(-{TRIGGER_LEFT}~+{TRIGGER_RIGHT})，先不打怪，回守位点")
        elif _returning and not out:
            _returning = False
            print("守位优先：回到守位范围了，继续打怪")
    if _returning:
        return False                                          # 交给 align 走回守位点
    char_x, mobs, info, seen = _latest_chase_mobs(cfg)
    if char_x is None:
        if info == _WAIT_SCAN and time.time() - _last_move_end < 2.0:
            # 刚转身/走完，后台还没拿到新截图：原地接着打，别交给 align/face_back（它们规则不一样，会乱转）
            return True
        _log(f"追怪：{info}")
        return False
    if not mobs:
        return False
    nearest = min(mobs, key=lambda m: abs(m - char_x))
    d = nearest - char_x
    want = "right" if d > 0 else "left"
    guard = target_pos(cfg)
    if abs(d) <= ATTACK_REACH:
        # 攻击范围内有怪：身前有怪就直接打；身前没怪、身后有怪才转身。15px 以内算贴身，哪边都打得到。
        # 朝向只看这次真的看到的怪；只靠记忆补上的怪（多半刚被打死或挡住）只用来「别走开」，不用来定朝向，
        # 不然刚死在面前的怪还会被当成「身前有怪」，背后的怪就一直不转身去打
        real = [m - char_x for m in seen if abs(m - char_x) <= ATTACK_REACH]
        near = real or [m - char_x for m in mobs if abs(m - char_x) <= ATTACK_REACH]
        left = [x for x in near if x < -15]
        right = [x for x in near if x > 15]
        if not (left or right):
            _log(f"追怪：{info} → 怪贴身，原地打")
            return True
        if left and right:
            # 两边都有怪：朝着的那边有怪就不转；还不知道朝向就朝近的那只
            if _facing is None:
                _chase_face("left" if min(left, key=abs) > -min(right) else "right", info, verbose)
            else:
                _log(f"追怪：{info} → 两边都有怪，身前有怪，打")
            return True
        _chase_face("left" if left else "right", info, verbose)
        return True
    # 走到离怪还差一点攻击范围的地方，但不走出守位范围
    goal = nearest - (1 if d > 0 else -1) * ATTACK_REACH * 0.7
    lo = min(guard, z["move_l"] + CHASE_EDGE_MARGIN)
    hi = max(guard, z["move_r"] - CHASE_EDGE_MARGIN)
    goal = min(max(goal, lo), hi)
    if crosses_gap(char_x, goal):
        _chase_face(want, info + " → 怪在缺口对面，不过去", verbose)
        return True
    dist = goal - char_x
    if abs(dist) < PX_PER_SEC * MIN_HOLD or (dist > 0) != (d > 0):
        # 已经在守位范围边上、走不过去了：至少朝着怪打（以前这里不转身，背对着怪就一直打空）
        _chase_face(want, info + " → 已到守位范围边上", verbose)
        return True
    hold = gap_limit_hold(char_x, want, min(CHASE_STEP, max(MIN_HOLD, abs(dist) / PX_PER_SEC)))
    if verbose:
        print(f"追怪：{info} → 最近的怪在 {d:+.0f}，按 {want} {hold:.2f}s")
    if _holding:
        release_hold_key()
        time.sleep(RELEASE_DELAY)
    _hold(want, hold)
    _chase_turn = _last_move_end = time.time()          # 走路本身就转过去了，算一次转身
    return True


def chase_test():
    """只识别不按键：实时显示守位范围内认到的怪。"""
    _, cfg = _load()
    if not _map_ready(cfg):
        sys.exit("追怪要先设置小地图（python keep_x.py map）")
    _load_mobs()
    print("只识别不按键，Ctrl+C 退出")
    try:
        while True:
            t0 = time.time()
            _, _, info, _ = find_chase_mobs(cfg)
            print(f"[{time.time() - t0:.2f}s] {info}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()


def face_back(verbose=True):
    """只转身、不走路：面前没怪而背后有怪时，转向背后。
    游戏经常吞掉转身的按键（攻击动作没放完、点按太短），脚本却以为已经转过去了，
    所以转身要看到名牌动了才算成功；没成功朝向不变，下次再转。"""
    global _last_turn
    if not FACE_BACK or _interrupted() or time.time() - _last_turn < TURN_COOLDOWN:
        return
    _, cfg = _load()
    x, y, how = char_screen(cfg)
    if x is None:
        _log(f"转身：{how}，跳过")
        return
    bars, others = find_mobs(cfg, x, y)   # 用人物身体中心判断怪在前还是在后
    # 有血条的怪（已经在打的）优先：只要附近有血条，就只按血条决定朝向；没有血条才看模板认到的怪
    mobs, kind = (bars, "血条") if bars else (others, "怪")
    left = [d for d in mobs if d < -15]       # 15px 以内算贴身，哪边都打得到，不因它转身
    right = [d for d in mobs if d > 15]
    info = f"{kind} 左{len(left)} 右{len(right)}（{sorted(mobs)}），以为朝 {_facing}"
    if not left and not right or (left and right):
        _log(f"转身：{info} → 不转（没怪或两边都有）")
        return
    want = "left" if left else "right"        # 怪只在一边：应该朝那边
    if want == _facing:
        _log(f"转身：{info} → 已经朝怪")
        return
    moved = _turn(want)
    if moved:                                  # 没转过去不记时间：下次马上再转
        _last_turn = time.time()
    if verbose:
        print(f"转身：{info} → 转身 {want}：" + ("看到人动了，转身成功" if moved else "人没动，没转过去，马上再转"))


_last_log = ""
_last_log_time = 0.0


def _log(msg):
    """同样的信息每 LOG_INTERVAL 秒最多打印一次，避免刷屏。"""
    global _last_log, _last_log_time
    if msg != _last_log or time.time() - _last_log_time > LOG_INTERVAL:
        print(msg)
        _last_log, _last_log_time = msg, time.time()


def body_offset(cfg):
    """名牌中心到人物身体中心的水平距离（右为正）。"""
    if BODY_OFFSET_X is not None:
        return BODY_OFFSET_X
    return cfg.get("body_offset_x", 0)


def grab_body():
    """记下人物身体中心在名牌中心右边多少像素，之后判断怪在前在后时以身体为准。"""
    import pyautogui

    _, cfg = _load()
    print("鼠标移到人物【身体正中间】按 F8")
    keyboard.wait("f8")
    bx, _ = pyautogui.position()
    tag = _name_tag_xy()
    if tag is None:
        sys.exit("没认到名牌，请重试")
    x = tag[0]
    cfg["body_offset_x"] = bx - x
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    print(f"人物身体在名牌中心{'右' if bx >= x else '左'}边 {abs(bx - x)}px，已保存")


def grab_mob():
    import pyautogui

    os.makedirs(MOB_DIR, exist_ok=True)
    print("鼠标移到怪的【左上角】按 F8（只框怪的身体，别带名牌、特效、绳子，背景越少越好）")
    keyboard.wait("f8")
    x1, y1 = pyautogui.position()
    time.sleep(0.3)
    print("鼠标移到怪的【右下角】按 F8")
    keyboard.wait("f8")
    x2, y2 = pyautogui.position()
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if right - left < 10 or bottom - top < 10:
        sys.exit("框太小了，请重新 grabmob")
    n = len([f for f in os.listdir(MOB_DIR) if f.lower().endswith(".png")]) + 1
    path = os.path.join(MOB_DIR, f"mob_{n}.png")
    ImageGrab.grab(bbox=(left, top, right, bottom)).convert("RGB").save(path)
    print(f"已保存 {path}（左右翻转的版本会自动生成）")


def grab2():
    """截第二模板。主名牌认不到时，直接用第二模板中心的 x 当角色位置。"""
    global _template2
    import pyautogui

    _, cfg = _load()
    print("截第二模板（比如名牌下面的勋章、公会名），主名牌认不到时会用它。")
    print("鼠标移到它的【左上角】按 F8")
    keyboard.wait("f8")
    x1, y1 = pyautogui.position()
    time.sleep(0.3)
    print("鼠标移到【右下角】按 F8")
    keyboard.wait("f8")
    x2, y2 = pyautogui.position()
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if right - left < 8 or bottom - top < 6:
        sys.exit("框太小了，请重新 grab2")
    Image.fromarray(_grab_gray((left, top, right, bottom))).save(TEMPLATE2_PATH)
    _template2 = None
    print(f"已保存第二模板 {TEMPLATE2_PATH}（中心 x = {(left + right) // 2}）")


def _run_until(goal_x, cfg, key):
    """方向键 key 已经按住：一直跑，直到离 goal_x（游戏像素）只剩 WALK_LEAD 以内或跑过头。
    不松开方向键，方便接着起跳。成功返回 True。"""
    sign = 1 if key == "right" else -1
    t0 = time.time()
    last_x, last_progress, jumps = None, time.time(), 0
    while time.time() - t0 < WALK_TIMEOUT and not _interrupted():
        xy = find_map_xy(cfg)
        if xy is None:
            return False
        if (goal_x - xy[0] * MAP_SCALE) * sign <= WALK_LEAD:
            return True
        if last_x is None or abs(xy[0] - last_x) >= 0.5:
            last_x, last_progress = xy[0], time.time()
        elif time.time() - last_progress > STUCK_JUMP_AFTER and jumps < 3:
            _hold(JUMP_KEY, 0.08)                     # 被地面突起挡住走不动：边跑边跳上去
            jumps += 1
            last_progress = time.time()
        time.sleep(0.02)
    return False


def _walk_to(goal_x, cfg):
    """连贯地走到 goal_x（游戏像素）附近：方向键一直按住，快到了才松开；跑过头再小步修正。成功返回 True。"""
    for attempt in range(4):
        if _interrupted():
            return False
        xy = find_map_xy(cfg)
        if xy is None:
            print("走路：小地图上没找到黄点")
            return False
        dx = goal_x - xy[0] * MAP_SCALE
        if abs(dx) <= LADDER_TOL:
            return True
        key = "right" if dx > 0 else "left"
        if attempt == 0 and abs(dx) > WALK_LEAD * 2:
            _key_down(key)                            # 第一次：一口气跑过去
            try:
                _run_until(goal_x, cfg, key)
            finally:
                _key_up(key)
        else:                                         # 剩一点点：小步修正
            _hold(key, max(MIN_HOLD, abs(dx) / PX_PER_SEC))
        time.sleep(0.05)
    xy = find_map_xy(cfg)
    return xy is not None and abs(goal_x - xy[0] * MAP_SCALE) <= LADDER_TOL * 2


_moves = set()      # 爬梯子流程里按住的键（↑、←、→），方便连贯地换键、出错时全部松开


def _press(key):
    if key not in _moves:
        _key_down(key)
        _moves.add(key)


def _release(key):
    if key in _moves:
        _key_up(key)
        _moves.discard(key)


def _release_moves():
    pickup_off()
    for key in list(_moves):
        _release(key)


def _steer(key):
    """换方向：先按下新方向再松开反方向，中间不断档。"""
    _press(key)
    _release("left" if key == "right" else "right")


def _climb_hold(cfg, start_y, run_key, run_time, top_y=None, next_x=None):
    """↑ 和方向键都已经按着（边跑边按着 ↑）：起跳，再按方向键冲 run_time 秒后松开方向键，
    ↑ 一直按着抓梯子往上爬。到上一层（top_y）时返回 (上升高度, True)，此时 ↑ 还按着，
    方便下一步直接接着走；没爬到顶返回 (上升高度, False)，↑ 已松开。"""
    _hold(JUMP_KEY, 0.08)                            # 起跳，碰到梯子就抓住
    time.sleep(max(0.0, run_time - 0.08))
    _release(run_key)
    t0 = last_move = time.time()
    best_y = start_y
    while time.time() - t0 < CLIMB_TIMEOUT and not _interrupted():
        time.sleep(0.05)
        xy = find_map_xy(cfg)
        if xy is None:
            continue
        if (next_x is not None and top_y is not None and xy[1] <= top_y + PRESS_NEXT_AT
                and not ({"left", "right"} & _moves)):
            # 快到顶了：提前按下去下一个目标的方向键（在绳子上按方向键不会掉下来），一到顶就直接走
            _press("right" if next_x > xy[0] * MAP_SCALE else "left")
        if top_y is not None and xy[1] <= top_y + 0.5:
            if not ({"left", "right"} & _moves):
                time.sleep(0.1)                       # 没有下一个目标：多按 0.1 秒确保站上平台
            return start_y - xy[1], True
        if xy[1] < best_y - 0.5:                     # 小地图 y 变小 = 往上爬了
            best_y, last_move = xy[1], time.time()
        elif best_y >= start_y - 0.5:
            if time.time() - t0 > 1.0:                # 起跳 1 秒还没往上：没抓到梯子
                break
        elif time.time() - last_move > 0.35:          # 爬过一段后不动了 = 到顶上了
            break
    _release("up")
    time.sleep(0.15)                                  # 落地/站稳后再看最终高度（跳起来的高度不算）
    xy = find_map_xy(cfg)
    return start_y - (xy[1] if xy is not None else start_y), False


def _step_up(lx, ly, cfg):
    """梯子在台阶上：朝梯子跑，被台阶挡住就跳，直到站上台阶（y 到梯子记录点那么高），再走到梯子底下。成功返回 True。"""
    xy = find_map_xy(cfg)
    if xy is None:
        return False
    key = "right" if lx > xy[0] * MAP_SCALE else "left"
    print(f"爬梯子：梯子在台阶上（梯子底下 y={ly:.1f}，现在 y={xy[1]:.1f}），先跳上台阶")
    _release_moves()
    _press(key)
    t0 = last_progress = time.time()
    last_x, jumps, on_step = xy[0], 0, False
    try:
        while time.time() - t0 < STEP_TIMEOUT and not _interrupted():
            time.sleep(0.02)
            xy = find_map_xy(cfg)
            if xy is None:
                continue
            if xy[1] <= ly + STEP_TOL:
                on_step = True                       # 站上台阶了
                break
            near = (lx - xy[0] * MAP_SCALE) * (1 if key == "right" else -1) <= LADDER_TOL
            if abs(xy[0] - last_x) >= 0.5 and not near:
                last_x, last_progress = xy[0], time.time()
            elif time.time() - last_progress > STEP_STUCK and jumps < 6:
                _hold(JUMP_KEY, 0.08)                 # 被台阶挡住 / 到梯子底下了还没上去：跳
                jumps += 1
                last_progress = time.time()
                time.sleep(0.25)                      # 等落地再看
    finally:
        _release(key)
    if not on_step:
        print(f"爬梯子：没跳上台阶（y={xy[1] if xy else '?'}）")
        return False
    time.sleep(0.1)
    return _walk_to(lx, cfg)                          # 台阶上走到梯子正下方


def climb_ladder(lx, cfg, ly=None, top_y=None, next_x=None):
    """爬 x = lx（游戏像素）的梯子：↑ 和方向键一起按着朝梯子跑，离梯子 JUMP_AHEAD 时不停下直接起跳抓梯子。
    离得太近就先退到起跳点。没抓到就再试。成功返回 True（↑ 可能还按着，交给下一步接着走）。
    ly = 这个梯子底下那层的小地图 y：爬完后要比它高出 CLIMB_MIN_RISE 才算爬上去。"""
    def above(y):
        return ly is not None and y <= ly - CLIMB_MIN_RISE

    step = False                                      # 梯子在台阶上（比起点高出 STEP_RISE）
    for attempt in range(1, CLIMB_RETRIES + 1):
        if _interrupted():
            return False
        xy = find_map_xy(cfg)
        if xy is None:
            return False
        if above(xy[1]):
            return True                               # 已经在上面了（上一次其实爬上去了）
        if ly is not None and xy[1] - ly >= STEP_RISE and not above(xy[1]):
            step = True
            if not _step_up(lx, ly, cfg):
                _release_moves()
                continue
            xy = find_map_xy(cfg)
            if xy is None:
                return False
        if step:                                      # 在台阶上、梯子底下：原地 ↑ + 跳 抓梯子
            _release_moves()
            if abs(lx - xy[0] * MAP_SCALE) > LADDER_TOL * 2 and not _walk_to(lx, cfg):
                return False
            xy = find_map_xy(cfg)
            if xy is None:
                return False
            _press("up")
            climbed, at_top = _climb_hold(cfg, xy[1], "left", 0.08, top_y, next_x)   # 没按方向键，"left" 只是占位（没按着就不会松）
            if not at_top:
                _release("up")
            xy = find_map_xy(cfg)
            ok = xy is not None and above(xy[1])
            print(f"爬梯子（第 {attempt} 次）：在台阶上原地 ↑ + 跳，"
                  f"{'爬上去了' if ok else '没抓到梯子'}（小地图 y={xy[1] if xy else '?'}）")
            if ok:
                return True
            _release_moves()
            time.sleep(0.2)
            continue
        dx = lx - xy[0] * MAP_SCALE
        if abs(dx) < JUMP_AHEAD:                      # 太近了：退到起跳点（站正下方就轮流从两边）
            _release_moves()
            side = (1 if attempt % 2 else -1) if abs(dx) <= LADDER_TOL else (1 if dx > 0 else -1)
            if not _walk_to(lx - side * (JUMP_AHEAD + WALK_LEAD), cfg):
                return False
            xy = find_map_xy(cfg)
            if xy is None:
                return False
            dx = lx - xy[0] * MAP_SCALE
        run_key = "right" if dx > 0 else "left"
        _steer(run_key)                               # ↑ + 方向键一起按着跑，到起跳距离直接跳
        if not _pickup_held:                          # 在捡东西（按着 D）时先别按 ↑，到起跳点再按
            _press("up")
        climbed, at_top = 0.0, False
        if _run_until(lx - (1 if dx > 0 else -1) * JUMP_AHEAD, cfg, run_key):
            pickup_off()                              # 要起跳抓梯子了：松开 D，按住 ↑
            _press("up")
            xy = find_map_xy(cfg)
            if xy is not None:
                # 起跳后方向键按多久：按起跳那一刻离绳子的实际距离算，多冲 15%，保证在空中经过绳子
                dist = abs(lx - xy[0] * MAP_SCALE)
                climbed, at_top = _climb_hold(cfg, xy[1], run_key, dist / PX_PER_SEC * 1.15, top_y, next_x)
        if not at_top:
            _release(run_key)
            _release("up")
        xy = find_map_xy(cfg)
        ok = xy is not None and (above(xy[1]) if ly is not None else climbed >= CLIMB_MIN_RISE)
        print(f"爬梯子（第 {attempt} 次）：从{'左' if dx > 0 else '右'}边边跑边跳，"
              f"{'爬上去了' if ok else '没抓到梯子'}（小地图 y={xy[1] if xy else '?'}）")
        if ok:
            return True
        _release_moves()
        time.sleep(0.2)
    return False


def _known_levels(cfg):
    """所有已知的层：[(层高度 y, 名字)]。"""
    levels = [(cfg["map_target_y"], "守位层")]
    levels += [(ly, f"第 {i} 个梯子那层") for i, (_, ly) in enumerate(cfg.get("ladders", []), 1)]
    levels += [(ly, "最下面一层") for _, ly in cfg.get("bottom_ladders", [])]
    if cfg.get("portal"):
        levels.append((cfg["portal"][1], "portal 那层"))
    if cfg.get("portal_rope"):
        levels.append((cfg["portal_rope"][1], "portal 传送到的那层"))
    return levels


def level_of(y, cfg):
    """y 属于哪层：返回那层的高度（守位层或梯子底下记录的 y），认不出返回 None。"""
    best = min(_known_levels(cfg), key=lambda lv: abs(lv[0] - y))
    return best[0] if abs(best[0] - y) <= LEVEL_MATCH_MAX else None


def _level_name(y, cfg):
    """根据小地图 y 说出在第几层：守位层 / 第 n 个梯子那层 / 最下面一层。"""
    lv = level_of(y, cfg)
    for ly, name in _known_levels(cfg):
        if lv is not None and ly == lv:
            return name
    return f"未知层（y={y:.1f}）"


def all_ladders(cfg):
    """吃 buff 路线上的梯子 + 最下面一层回去用的梯子。"""
    return (cfg.get("ladders", []) + cfg.get("bottom_ladders", [])
            + ([cfg["portal_rope"]] if cfg.get("portal_rope") else []))


def take_portal(cfg):
    """走到 portal 上按 ↑ 传送。传送后小地图换了层就算成功，返回 True。"""
    px, py = cfg["portal"]
    _release_moves()
    for attempt in range(1, PORTAL_RETRIES + 1):
        if _interrupted():
            return False
        if not _walk_to(px * MAP_SCALE, cfg):
            print(f"进 portal（第 {attempt} 次）：没走到 portal 上")
            continue
        _hold("up", PORTAL_UP_HOLD)                   # 站在 portal 上按 ↑ 传送
        time.sleep(PORTAL_WAIT)
        xy = find_map_xy(cfg)
        ok = xy is not None and abs(xy[1] - py) > LEVEL_TOL
        print(f"进 portal（第 {attempt} 次）：{'传送成功，到了' + _level_name(xy[1], cfg) if ok else '没传送'}"
              f"（小地图 y={xy[1] if xy else '?'}）")
        if ok:
            return True
    return False


def _ensure_guard_y(cfg):
    """老配置没有守位层高度：当作现在站的就是守位层，记下来。"""
    if "map_target_y" not in cfg:
        xy = find_map_xy(cfg)
        if xy is not None:
            cfg["map_target_y"] = xy[1]
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(cfg, f)
            print(f"记下守位层高度：小地图 y={xy[1]:.1f}（以后可用 python keep_x.py map 重新设置）")
    return "map_target_y" in cfg


def below_guard(cfg):
    """在守位层下面返回当前 y，否则（在守位层/认不到）返回 None。"""
    if not _map_ready(cfg) or not _ensure_guard_y(cfg):
        return None
    xy = find_map_xy(cfg)
    if xy is None or xy[1] <= cfg["map_target_y"] + LEVEL_TOL or level_of(xy[1], cfg) == cfg["map_target_y"]:
        return None
    return xy[1]


def climb_to_guard(cfg, after_first=None, target_y=None):
    """从下面的层按梯子一层层爬回守位层（或 target_y 那层）。每次看自己在哪层，用那层的梯子。成功返回 True。
    after_first：爬上吃 buff 的第一个梯子之后调用（开始捡东西）。"""
    ladders = all_ladders(cfg)
    goal_y = cfg["map_target_y"] if target_y is None else target_y
    buff_ladder = cfg.get("ladders", [None])[0]
    for _ in range(len(ladders) + 3):
        if _interrupted():
            return False
        xy = find_map_xy(cfg)
        if xy is None:
            print("爬回去：小地图上没找到黄点")
            return False
        lv = level_of(xy[1], cfg)
        if lv == goal_y or xy[1] < goal_y:
            return True
        portal = cfg.get("portal")
        if portal and lv is not None and lv == portal[1]:   # 在 portal 那层：坐 portal 上去
            print(f"爬回去：在{_level_name(xy[1], cfg)}，去 portal x={portal[0]:.1f}")
            if not take_portal(cfg):
                print("爬回去：portal 没传送成功")
                return False
            continue
        here = [(lx, ly) for lx, ly in ladders if lv is not None and ly == lv]
        if "up" in _moves and not here:
            _release_moves()                          # 不知道在哪层：先松开，交给下面的提示
        if not here:
            print(f"爬回去：在{_level_name(xy[1], cfg)}，这层没记录梯子（python keep_x.py ladder / bottom）")
            return False
        lx, ly = here[0]
        # 这个梯子通到的上一层：比它高出一截的已知层里最近的那个（别的梯子那层或守位层）
        uppers = [y for y in [cfg["map_target_y"]] + [b for _, b in ladders] if y <= ly - CLIMB_MIN_RISE]
        top_y = max(uppers) if uppers else None
        # 爬上去以后要去哪：上一层是守位层就去守位点，否则去那层的梯子
        next_x = None
        if top_y is not None:
            if abs(top_y - goal_y) <= LEVEL_TOL and target_y is not None:
                next_x = None                         # 只爬到某一层（比如吃 buff 那层），到了就停
            elif abs(top_y - cfg["map_target_y"]) <= LEVEL_TOL:
                next_x = None if crosses_gap(lx * MAP_SCALE, target_pos(cfg), cfg["map_target_y"]) else target_pos(cfg)
            else:
                nxt = [bx for bx, by in ladders if abs(by - top_y) <= LEVEL_TOL]
                next_x = nxt[0] * MAP_SCALE if nxt else None
        print(f"爬回去：在{_level_name(xy[1], cfg)}，去梯子 x={lx:.1f}")
        if not climb_ladder(lx * MAP_SCALE, cfg, ly, top_y, next_x):
            print("爬回去：这个梯子没爬上去")
            return False
        if after_first is not None and [lx, ly] == buff_ladder:   # 爬上吃 buff 的第一个梯子了：开始捡东西
            after_first()
            after_first = None
    return False


def drop_to(level_y, cfg):
    """↓+跳跃键 一层层往下跳，直到到达 level_y 那层（或者已经在那层/更下面）。"""
    for _ in range(DROP_COUNT + 2):
        if _interrupted():
            return False
        xy = find_map_xy(cfg)
        if xy is None:
            return False
        if xy[1] >= level_y - LEVEL_TOL:
            return True
        print(f"往下跳：现在在{_level_name(xy[1], cfg)}")
        if DROP_SIDE_KEY:
            kbd.keyDown(DROP_SIDE_KEY)                # 下跳时同时按着 ←
        try:
            kbd.keyDown("down")
            time.sleep(0.05)
            _hold(JUMP_KEY, 0.05)
            time.sleep(0.05)
            kbd.keyUp("down")
            time.sleep(DROP_WAIT)                     # 落地前 ← 一直按着
        finally:
            if DROP_SIDE_KEY:
                kbd.keyUp(DROP_SIDE_KEY)
    xy = find_map_xy(cfg)
    return xy is not None and xy[1] >= level_y - LEVEL_TOL


def wait_for_buff(cfg):
    """在吃花的位置等 buff：看右上角花花图标，黄色秒数一消失（吃到了）就马上走；
    没截花花图标就固定等 BUFF_WAIT 秒。"""
    if not (os.path.exists(BUFF_PATH) and "buff_box" in cfg):
        print(f"吃 buff：到吃 buff 的位置了，等 {BUFF_WAIT} 秒")
        time.sleep(BUFF_WAIT)
        return
    t0 = time.time()
    color_since = None
    print("吃 buff：到吃 buff 的位置了，等花花图标恢复")
    while time.time() - t0 < BUFF_WAIT_MAX and not _interrupted():
        state, info = buff_state(cfg)
        if state == "color":
            color_since = color_since or time.time()
            if time.time() - color_since >= BUFF_CONFIRM:   # 连续正常这么久，才不是闪烁
                print(f"吃 buff：吃到了（{time.time() - t0:.1f} 秒，{info}）")
                return
        else:
            color_since = None                        # 又出现黄色秒数 / 图标闪没了：还没吃到
        time.sleep(0.1)
    print(f"吃 buff：等了 {BUFF_WAIT_MAX} 秒花花还没恢复，先回去")


def buff_run():
    """吃花：在上面就往下跳到第一个梯子那层，走到梯子旁吃 buff；然后从下面一层层爬回守位层。"""
    _, cfg = _load()
    ladders = cfg.get("ladders", [])
    if not _map_ready(cfg) or not ladders or not _ensure_guard_y(cfg):
        print("吃 buff：还没设置小地图（map）或梯子（ladder），跳过")
        return
    was_holding = _holding
    bx, by = ladders[0]                               # 队友在第一个梯子那层、梯子旁边
    print(f"[{time.strftime('%H:%M:%S')}] 吃 buff：松开 Ctrl，下去第 1 个梯子那层")
    release_hold_key()
    time.sleep(PERIODIC_BEFORE)
    back = False
    try:
        xy = find_map_xy(cfg)
        lv = level_of(xy[1], cfg) if xy is not None else None
        if lv is not None and lv > by + LEVEL_TOL:        # 在吃 buff 那层下面（掉到最下面一层了）：先爬上去
            print("吃 buff：在最下面一层，先爬到吃 buff 那层")
            climb_to_guard(cfg, target_y=by)
            _release_moves()
        spot = cfg.get("buff_spot")                   # 设置过吃 buff 的点位就去那里，否则在第一个梯子旁边
        if not drop_to(spot[1] if spot else by, cfg):
            print("吃 buff：没跳到吃花那层，先回守位")
        elif spot:
            print(f"吃 buff：去吃 buff 的点位 x={spot[0]:.1f}")
            if _walk_to(spot[0] * MAP_SCALE, cfg):
                wait_for_buff(cfg)
        else:
            # 在梯子旁边的起跳点等 buff（从哪边过来就停在哪边），吃完直接冲过去起跳爬梯子，不用再退
            xy = find_map_xy(cfg)
            side = 1 if xy is None or bx * MAP_SCALE >= xy[0] * MAP_SCALE else -1
            if _walk_to(bx * MAP_SCALE - side * (JUMP_AHEAD + WALK_LEAD), cfg):
                wait_for_buff(cfg)
        def start_pickup():
            # 爬上第一个梯子了：去第二个梯子的方向键已经按着。等角色真的离开绳子、开始横着走
            # （x 开始变），再松开 ↑（按着 ↑ 时 D 捡不了），然后按住 D
            start = find_map_xy(cfg)
            t0 = time.time()
            while start is not None and time.time() - t0 < 1.0 and not _interrupted():
                xy = find_map_xy(cfg)
                if xy is not None and abs(xy[0] - start[0]) >= 0.3:
                    break
                time.sleep(0.02)
            _release("up")
            pickup_on()
            print("捡东西：按住方向键 + D，去第二个梯子")
        back = climb_to_guard(cfg, after_first=start_pickup)
        if back:
            # 刚爬上守位层（↑ 可能还按着）：先按下朝守位点的方向键再松开 ↑，一口气跑回去
            xy = find_map_xy(cfg)
            goal = target_pos(cfg)
            if xy is not None and abs(goal - xy[0] * MAP_SCALE) > LADDER_TOL:
                key = "right" if goal > xy[0] * MAP_SCALE else "left"
                _steer(key)
                _release("up")
                _run_until(goal, cfg, key)
        _release_moves()
        if back:
            for _ in range(5):                        # 小步修正到守位点
                if _interrupted() or _align(True):
                    break
        else:
            print("吃 buff：没爬回守位层，交给守位循环继续往上爬")
    finally:
        _release_moves()
    if was_holding and not _interrupted():
        press_hold_key()
    print("吃 buff：完成")


_buff_tpl = None


def _yellow_digits(rgb):
    """图标左下角（数字位置）的黄色像素数。最后一分钟会出现黄色秒数（比如 50），之前是白色分钟数。
    秒数的黄色几乎不含蓝色（B < 45）；花花叶子的金色 B 在 68 以上，不会被算进来。"""
    h, w = rgb.shape[:2]
    corner = rgb[int(h * 0.55):, :int(w * 0.65)].astype(np.int16)
    r, g, b = corner[..., 0], corner[..., 1], corner[..., 2]
    return int(((r > 165) & (g > 130) & (b < 45) & (r - b > 130)).sum())


def buff_state(cfg):
    """看右上角花花图标。返回 (状态, 说明)，状态是 "color"（还没倒计时）/ "gray"（出现黄色秒数、
    开始倒数）/ None（没找到）。图标位置会随别的 buff 增减左右挪，所以在截图位置左右一大片里找；
    变灰后下半部分会变，所以只用图标上面 40% 来找位置。"""
    global _buff_tpl
    if _buff_tpl is None:
        _buff_tpl = np.array(Image.open(BUFF_PATH).convert("RGB"))
    l, t, r, b = cfg["buff_box"]
    screen_w, screen_h = _screen_size()
    area = (max(0, l - 400), max(0, t - 15), min(screen_w, r + 100), min(screen_h, b + 15))
    region = np.array(ImageGrab.grab(bbox=area).convert("RGB"))
    th, tw = _buff_tpl.shape[:2]
    if region.shape[0] < th or region.shape[1] < tw:
        return None, "搜索区域太小"
    top_part = cv2.cvtColor(_buff_tpl[:max(6, th * 2 // 5)], cv2.COLOR_RGB2GRAY)
    res = cv2.matchTemplate(cv2.cvtColor(region, cv2.COLOR_RGB2GRAY), top_part, cv2.TM_CCOEFF_NORMED)
    res = res[:region.shape[0] - th + 1]          # 保证下面能截出完整图标
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    if score < BUFF_MATCH:
        return None, f"没找到花花图标（相似度 {score:.2f}）"
    digits = _yellow_digits(region[y:y + th, x:x + tw])
    state = "gray" if digits >= BUFF_DIGIT_MIN else "color"
    return state, f"花花相似度 {score:.2f}，黄色秒数像素 {digits}"


class BuffTimer:
    """决定什么时候下去吃 buff：花花变灰后过 (BUFF_COUNTDOWN - BUFF_GO_AT) 秒；
    没截花花图标时按 BUFF_INTERVAL 定时。"""

    def __init__(self, cfg):
        self.use_icon = os.path.exists(BUFF_PATH) and "buff_box" in cfg
        self.next_check = 0.0
        self.color_since = None
        self.gray_since = None
        self.last_run = 0.0
        self.next_timed = time.time() + (BUFF_INTERVAL or 0)
        if self.use_icon:
            print(f"吃 buff：看花花图标，变灰后 {BUFF_COUNTDOWN - BUFF_GO_AT} 秒（剩 {BUFF_GO_AT} 秒）下去")
        elif BUFF_INTERVAL:
            print(f"吃 buff：没截花花图标（python keep_x.py buff），先按每 {BUFF_INTERVAL} 秒一次")

    def due(self, cfg):
        now = time.time()
        if not self.use_icon:
            return bool(BUFF_INTERVAL) and now >= self.next_timed
        if now < self.next_check:
            return False
        self.next_check = now + BUFF_CHECK_EVERY
        state, info = buff_state(cfg)
        if state == "color":
            # 快结束时会闪烁：只有连续正常超过 BUFF_CONFIRM 秒，才当成 buff 恢复、取消倒计时
            self.color_since = self.color_since or now
            if self.gray_since is not None and now - self.color_since >= BUFF_CONFIRM:
                print(f"吃 buff：花花恢复彩色（{info}）")
                self.gray_since = None
            return False
        self.color_since = None
        if state == "gray":
            if self.gray_since is None:
                self.gray_since = now
                print(f"[{time.strftime('%H:%M:%S')}] 花花变灰了（{info}），"
                      f"{BUFF_COUNTDOWN - BUFF_GO_AT} 秒后下去吃 buff")
            return now - self.gray_since >= BUFF_COUNTDOWN - BUFF_GO_AT
        # 图标找不到：可能 buff 已经没了（也可能被挡住），离上次下去超过 30 秒就去补
        if now - self.last_run > 30:
            print(f"吃 buff：{info}，可能 buff 已经没了，现在下去")
            return True
        return False

    def done(self):
        self.gray_since = None
        self.last_run = time.time()
        self.next_timed = self.last_run + (BUFF_INTERVAL or 0)


def grab_buff():
    """截右上角花花 buff 图标（要在刚吃完 buff、图标全彩色的时候截）。"""
    import pyautogui

    cfg = _read_cfg()
    print("在刚吃完 buff、花花图标还是全彩色的时候截。鼠标移到图标【左上角】按 F8")
    keyboard.wait("f8")
    x1, y1 = pyautogui.position()
    time.sleep(0.3)
    print("鼠标移到图标【右下角】按 F8（只框图标，别带下面的数字也行）")
    keyboard.wait("f8")
    x2, y2 = pyautogui.position()
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if right - left < 8 or bottom - top < 8:
        sys.exit("框太小了，请重新 buff")
    ImageGrab.grab(bbox=(left, top, right, bottom)).convert("RGB").save(BUFF_PATH)
    cfg["buff_box"] = [left, top, right, bottom]
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    print(f"已保存花花图标 {BUFF_PATH}")


def grab_buff_spot():
    """设置吃 buff 的点位：站到吃 buff 的位置按 F8。按 F10 清除点位（改回在第一个梯子旁边吃）。"""
    _, cfg = _load()
    if not _map_ready(cfg):
        sys.exit("先运行 python keep_x.py map 设置小地图")
    print("站到吃 buff 的位置按 F8；想清除点位（改回在第一个梯子旁边吃）按 F10")
    while True:
        key = keyboard.read_key()
        if key == "f10":
            cfg.pop("buff_spot", None)
            print("已清除吃 buff 点位，改回在第一个梯子旁边吃")
            break
        if key != "f8":
            continue
        xy = find_map_xy(cfg)
        if xy is None:
            print("  小地图上没找到黄点，再试一次")
            time.sleep(0.3)
            continue
        cfg["buff_spot"] = [round(xy[0], 1), round(xy[1], 1)]
        print(f"已保存吃 buff 点位：小地图 ({xy[0]:.1f}, {xy[1]:.1f})，在{_level_name(xy[1], cfg)}")
        break
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)


def grab_bottom():
    """记录最下面一层回去用的梯子：站到最下面一层的梯子底下按 F8（可多个，比如不同的层），F10 结束。"""
    _, cfg = _load()
    if not _map_ready(cfg):
        sys.exit("先运行 python keep_x.py map 设置小地图")
    ladders = []
    print("站到【最下面一层往上爬的梯子】正下方按 F8；记完按 F10")
    while True:
        key = keyboard.read_key()
        if key == "f10":
            break
        if key != "f8":
            continue
        xy = find_map_xy(cfg)
        if xy is None:
            print("  小地图上没找到黄点，再试一次")
        else:
            ladders.append([round(xy[0], 1), round(xy[1], 1)])
            print(f"  记下梯子：小地图 ({xy[0]:.1f}, {xy[1]:.1f})。还有就继续按 F8，结束按 F10")
        time.sleep(0.3)
    if not ladders:
        sys.exit("没有记录任何梯子")
    cfg["bottom_ladders"] = ladders
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    print(f"已保存最下面一层的梯子：{ladders}")


def grab_gap():
    """python keep_x.py gap：每个缺口站到一边的边上按 F8，再到另一边的边上按 F8；可以记多个，F10 结束（一个都没记 = 清除）。"""
    _, cfg = _load()
    cfg.pop("gap_x", None)                   # 老的只记一个点的记录不要了
    print(f"现在记的缺口：{cfg.get('gaps') or cfg.get('gap') or '没有'}（会全部重记；用小地图时会连这层的 y 一起记）")
    print("站到第 1 个缺口【一边的边上】按 F8；全部记完按 F10（一个都不记直接按 F10 = 清除缺口）")
    gaps, edges, ys = [], [], []
    while True:
        key = keyboard.read_key()
        if key == "f10":
            if edges:
                print(f"  第 {len(gaps) + 1} 个缺口只记了一边，不要了")
            break
        if key != "f8":
            continue
        x, info = find_pos()
        if x is None:
            print(f"  {info}，再试一次")
            time.sleep(0.3)
            continue
        edges.append(int(x))
        if _map_ready(cfg) and _pos_y is not None:
            ys.append(_pos_y)
        if len(edges) == 1:
            print(f"  第 {len(gaps) + 1} 个缺口一边的边 x={int(x)}。现在跳到【另一边的边上】按 F8")
            time.sleep(0.3)
            continue
        if abs(edges[0] - edges[1]) < 5:
            print(f"  两边只差 {abs(edges[0] - edges[1])}px，像是同一边，重新记：先站一边的边上按 F8")
            edges, ys = [], []
            time.sleep(0.3)
            continue
        gy = round(min(ys), 1) if ys else None   # 两边 y 取高的那边（小地图 y 小 = 高；跳起来按的不会更低）
        gaps.append(sorted(edges) + ([gy] if gy is not None else []))
        edges, ys = [], []
        where = f"，小地图 y={gy}" if gy is not None else ""
        print(f"  第 {len(gaps)} 个缺口：{gaps[-1][0]}～{gaps[-1][1]}{where}。下一个缺口站到一边的边上按 F8，记完按 F10")
        time.sleep(0.3)
    cfg.pop("gap", None)
    if gaps:
        cfg["gaps"] = sorted(gaps)
        print(f"已记下 {len(gaps)} 个缺口 [左, 右, 小地图 y]：{cfg['gaps']}（守位点 {target_pos(cfg)}）")
    else:
        cfg.pop("gaps", None)
        print("已清除缺口")
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)


def grab_portal():
    """记录 portal：站到 portal 上按 F8；然后自己传送上去，走到要爬回守位层的绳子正下方再按 F8。F10 结束/清除。"""
    _, cfg = _load()
    if not _map_ready(cfg):
        sys.exit("先运行 python keep_x.py map 设置小地图")
    print("站到【portal】上按 F8（按 F10 = 清除 portal 记录）")
    step = 0
    while True:
        key = keyboard.read_key()
        if key == "f10":
            if step == 0:
                cfg.pop("portal", None)
                cfg.pop("portal_rope", None)
                print("已清除 portal 记录")
            else:
                cfg.pop("portal_rope", None)
                print("没记绳子：传送上去后不爬绳子")
            break
        if key != "f8":
            continue
        xy = find_map_xy(cfg)
        if xy is None:
            print("  小地图上没找到黄点，再试一次")
            time.sleep(0.3)
            continue
        point = [round(xy[0], 1), round(xy[1], 1)]
        if step == 0:
            cfg["portal"] = point
            print(f"  portal：小地图 ({xy[0]:.1f}, {xy[1]:.1f})。现在按 ↑ 传送上去，"
                  "走到要爬的绳子正下方按 F8（不用爬绳子就按 F10）")
            step = 1
            time.sleep(0.3)
            continue
        cfg["portal_rope"] = point
        print(f"  绳子：小地图 ({xy[0]:.1f}, {xy[1]:.1f})")
        break
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    print(f"已保存：portal={cfg.get('portal')}，绳子={cfg.get('portal_rope')}")


def grab_ladder():
    """依次站到每个梯子底下按 F8 记录（按爬的先后顺序），F10 结束。"""
    _, cfg = _load()
    if not _map_ready(cfg):
        sys.exit("先运行 python keep_x.py map 设置小地图")
    ladders = []
    print("站到【第一个要爬的梯子】正下方按 F8；全部记完按 F10")
    while True:
        key = keyboard.read_key()
        if key == "f10":
            break
        if key != "f8":
            continue
        xy = find_map_xy(cfg)
        if xy is None:
            print("  小地图上没找到黄点，再试一次")
        else:
            ladders.append([round(xy[0], 1), round(xy[1], 1)])
            print(f"  第 {len(ladders)} 个梯子：小地图 ({xy[0]:.1f}, {xy[1]:.1f})。下一个梯子按 F8，结束按 F10")
        time.sleep(0.3)                               # 防止一次按键被读两次
    if not ladders:
        sys.exit("没有记录任何梯子")
    cfg["ladders"] = ladders
    # 梯子重记了，之前跟梯子路线有关的记录一起清掉，免得用到旧的
    cleared = [name for key, name in (("bottom_ladders", "最下面一层的梯子"), ("buff_spot", "吃 buff 的点位"))
               if cfg.pop(key, None) is not None]
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    print(f"已保存 {len(ladders)} 个梯子：{ladders}")
    if cleared:
        print(f"已清除之前的记录：{'、'.join(cleared)}。需要的话重新运行 python keep_x.py bottom / buffspot")


def grab():
    import pyautogui

    print("站到目标位置，鼠标移到名牌【左上角】按 F8")
    keyboard.wait("f8")
    x1, y1 = pyautogui.position()
    print(f"  左上角 ({x1}, {y1})")
    time.sleep(0.3)
    print("鼠标移到名牌【右下角】按 F8")
    keyboard.wait("f8")
    x2, y2 = pyautogui.position()
    print(f"  右下角 ({x2}, {y2})")

    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    if right - left < 8 or bottom - top < 6:
        sys.exit("框太小了，请重新 grab")

    Image.fromarray(_grab_gray((left, top, right, bottom))).save(TEMPLATE_PATH)
    cfg = _read_cfg()                 # 保留小地图设置；名牌换了，人物身体差距要重新 body
    cfg.pop("body_offset_x", None)
    cfg.update({"target_x": (left + right) // 2, "target_y": (top + bottom) // 2})
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    print(f"已保存模板 {TEMPLATE_PATH}")
    print(f"目标 X = {cfg['target_x']}（Y = {cfg['target_y']}）")


def test():
    _, cfg = _load()
    print("只识别不按键，Ctrl+C 退出")
    try:
        while True:
            x, info = find_pos()
            if x is None:
                print(f"\r{info}                         ", end="", flush=True)
            else:
                dx = x - target_pos(cfg)
                print(f"\r位置={x:<5} 偏差={dx:+5d} {info}   ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def press_periodic_key():
    """松开 Ctrl，按一下 PERIODIC_KEY（按下再松开），再按回 Ctrl。避免变成 Ctrl+E。"""
    was_holding = _holding
    release_hold_key()
    time.sleep(PERIODIC_BEFORE)
    _hold(PERIODIC_KEY, 0.1)
    print(f"[{time.strftime('%H:%M:%S')}] 松开 Ctrl，按了 {PERIODIC_KEY.upper()}")
    time.sleep(PERIODIC_AFTER)
    if was_holding and not _interrupted():
        press_hold_key()


# ---------- 大招模式：你先按一次大招，之后每隔 SPAWN_INTERVAL 秒帮你按一次 ----------
_spawn_hold = threading.Event()   # 爬梯子、吃 buff、掉下去走回守位点时设上：这时不按大招（节奏照走）
_spawn_self_until = 0.0           # 脚本自己按大招后这段时间里听到的按键是脚本按的，不算你按的
_spawn_nudge = 0.0                # F1 / F2 攒下的、只给下一下用的提前(-)/推后(+)秒数
_spawn_nudge_lock = threading.Lock()
_spawn_interval = SPAWN_INTERVAL   # 现在的间隔，F3 / F4 会改
_spawn_lock_until = 0.0            # 放大招的硬直到什么时候结束（perf_counter），之前人动不了
_spawn_next = None                 # 下一轮预计什么时候按（perf_counter）；还没开始计时 = None
_spawn_round_at = 0.0              # 最近一轮第一下大招是什么时候按下的（perf_counter；脚本按的、你自己按的都算）
_spawn_off = threading.Event()     # 设上 = 定时按大招暂停（别的脚本自己管大招键，比如 spawn_guard 的长按模式）


def _spawn_add_nudge(sec):
    global _spawn_nudge
    with _spawn_nudge_lock:
        _spawn_nudge = round(_spawn_nudge + sec, 3)
        n = _spawn_nudge
    word = "提前" if n < 0 else "推后"
    print(f"[{time.strftime('%H:%M:%S')}] 大招模式：下一下{word} {abs(n):.2f} 秒" if n else
          f"[{time.strftime('%H:%M:%S')}] 大招模式：下一下不调")


def _spawn_add_interval(sec):
    global _spawn_interval
    with _spawn_nudge_lock:
        _spawn_interval = round(max(0.5, _spawn_interval + sec), 3)
        n = _spawn_interval
    print(f"[{time.strftime('%H:%M:%S')}] 大招模式：间隔改成 {n * 1000:.0f} 毫秒（以后每次都用这个）")


def _spawn_casts(down, up):
    """按住大招键从 down 到 up，放出了几下、硬直到什么时候结束：返回 (几下, 硬直结束时间)。
    按下就放第 1 下，之后每 SPAWN_CD 秒放一下。"""
    casts = int(max(0.0, up - down) // SPAWN_CD) + 1
    return casts, down + casts * SPAWN_CD


def _spawn_take_nudge():
    global _spawn_nudge
    with _spawn_nudge_lock:
        n, _spawn_nudge = _spawn_nudge, 0.0
    return n


def _spawn_blocked():
    return _stop_event.is_set() or _pause_event.is_set() or _spawn_hold.is_set() or _spawn_off.is_set()


def _spawn_press():
    """放一轮大招：(下数-1)×SPAWN_CD + SPAWN_HOLD 秒内一直连按大招键，放出 SPAWN_PER_ROUND 下再停。
    游戏里按住不放不会自动再放，所以每 SPAWN_REPEAT 秒松开再按一次（硬直里多按的会被游戏忽略）；
    SPAWN_REPEAT = None 就是一直按住不松。中途暂停 / 要爬梯子 / 停止就提前松开。返回放了几下，没按成返回 0。
    和攻击键是同一个键时拿 _tap_lock，别和连点打架（拿不到 = 正按着，不用再按）。"""
    global _spawn_self_until, _spawn_lock_until, _spawn_round_at
    n = max(1, int(SPAWN_PER_ROUND))
    dur = (n - 1) * SPAWN_CD + SPAWN_HOLD
    shared = SPAWN_KEY == HOLD_KEY
    if shared and not _tap_lock.acquire(blocking=False):
        return 0
    try:
        _spawn_self_until = float("inf")       # 按的过程中听到的都是脚本自己按的
        kbd.keyDown(SPAWN_KEY)
        t0 = time.perf_counter()
        _spawn_round_at = t0
        _spawn_lock_until = t0 + n * SPAWN_CD
        end = t0 + dur
        next_tap = t0 + (SPAWN_REPEAT or dur + 1)
        while time.perf_counter() < end and not _spawn_blocked():
            if time.perf_counter() >= next_tap:   # 松开再按：游戏才会认成又按了一下
                kbd.keyUp(SPAWN_KEY)
                time.sleep(SPAWN_REPEAT_UP)
                kbd.keyDown(SPAWN_KEY)
                next_tap = time.perf_counter() + SPAWN_REPEAT
            time.sleep(0.005)
        kbd.keyUp(SPAWN_KEY)
        casts, _spawn_lock_until = _spawn_casts(t0, time.perf_counter())
    finally:
        # 按键事件传到监听线程会有延迟：松开后再过 SPAWN_SELF_GRACE 秒才把听到的当成你按的
        _spawn_self_until = time.perf_counter() + SPAWN_SELF_GRACE
        if shared:
            _tap_lock.release()
    return min(casts, n)


_spawn_trigger = None   # 别的脚本挂的「提前识别」：有 .active()、.before（到点前多少秒开始认）、.lag（认到后下一轮从认到前多少秒算起）、调用 (到点时间) → True = 认到了马上放


def _spawn_watcher():
    """等你自己按一次 SPAWN_KEY，之后每隔 SPAWN_INTERVAL 秒按一轮（按住放出 SPAWN_PER_ROUND 下再松开）。
    F1 / F2 只调下一下（提前 / 推后），之后从那下接着数；你自己再按一次 = 从那次重新计时。
    暂停 / 爬梯子 / 吃 buff 时那一下不按，节奏照走。"""
    import queue

    presses = queue.Queue()            # 你自己按下大招的时间（perf_counter）
    down = [False]
    user_down = [None]                 # 你自己按下的时间（松开时算放了几下、硬直到什么时候）

    def on_key(e):
        global _spawn_lock_until, _spawn_round_at
        now = time.perf_counter()
        if e.event_type == keyboard.KEY_DOWN:
            if down[0]:
                return                 # 按住不放时的自动重复
            down[0] = True
            if now >= _spawn_self_until:
                user_down[0] = now
                _spawn_round_at = now
                _spawn_lock_until = max(_spawn_lock_until, now + SPAWN_CD)
                presses.put(now)
        else:
            down[0] = False
            if user_down[0] is not None:
                _, _spawn_lock_until = _spawn_casts(user_down[0], now)
                user_down[0] = None

    hook = keyboard.hook_key(SPAWN_KEY, on_key)
    key = SPAWN_KEY.upper()
    stamp = lambda: time.strftime("%H:%M:%S")

    def next_press(timeout):
        try:
            return presses.get(timeout=timeout) if timeout > 0 else presses.get_nowait()
        except queue.Empty:
            return None

    try:
        print(f"大招模式：请自己放一次大招（{key}），之后每 {_spawn_interval * 1000:.0f} 毫秒帮你按")
        t = None
        while t is None and not _stop_event.is_set():
            t = next_press(0.1)
        if t is None:
            return
        _spawn_take_nudge()            # 开始之前按的 F1 / F2 不算
        name = lambda k: k.upper() if k else "-"
        print(f"[{stamp()}] 大招模式：开始，每 {_spawn_interval * 1000:.0f} 毫秒按一次 {key}"
              f"（{name(SPAWN_EARLIER_KEY)}/{name(SPAWN_LATER_KEY)} 下一下提前/推后 {SPAWN_NUDGE} 秒，"
              f"{name(SPAWN_SHORTER_KEY)}/{name(SPAWN_LONGER_KEY)} 间隔减/加 {SPAWN_STEP} 秒）")
        n = max(1, int(SPAWN_PER_ROUND))
        if n > 1:
            print(f"[{stamp()}] 大招模式：每轮按住 {key} {((n - 1) * SPAWN_CD + SPAWN_HOLD) * 1000:.0f} 毫秒，"
                  f"放出 {n} 下再松开")
        last = t                       # 这一轮开始的时间；下一轮 = last + 间隔（+ F1 / F2）
        count = 0
        global _spawn_next
        while not _stop_event.is_set():
            target = last + _spawn_interval + _spawn_nudge
            _spawn_next = target
            trig = _spawn_trigger if _spawn_trigger is not None and _spawn_trigger.active() else None
            lead = trig.before if trig else 0.0
            left = target - time.perf_counter() - lead
            t = next_press(min(left, 0.05) if left > 0.02 else 0)
            if t is not None:          # 你自己按了：从这次重新计时
                last = t
                _spawn_take_nudge()
                print(f"[{stamp()}] 大招模式：你按了 {key}，从这次重新计时")
                continue
            if left > 0.02:
                continue
            nudge = _spawn_take_nudge()
            target = last + _spawn_interval + nudge
            fired = False
            if trig and not _spawn_off.is_set() and not _spawn_blocked():
                fired = trig(target)              # 到点前 lead 秒开始认刷怪，认到了马上放（不等到点）
            fired_at = time.perf_counter()
            while not fired and time.perf_counter() < target:   # 最后 20 毫秒忙等，按得准
                pass
            adj = f"（{'提前' if nudge < 0 else '推后'} {abs(nudge):.2f} 秒）" if nudge else ""
            if _spawn_off.is_set():
                pass                               # 别的脚本在管大招键：不按、不打印
            elif _spawn_blocked():
                why = "暂停中" if _pause_event.is_set() else "爬梯子/吃 buff/掉下去回位中"
                print(f"[{stamp()}] 大招模式：{why}，这一轮不按")
            else:
                casts = _spawn_press()
                if casts:
                    count += 1
                    many = f"，放了 {casts}/{n} 下" if n > 1 else ""
                    print(f"[{stamp()}] 大招模式：第 {count} 轮 {key}{many}{adj}")
            # 从这一轮（调过的 / 认到刷怪放的时间）接着数；认到刷怪时往前挪 lag 秒（认怪有延迟，怪其实刷得更早）
            last = fired_at - getattr(trig, "lag", 0.0) if fired else target
            while last + _spawn_interval <= time.perf_counter():   # 卡住太久错过的那几轮，不补按
                last += _spawn_interval
    finally:
        keyboard.unhook(hook)


def _spawn_busy(need):
    """大招模式下，现在走 need 秒会不会撞上大招：还在大招硬直里（人动不了），或走完之前就要放下一轮。"""
    if not _spawn_mode:
        return False
    now = time.perf_counter()
    if now < _spawn_lock_until:
        return True
    nxt = _spawn_next
    return nxt is not None and now - 0.1 < nxt < now + need + 0.15


def start_spawn_watcher():
    """开大招模式，返回 F1 / F2 热键（watch 退出时 unhook）。"""
    global _no_attack, _spawn_mode
    if not SPAWN_ENABLED or not SPAWN_KEY:
        return []
    _spawn_mode = True
    _no_attack = bool(SPAWN_NO_ATTACK)
    kbd.using_hardware()                    # 先在主线程把键盘输出初始化好
    threading.Thread(target=_spawn_watcher, daemon=True).start()
    hooks = []
    if SPAWN_EARLIER_KEY:
        hooks.append(keyboard.on_press_key(SPAWN_EARLIER_KEY, lambda e: _spawn_add_nudge(-SPAWN_NUDGE), suppress=True))
    if SPAWN_LATER_KEY:
        hooks.append(keyboard.on_press_key(SPAWN_LATER_KEY, lambda e: _spawn_add_nudge(SPAWN_NUDGE), suppress=True))
    if SPAWN_SHORTER_KEY:
        hooks.append(keyboard.on_press_key(SPAWN_SHORTER_KEY, lambda e: _spawn_add_interval(-SPAWN_STEP), suppress=True))
    if SPAWN_LONGER_KEY:
        hooks.append(keyboard.on_press_key(SPAWN_LONGER_KEY, lambda e: _spawn_add_interval(SPAWN_STEP), suppress=True))
    print(f"大招模式：已开启，键 {SPAWN_KEY.upper()}，间隔 {_spawn_interval * 1000:.0f} 毫秒" + ("，不按攻击键" if _no_attack else "") + "，不追怪")
    return hooks


def watch():
    # 用 on_press_key 而不是 wait：按住 Ctrl 时 wait("esc") 不会触发。
    # suppress=True 拦下 Esc，避免和按住的 Ctrl 组成 Ctrl+Esc 弹出开始菜单。
    # F9 同样拦下，避免游戏收到 F9 / Ctrl+F9。
    def toggle_pause(_):
        if _pause_event.is_set():
            _pause_event.clear()
            print("▶ 继续守位")
        else:
            _pause_event.set()
            print("⏸ 已暂停，按 F9 继续")

    buff_on = [BUFF_ENABLED]   # 用列表装，热键回调线程里才能改

    def toggle_buff(_):
        buff_on[0] = not buff_on[0]
        print(f"[{time.strftime('%H:%M:%S')}] 吃 buff：{'已开启' if buff_on[0] else '已关闭'}"
              f"（按 {BUFF_KEY.upper()} 切换）")

    hooks = [keyboard.on_press_key(PAUSE_KEY, toggle_pause, suppress=True)]
    if BUFF_KEY:
        hooks.append(keyboard.on_press_key(BUFF_KEY, toggle_buff, suppress=True))
    if STOP_KEY:
        hooks.append(keyboard.on_press_key(STOP_KEY, lambda e: _stop_event.set(), suppress=True))
    stop_hint = f"按 {STOP_KEY.upper()} 停止" if STOP_KEY else "停止请在终端按 Ctrl+C"
    _, cfg = _load()
    where = "小地图黄点" if _map_ready(cfg) else "名牌"
    print(f"3 秒后开始守位（按{where}定位，目标 = {target_pos(cfg)}），请切到游戏窗口……"
          f"按 {PAUSE_KEY.upper()} 暂停/继续，{stop_hint}")
    time.sleep(3)
    next_periodic = time.time()   # 开始时先按一次，之后每 PERIODIC_INTERVAL 秒一次
    drift_waiting = False                    # drift 到点了，在等回到守位点（只打印一次）
    start_still_watcher()
    buff_timer = BuffTimer(cfg) if buff_on[0] else None
    buff_hint = f"，按 {BUFF_KEY.upper()} 开启" if BUFF_KEY else ""
    if not buff_on[0]:
        print(f"吃 buff：已关闭（BUFF_ENABLED = False{buff_hint}）")
    hooks += start_spawn_watcher()           # 先开大招模式：开了就不开追怪
    start_scanner(cfg)
    start_fall_watcher(cfg)
    recovering = False                       # 掉下去了：爬上来、走回守位点之前不放任何技能
    try:
        while not _stop_event.is_set():
            if _pause_event.is_set():
                release_hold_key()
                time.sleep(0.05)
                continue
            if _fell.is_set() or below_guard(cfg) is not None:   # 掉到下面去了：先爬回守位层
                release_hold_key()
                if not recovering:
                    print(f"[{time.strftime('%H:%M:%S')}] 不在守位层，爬回去（回到守位点之前不放技能）")
                recovering = True
                _spawn_hold.set()                 # 爬梯子、走回守位点时都别放技能（回到守位点才放开）
                _on_route.set()
                _fell.clear()
                try:
                    back = climb_to_guard(cfg)
                finally:
                    _release_moves()              # 爬梯子时按着的 ↑ / 方向键都松开
                    _on_route.clear()
                if not back:
                    time.sleep(1)                 # 爬不上去也别刷屏，等一下再试
                continue
            if recovering:                        # 爬上来了：先走回守位点，期间不攻击、不按 E、不追怪
                release_hold_key()
                if align():
                    recovering = False
                    _spawn_hold.clear()
                    print(f"[{time.strftime('%H:%M:%S')}] 回到守位点，恢复放技能")
                end = time.time() + CHECK_INTERVAL
                while time.time() < end and not _interrupted():
                    time.sleep(0.02)
                continue
            press_hold_key()
            in_place = False     # 这一轮确认在守位范围里（定时右走只在这时走：守位优先）
            if chase_step():     # 守位范围内有怪：追过去打 / 朝它打，这一轮不回守位点
                pass
            else:
                in_place = align()
                if in_place and not CHASE_ENABLED and not _spawn_mode:   # 开了追怪时转身全由 chase_step 管；大招模式不转身
                    face_back()
            if PERIODIC_KEY and time.time() >= next_periodic and not _interrupted():
                press_periodic_key()
                next_periodic = time.time() + PERIODIC_INTERVAL
            if DRIFT_INTERVAL and DRIFT_PX and still_for() >= DRIFT_INTERVAL and not _interrupted():
                # 到点了但偏离了守位点（align 没到位）：先走回去，到位后再走；
                # 不等大招：直接按住方向键，看坐标走够了就松开（drift_walk）
                if not in_place:
                    if not drift_waiting:
                        print(f"[{time.strftime('%H:%M:%S')}] 定时{_DIR_CN[DRIFT_DIR]}走：还没回到守位点，先守位，到位后再走")
                        drift_waiting = True
                else:
                    print(f"[{time.strftime('%H:%M:%S')}] x 已经 {still_for():.0f} 秒没变了")
                    if drift_walk(DRIFT_DIR, DRIFT_PX):
                        drift_waiting = False
                        still_reset()
            if not buff_on[0]:
                buff_timer = None                 # 关了就丢掉计时，重新开启时从头算
            elif not _interrupted():
                if buff_timer is None:
                    buff_timer = BuffTimer(cfg)
                if buff_timer.due(cfg):
                    _spawn_hold.set()             # 吃 buff 来回路上别按攻击键
                    _on_route.set()               # 吃 buff 自己会跳下去，不算掉下去
                    try:
                        buff_run()
                    finally:
                        _on_route.clear()
                        _spawn_hold.clear()
                    buff_timer.done()
            end = time.time() + CHECK_INTERVAL
            while time.time() < end and not _interrupted():
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass                                  # 终端里按 Ctrl+C：正常退出
    finally:
        _stop_event.set()
        release_hold_key()
        _release_moves()                      # 方向键、↑、D 都松开
        for key in ("left", "right", "up", "down", JUMP_KEY, PERIODIC_KEY, DROP_SIDE_KEY, SPAWN_KEY):
            if key:
                try:
                    kbd.keyUp(key)
                except Exception:
                    pass
        kbd.release_all()
        for h in hooks:
            keyboard.unhook(h)
    print("已停止运行")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "watch"
    {"grab": grab, "map": grab_map, "ladder": grab_ladder, "bottom": grab_bottom, "portal": grab_portal, "gap": grab_gap, "buffspot": grab_buff_spot, "buff": grab_buff, "grab2": grab2, "grabmob": grab_mob, "body": grab_body, "test": test, "chasetest": chase_test, "mobview": mob_view, "watch": watch}.get(mode, watch)()
