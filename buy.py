"""
按预先设定的坐标和滚轮距离依次点击。

安装：pip install pyautogui pydirectinput keyboard
用法：
    python maple_fixed_clicker.py pick   # 取坐标模式：把鼠标移到目标上，终端实时显示坐标，Ctrl+C 退出
    python maple_fixed_clicker.py        # 按 ACTIONS 执行
紧急停止：把鼠标甩到屏幕左上角，或按 Esc 键。
"""

import ctypes
import random
import sys
import threading
import time
import pydirectinput
import pyautogui
import keyboard

# Windows 显示缩放不是 100% 时，保证取到的坐标和点击的坐标一致
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()

pyautogui.FAILSAFE = True

# ---------------- 在这里编排动作 ----------------
# ("click", x, y)          单击
# ("double", x, y)         双击
# ("scroll", x, y, 格数)   先把鼠标移到 (x, y)，再滚动；正数向上，负数向下
# ("wait", 秒)             等待（会随机多加 0 ~ WAIT_JITTER 秒）
# ("key", "enter")         按键
ACTIONS = [
    ("click", 500, 278), #蓝狮尾
    ("wait", 0.05),
    ("key", "enter"),
    ("wait", 0.05),
    ("click", 810, 640), #蓝狮尾
    ("wait", 0.5),
    ("key", "escape"),
    ("wait", 0.05),
     ("click", 1150, 950), #蓝狮尾
    ("wait", 0.05),
     ("click", 1150, 930), #蓝狮尾
    ("wait", 0.05),
     ("click", 900, 573), #蓝狮尾
    ("wait", 0.05),
    ("type", "145"),       # 输入数量 100
    ("wait", 0.05),
     ("click", 750, 580), #蓝狮尾
    ("wait", 0.05),
    ("type", "2000"),       # 输入数量 100
    ("wait", 0.05),
    ("click", 780, 790), #蓝狮尾
    ("wait", 1),
    ("click", 880, 790), #蓝狮尾
    ("wait", 0.05),
    ("click", 880, 790), #蓝狮尾
    ("wait", 0.05),
    ("click", 880, 620), #蓝狮尾
    ("wait", 0.05),

    # ("scroll", 780, 684, -1), # 在对话框里向下滚 3 格
    # ("wait", 0.05),
    # ("click", 780, 683), 
    # ("wait", 0.05),
    # ("click", 790, 682), 
    # ("wait", 0.05),
    # ("key", "y"),      # 点击选项
    # ("wait", 0.05),
    # ("key", "y"),      # 点击选项
]

# 每跑完 EXTRA_EVERY 轮，额外执行一次下面的动作（写法同 ACTIONS）
EXTRA_EVERY = 5
EXTRA_ACTIONS = [
    ("click", 1300, 320), #蓝狮尾
    ("wait", 0.05),
     ("click", 1300, 360), #蓝狮尾
    ("wait", 0.05),
    ("click", 820, 640), #蓝狮尾
    ("wait", 20),
    ("click", 500, 320), #蓝狮尾
    ("wait", 0.05),
    ("click", 500, 320), #蓝狮尾
    ("wait", 0.05),
    ("click", 800, 800), #蓝狮尾
    ("wait", 0.05),
]

REPEAT = 1000                   # 整套流程重复几次
ROUND_INTERVAL = 15           # 每轮开始间隔（秒）：每 30 秒跑一轮
MOVE_DURATION = 0.1           # 鼠标移动用时（秒），0 为瞬移
WAIT_JITTER = 0.1             # 每次 wait 额外随机加 0 ~ 0.1 秒，0 为不随机
CLICK_JITTER = 3              # 点击坐标随机偏移 ±4 像素，0 为不随机
# ----------------------------------------------

STOP_KEY = "`"
_stop_event = threading.Event()


def _watch_stop_key():
    """后台线程：监听 Esc，按下后设置停止标志。"""
    keyboard.wait(STOP_KEY)
    _stop_event.set()


def interruptible_sleep(seconds):
    """和 time.sleep 类似，但一旦 Esc 被按下就立刻返回。"""
    end = time.time() + seconds
    while not _stop_event.is_set():
        remaining = end - time.time()
        if remaining <= 0:
            return
        time.sleep(min(0.05, remaining))


def pick():
    print("移动鼠标到目标位置读取坐标，Ctrl+C 退出")
    try:
        while True:
            x, y = pyautogui.position()
            print(f"\rx={x:<5} y={y:<5}", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


HOLD_TIME = 0.05      # 按住多久再松开（秒），没反应就调大到 0.12~0.2
DOUBLE_GAP = 0.12     # 双击两下之间的间隔


def hover(x, y):
    """移到目标后再左右晃 1 像素，让游戏收到"鼠标移动"事件，确认光标在目标上。"""
    x += random.randint(-CLICK_JITTER, CLICK_JITTER)
    y += random.randint(-CLICK_JITTER, CLICK_JITTER)
    pyautogui.moveTo(x, y, duration=MOVE_DURATION)
    pyautogui.moveRel(1, 0)
    time.sleep(0.03)
    pyautogui.moveRel(-1, 0)
    time.sleep(0.05)


def slow_click():
    pyautogui.mouseDown()
    time.sleep(HOLD_TIME)
    pyautogui.mouseUp()


def run_action(a):
    kind = a[0]
    if kind == "click":
        hover(a[1], a[2])
        slow_click()
    elif kind == "double":
        hover(a[1], a[2])
        slow_click()
        time.sleep(DOUBLE_GAP)
        slow_click()
    elif kind == "scroll":
        pyautogui.moveTo(a[1], a[2], duration=MOVE_DURATION)
        for _ in range(abs(a[3])):          # 一格一格滚，游戏里更可靠
            if _stop_event.is_set():
                break
            pyautogui.scroll(120 if a[3] > 0 else -120)
            interruptible_sleep(0.05)
    elif kind == "wait":
        interruptible_sleep(a[1] + random.uniform(0, WAIT_JITTER))
    elif kind == "key":
        pydirectinput.keyDown(a[1])
        time.sleep(HOLD_TIME)
        pydirectinput.keyUp(a[1])
    elif kind == "type":
        for ch in a[1]:                     # 逐个字符按键，游戏里更可靠
            if _stop_event.is_set():
                break
            pydirectinput.keyDown(ch)
            time.sleep(HOLD_TIME)
            pydirectinput.keyUp(ch)
            time.sleep(0.03)
    else:
        raise ValueError(f"未知动作：{a}")
    print("完成", a)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "pick":
        pick()
        return

    threading.Thread(target=_watch_stop_key, daemon=True).start()

    print("3 秒后开始，请切到游戏窗口……（按 Esc 可随时停止）")
    interruptible_sleep(3)
    for i in range(REPEAT):
        if _stop_event.is_set():
            break
        print(f"--- 第 {i + 1} 轮 ---")
        round_start = time.time()
        for a in ACTIONS:
            if _stop_event.is_set():
                break
            run_action(a)
        if EXTRA_ACTIONS and (i + 1) % EXTRA_EVERY == 0:
            print(f"--- 已完成 {i + 1} 轮，执行额外操作 ---")
            for a in EXTRA_ACTIONS:
                if _stop_event.is_set():
                    break
                run_action(a)
        if i < REPEAT - 1:
            remaining = ROUND_INTERVAL - (time.time() - round_start)
            if remaining > 0:
                print(f"等待 {remaining:.1f} 秒后开始下一轮")
                interruptible_sleep(remaining)

    if _stop_event.is_set():
        print("已按 Esc，停止运行")
    else:
        print("全部完成")


if __name__ == "__main__":
    main()