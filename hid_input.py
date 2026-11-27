"""
用 CH9329 模块（USB 串口转 HID 键盘）发送按键：游戏看到的是一个真实的 USB 键盘。

硬件：CH9329 双头线（一头是串口，一头是 HID 键盘），两头都插到这台电脑上。
安装：pip install pyserial
没插模块时自动退回 pydirectinput（软件模拟），脚本照样能跑。

用法（接口和 pydirectinput 一样）：
    import hid_input
    hid_input.keyDown("ctrl"); hid_input.keyDown("left"); hid_input.keyUp("left")

单独测试：python hid_input.py      # 3 秒后通过模块按一下 E
"""

import sys
import threading
import time

# ---------------- 可调参数 ----------------
PORT = None        # 串口号，比如 "COM3"；None = 自动找 CH9329/CH340 的串口
BAUD = 9600        # CH9329 出厂波特率是 9600
ADDR = 0x00        # CH9329 出厂地址
# ----------------------------------------

# 修饰键：HID 报告第 1 个字节的位
MODIFIERS = {
    "ctrl": 0x01, "ctrlleft": 0x01, "shift": 0x02, "shiftleft": 0x02,
    "alt": 0x04, "altleft": 0x04, "win": 0x08,
    "ctrlright": 0x10, "shiftright": 0x20, "altright": 0x40,
}

# 普通键：HID Usage ID
KEYCODES = {chr(ord("a") + i): 0x04 + i for i in range(26)}
KEYCODES.update({str(i): 0x1E + i - 1 for i in range(1, 10)})
KEYCODES.update({f"f{i}": 0x3A + i - 1 for i in range(1, 13)})
KEYCODES.update({
    "0": 0x27, "enter": 0x28, "esc": 0x29, "backspace": 0x2A, "tab": 0x2B,
    "space": 0x2C, "-": 0x2D, "=": 0x2E, "[": 0x2F, "]": 0x30, "\\": 0x31,
    ";": 0x33, "'": 0x34, "`": 0x35, ",": 0x36, ".": 0x37, "/": 0x38,
    "insert": 0x49, "home": 0x4A, "pageup": 0x4B, "delete": 0x4C,
    "end": 0x4D, "pagedown": 0x4E,
    "right": 0x4F, "left": 0x50, "down": 0x51, "up": 0x52,
})

_lock = threading.Lock()
_serial = None
_modifier = 0
_pressed = []          # 当前按住的普通键（最多 6 个）
_fallback = None       # 找不到模块时用 pydirectinput


def _find_port():
    from serial.tools import list_ports
    for p in list_ports.comports():
        # CH9329 双头线的串口端一般是 CH340/CH341（VID 1A86）
        if p.vid == 0x1A86 or "CH340" in (p.description or "") or "CH9329" in (p.description or ""):
            return p.device
    return None


def _init():
    global _serial, _fallback
    if _serial is not None or _fallback is not None:
        return
    try:
        import serial
        port = PORT or _find_port()
        if port:
            _serial = serial.Serial(port, BAUD, timeout=0.05)
            print(f"[hid_input] 使用 CH9329 硬件键盘：{port}")
            return
    except Exception as e:
        print(f"[hid_input] 打开 CH9329 失败：{e}")
    import pydirectinput
    pydirectinput.PAUSE = 0
    # 只发按键、不动鼠标：鼠标停在屏幕角落（比如游戏里光标被挪到角上）时别触发 fail-safe 把脚本整个停掉。
    # 要停脚本用 F9 暂停 / 终端 Ctrl+C。
    pydirectinput.FAILSAFE = False
    _fallback = pydirectinput
    print("[hid_input] 没找到 CH9329，退回 pydirectinput 软件按键")


def _send_report():
    keys = (_pressed + [0] * 6)[:6]
    data = [_modifier, 0x00] + keys
    frame = [0x57, 0xAB, ADDR, 0x02, len(data)] + data
    frame.append(sum(frame) & 0xFF)
    for attempt in range(3):           # 模块应答不对 / 没应答（这一帧可能丢了）就重发，最多 3 次
        _serial.reset_input_buffer()
        _serial.write(bytes(frame))
        ack = _serial.read(7)          # 应答：57 AB 00 82 01 状态 校验，状态 00 = 成功
        if len(ack) == 7 and ack[0] == 0x57 and ack[1] == 0xAB and ack[3] == 0x82 and ack[5] == 0x00:
            return
        print(f"[hid_input] CH9329 应答不对（{ack.hex(' ') or '没应答'}），重发第 {attempt + 1} 次")


def using_hardware():
    _init()
    return _serial is not None


def keyDown(key):
    global _modifier
    _init()
    if _fallback:
        return _fallback.keyDown(key)
    key = key.lower()
    with _lock:
        if key in MODIFIERS:
            _modifier |= MODIFIERS[key]
        elif key in KEYCODES:
            code = KEYCODES[key]
            if code not in _pressed and len(_pressed) < 6:
                _pressed.append(code)
        else:
            raise ValueError(f"hid_input 不认识的键：{key}")
        _send_report()


def keyUp(key):
    global _modifier
    _init()
    if _fallback:
        return _fallback.keyUp(key)
    key = key.lower()
    with _lock:
        if key in MODIFIERS:
            _modifier &= ~MODIFIERS[key]
        elif key in KEYCODES:
            code = KEYCODES[key]
            if code in _pressed:
                _pressed.remove(code)
        _send_report()


def press(key, hold=0.05):
    keyDown(key)
    time.sleep(hold)
    keyUp(key)


def release_all():
    """松开所有键（脚本退出时调用，防止键卡住）。"""
    global _modifier
    _init()
    if _fallback:
        return
    with _lock:
        _modifier = 0
        _pressed.clear()
        _send_report()


if __name__ == "__main__":
    key = sys.argv[1] if len(sys.argv) > 1 else "e"
    _init()
    print(f"3 秒后按一下 {key.upper()}，请切到游戏窗口")
    time.sleep(3)
    press(key, 0.1)
    release_all()
    print("完成")
