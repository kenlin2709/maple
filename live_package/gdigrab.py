"""Windows GDI 快速截屏（从 learn/screen_faint_tracking.py 摘出来，独立可用）。"""
import numpy as np

def _dpi_aware():
    try:  # 坐标与物理像素一致（Windows 缩放 125%/150% 时很重要）
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


class GdiGrabber:
    """用 Windows GDI 直接截屏到一块反复使用的内存（BGRA），比 PIL.ImageGrab 少几次拷贝和格式转换。

    只在内存里处理。src_dc 只用于自检（用自己画的内存图代替屏幕）。
    """
    SRCCOPY, CAPTUREBLT = 0x00CC0020, 0x40000000

    def __init__(self, region, src_dc=None, capture_layered=False):
        import ctypes
        from ctypes import wintypes as wt
        _dpi_aware()
        self.x, self.y, self.w, self.h = [int(v) for v in region]
        # 不带 CAPTUREBLT：不截"分层/透明叠加"窗口（我们自己的描边层就是这种），游戏画面本身不受影响
        self.rop = self.SRCCOPY | (self.CAPTUREBLT if capture_layered else 0)
        u, g = ctypes.windll.user32, ctypes.windll.gdi32
        g.CreateDCW.restype, g.CreateDCW.argtypes = wt.HDC, [wt.LPCWSTR, wt.LPCWSTR, wt.LPCWSTR, ctypes.c_void_p]
        g.CreateCompatibleDC.restype, g.CreateCompatibleDC.argtypes = wt.HDC, [wt.HDC]
        g.CreateDIBSection.restype = wt.HBITMAP
        g.CreateDIBSection.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p),
                                       wt.HANDLE, wt.DWORD]
        g.SelectObject.restype, g.SelectObject.argtypes = wt.HGDIOBJ, [wt.HDC, wt.HGDIOBJ]
        g.BitBlt.restype = wt.BOOL
        g.BitBlt.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             wt.HDC, ctypes.c_int, ctypes.c_int, wt.DWORD]
        g.DeleteObject.argtypes, g.DeleteDC.argtypes = [wt.HGDIOBJ], [wt.HDC]
        self.g = g
        self.own_src = src_dc is None
        self.src = g.CreateDCW("DISPLAY", None, None, None) if src_dc is None else src_dc
        self.mdc = g.CreateCompatibleDC(self.src)
        self.hbmp, self.arr = self.dib(self.mdc, self.w, self.h)
        self.old = g.SelectObject(self.mdc, self.hbmp)

    @staticmethod
    def dib(dc, w, h):
        """建一块 32 位、从上到下的 DIB，返回 (位图句柄, 指向它像素的 numpy 数组 h×w×4)。"""
        import ctypes
        from ctypes import wintypes as wt

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG), ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                        ("biBitCount", wt.WORD), ("biCompression", wt.DWORD), ("biSizeImage", wt.DWORD),
                        ("biXPelsPerMeter", wt.LONG), ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                        ("biClrImportant", wt.DWORD)]

        class BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth, bmi.bmiHeader.biHeight = w, -h  # 负高度 = 从上到下
        bmi.bmiHeader.biPlanes, bmi.bmiHeader.biBitCount = 1, 32
        bits = ctypes.c_void_p()
        # 必须声明参数类型：64 位句柄（dc）偶尔大于 2^31，不声明时 ctypes 当 int 传会 OverflowError，
        # 窗口截屏就会失败、退回慢得多的 GDI 截屏（实测帧率从约 50 掉到约 20）
        cds = ctypes.windll.gdi32.CreateDIBSection
        cds.restype = wt.HBITMAP
        cds.argtypes = [wt.HDC, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD]
        hbmp = ctypes.windll.gdi32.CreateDIBSection(dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not hbmp or not bits.value:
            raise OSError("CreateDIBSection 失败")
        buf = (ctypes.c_ubyte * (w * h * 4)).from_address(bits.value)
        return hbmp, np.ctypeslib.as_array(buf).reshape(h, w, 4)

    def grab(self):
        if not self.g.BitBlt(self.mdc, 0, 0, self.w, self.h, self.src, self.x, self.y, self.rop):
            raise OSError("BitBlt 失败")
        return self.arr[:, :, :3].copy()

    def close(self):
        if self.mdc:
            self.g.SelectObject(self.mdc, self.old)
            self.g.DeleteObject(self.hbmp)
            self.g.DeleteDC(self.mdc)
            if self.own_src:
                self.g.DeleteDC(self.src)
            self.mdc = None


