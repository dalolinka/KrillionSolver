"""Physical desktop coordinates for the visible Roblox client on Windows."""
import ctypes
from ctypes import wintypes
from functools import lru_cache
import os

user = ctypes.windll.user32
kernel = ctypes.windll.kernel32
user.GetForegroundWindow.restype = wintypes.HWND
user.WindowFromPoint.argtypes = [wintypes.POINT]
user.WindowFromPoint.restype = wintypes.HWND
user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user.GetAncestor.restype = wintypes.HWND
user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel.OpenProcess.restype = wintypes.HANDLE
kernel.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
kernel.CloseHandle.argtypes = [wintypes.HANDLE]


def pid_of(hwnd):
    pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


@lru_cache(maxsize=32)
def is_player(pid):
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        path = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(len(path))
        return bool(kernel.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size))
                    and os.path.basename(path.value).lower() in {"robloxplayerbeta.exe", "windows10universal.exe"})
    finally:
        kernel.CloseHandle(handle)


def game_client(require_foreground=True):
    foreground = user.GetForegroundWindow()
    if require_foreground and pid_of(foreground) != os.getpid() and not is_player(pid_of(foreground)):
        return None
    found = []
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @callback
    def visit(hwnd, unused):
        if user.IsWindowVisible(hwnd) and not user.IsIconic(hwnd):
            title = ctypes.create_unicode_buffer(256)
            user.GetWindowTextW(hwnd, title, len(title))
            if "roblox" in title.value.lower() and is_player(pid_of(hwnd)):
                rect, point = wintypes.RECT(), wintypes.POINT()
                if user.GetClientRect(hwnd, ctypes.byref(rect)) and user.ClientToScreen(hwnd, ctypes.byref(point)):
                    if rect.right >= 200 and rect.bottom >= 120:
                        found.append((hwnd, dict(left=point.x, top=point.y, width=rect.right, height=rect.bottom)))
                        return False
        return True
    user.EnumWindows(visit, 0)
    return found[0] if found else None


def visible_box(hwnd, region, box):
    x,y,w,h = box
    for dx,dy in ((.05,.1),(.95,.1),(.5,.5),(.05,.9),(.95,.9)):
        pt = wintypes.POINT(region["left"]+x+int(w*dx), region["top"]+y+int(h*dy))
        if user.GetAncestor(user.WindowFromPoint(pt), 2) != hwnd:
            return False
    return True


def relative_box(region, client):
    x = region["left"]-client["left"]
    y = region["top"]-client["top"]
    w,h = region["width"],region["height"]
    if 0 <= x and 0 <= y and x+w <= client["width"] and y+h <= client["height"]:
        return [x/client["width"],y/client["height"],w/client["width"],h/client["height"]]
