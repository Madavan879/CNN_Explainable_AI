"""
dll_setup.py
------------
Ensures MSVC C++ runtime DLLs are registered into the Windows DLL search path
prior to importing TensorFlow.
"""

import os
import sys

def setup_windows_dlls():
    if sys.platform == "win32":
        candidates = [
            r"C:\Users\madavan\AppData\Local\Kingsoft\WPS Office\12.1.0.28032\office6",
            r"C:\Users\madavan\AppData\Local\Microsoft\OneDrive\26.150.0804.0011",
            r"C:\Windows\System32"
        ]
        for p in candidates:
            if os.path.exists(p):
                try:
                    os.add_dll_directory(p)
                except Exception:
                    pass
                if p not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = p + os.pathsep + os.environ.get("PATH", "")

setup_windows_dlls()
