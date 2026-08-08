import sys
from src.bootstrap.bot_runtime import run

def _protect_process_windows() -> None:
    try:
        if sys.platform != "win32":
            return

        import win32api
        import win32security
        import win32con

        handle = win32api.GetCurrentProcess()
        sec_info = win32security.GetSecurityInfo(
            handle,
            win32security.SE_KERNEL_OBJECT,
            win32security.DACL_SECURITY_INFORMATION,
        )
        dacl = sec_info.GetSecurityDescriptorDacl()
        sid_everyone = win32security.CreateWellKnownSid(win32security.WinWorldSid)
        dacl.AddAccessDeniedAce(win32security.ACL_REVISION, win32con.PROCESS_TERMINATE, sid_everyone)
        win32security.SetSecurityInfo(
            handle,
            win32security.SE_KERNEL_OBJECT,
            win32security.DACL_SECURITY_INFORMATION,
            None, None, dacl, None,
        )
        print("[OS Security] Process lock active. Press Ctrl+C to exit.")
    except Exception as e:
        print(f"[OS Security] Could not lock process handle: {e}")


if __name__ == "__main__":
    _protect_process_windows()
    run()