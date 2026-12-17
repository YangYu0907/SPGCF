"""Per-process memory control for the CPU worker."""
import os
import sys

_PROCESS_MEMORY_JOBS = []
def install_process_private_cap(cap_bytes):
    """Install the audited Windows process-commit limit before importing Torch.

    The successful JobObject handle is retained globally and is deliberately
    never closed here or by training cleanup. Windows releases it at exit.
    """
    if os.name != 'nt':
        return {'mechanism': 'RSS sampling', 'process_private_cap_bytes': None}
    if 'torch' in sys.modules:
        raise RuntimeError('Install the native process cap before importing Torch.')
    import ctypes
    from ctypes import wintypes
    class Basic(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit',ctypes.c_longlong),('PerJobUserTimeLimit',ctypes.c_longlong),
                    ('LimitFlags',wintypes.DWORD),('MinimumWorkingSetSize',ctypes.c_size_t),
                    ('MaximumWorkingSetSize',ctypes.c_size_t),('ActiveProcessLimit',wintypes.DWORD),
                    ('Affinity',ctypes.c_size_t),('PriorityClass',wintypes.DWORD),('SchedulingClass',wintypes.DWORD)]
    class IO(ctypes.Structure):
        _fields_ = [(name,ctypes.c_ulonglong) for name in ('ReadOperationCount','WriteOperationCount',
                    'OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
    class Extended(ctypes.Structure):
        _fields_ = [('BasicLimitInformation',Basic),('IoInfo',IO),('ProcessMemoryLimit',ctypes.c_size_t),
                    ('JobMemoryLimit',ctypes.c_size_t),('PeakProcessMemoryUsed',ctypes.c_size_t),
                    ('PeakJobMemoryUsed',ctypes.c_size_t)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateJobObjectW.argtypes=(ctypes.c_void_p,wintypes.LPCWSTR)
    kernel.CreateJobObjectW.restype=wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD)
    kernel.SetInformationJobObject.restype=wintypes.BOOL
    kernel.AssignProcessToJobObject.argtypes=(wintypes.HANDLE,wintypes.HANDLE)
    kernel.AssignProcessToJobObject.restype=wintypes.BOOL
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.QueryInformationJobObject.argtypes=(wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD))
    kernel.QueryInformationJobObject.restype=wintypes.BOOL
    kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    handle=kernel.CreateJobObjectW(None,None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    limits=Extended()
    limits.BasicLimitInformation.LimitFlags=0x100
    limits.ProcessMemoryLimit=int(cap_bytes)
    try:
        if not kernel.SetInformationJobObject(handle,9,ctypes.byref(limits),ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not kernel.AssignProcessToJobObject(handle,kernel.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
        effective=Extended()
        if not kernel.QueryInformationJobObject(handle,9,ctypes.byref(effective),ctypes.sizeof(effective),None):
            raise ctypes.WinError(ctypes.get_last_error())
        if not (effective.BasicLimitInformation.LimitFlags & 0x100) or effective.ProcessMemoryLimit!=cap_bytes:
            raise RuntimeError('Windows process memory limit did not match the registered profile.')
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    _PROCESS_MEMORY_JOBS.append((kernel,handle))
    return {'mechanism':'Windows JobObject JOB_OBJECT_LIMIT_PROCESS_MEMORY',
            'process_private_cap_bytes':int(cap_bytes),'installed_before_torch':True,
            'handle_lifetime':'entire process; not released by overlay/training cleanup'}
