"""Small sanitized macOS resource sample; identifiers and serial numbers are never collected."""
import platform,re,subprocess,time
_CACHE={'at':0}
def sample(force=False):
    if not force and time.time()-_CACHE['at']<15:return dict(_CACHE)
    result={'at':time.time(),'architecture':platform.machine(),'platform':platform.system(),'free_memory_percent':None,'physical_memory_bytes':None,'processor':platform.processor() or None}
    if platform.system()=='Darwin':
        for key,name in [('hw.memsize','physical_memory_bytes'),('machdep.cpu.brand_string','processor')]:
            try:
                value=subprocess.run(['/usr/sbin/sysctl','-n',key],capture_output=True,text=True,timeout=2,check=True).stdout.strip()
                result[name]=int(value) if name=='physical_memory_bytes' else value
            except (OSError,ValueError,subprocess.SubprocessError):pass
        try:
            text=subprocess.run(['memory_pressure'],capture_output=True,text=True,timeout=2).stdout
            match=re.search(r'System-wide memory free percentage:\s*(\d+)%',text)
            if match:result['free_memory_percent']=int(match[1])
        except (OSError,subprocess.TimeoutExpired):pass
    result['detection_status']='partial; host details unavailable, conservative configured model limit retained' if result['physical_memory_bytes'] is None else 'detected'
    _CACHE.update(result);return dict(_CACHE)
