"""Cross-process local GPU admission. Cancellation while queued never acquires a stale lock."""
import asyncio,os,tempfile,time,fcntl
from contextlib import asynccontextmanager,contextmanager
from pathlib import Path

def descriptor():
    return os.open(str(Path(tempfile.gettempdir())/f'neuroroute-ollama-{os.getuid()}.lock'),os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)

@asynccontextmanager
async def gpu_slot(deadline=None):
    fd=descriptor()
    try:
        while True:
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                if deadline and time.monotonic()>=deadline:raise TimeoutError('Local model queue deadline exceeded')
                await asyncio.sleep(.05)
        yield
    finally:os.close(fd)

@contextmanager
def sync_slot():
    fd=descriptor()
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);yield
    finally:os.close(fd)
