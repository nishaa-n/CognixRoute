"""Bounded local speech transcription in a credential-free child process."""
import asyncio,json,os,sys,tempfile,time
from pathlib import Path

def model_path():
    return os.getenv('WHISPER_MODEL',str(Path(__file__).resolve().parents[2]/'data/models/whisper-tiny.en'))

def installed():
    import importlib.util
    return bool(importlib.util.find_spec('faster_whisper') and importlib.util.find_spec('av') and (Path(model_path())/'model.bin').exists())

async def transcribe(payload,mime,deadline=None):
    if len(payload)>25*1024*1024:raise ValueError('Audio exceeds 25 MB local transcription limit')
    with tempfile.TemporaryDirectory(prefix='neuroroute-audio-') as directory:
        path=Path(directory)/('speech.wav' if 'wav' in mime else 'speech.audio');path.write_bytes(payload)
        env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','PASSWORD'))}
        env['OMP_NUM_THREADS']='2'
        process=await asyncio.create_subprocess_exec(sys.executable,'-m','backend.app.local_audio',str(path),stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE,env=env)
        start=time.perf_counter()
        try:
            output,error=await asyncio.wait_for(process.communicate(),timeout=min(120,max(.1,deadline-time.monotonic())) if deadline else 120)
            if process.returncode:raise ValueError('Local Whisper transcription failed')
            result=json.loads(output);result['duration_ms']=round((time.perf_counter()-start)*1000,2);return result
        except BaseException:
            if process.returncode is None:process.kill();await process.wait()
            raise

if __name__=='__main__':
    from faster_whisper import WhisperModel
    model=WhisperModel(model_path(),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
    import av,numpy as np
    # Decode through current PyAV explicitly: faster-whisper 1.2.1's file decoder uses an obsolete keyword in PyAV 19.
    chunks=[];samples=0
    with av.open(sys.argv[1],mode='r') as container:
        resampler=av.AudioResampler(format='s16',layout='mono',rate=16000)
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                chunk=converted.to_ndarray().reshape(-1);samples+=chunk.size
                if samples>16000*300:raise ValueError('Local speech maximum: 5 minutes')
                chunks.append(chunk)
        for converted in resampler.resample(None):
            chunk=converted.to_ndarray().reshape(-1);samples+=chunk.size
            if samples>16000*300:raise ValueError('Local speech maximum: 5 minutes')
            chunks.append(chunk)
    if not samples:raise ValueError('No speech samples')
    audio=np.concatenate(chunks).astype(np.float32)/32768.0
    segments,info=model.transcribe(audio,beam_size=1,vad_filter=False)
    print(json.dumps({'text':' '.join(s.text.strip() for s in segments),'language':info.language,'audio_duration_s':info.duration,'model':'Whisper tiny.en','device':'CPU int8','external_api_expenditure':0}))
