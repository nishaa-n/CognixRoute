"""Download the public tiny.en Whisper model into private runtime storage."""
import os
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'data/models'
root.mkdir(parents=True,exist_ok=True)
os.environ['HF_HOME']=str(root/'huggingface')
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
from faster_whisper.utils import download_model
print(download_model('tiny.en',output_dir=str(root/'whisper-tiny.en')))
