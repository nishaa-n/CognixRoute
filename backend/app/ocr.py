import json,subprocess,sys,os
from importlib.util import find_spec

def extract(raw):
 if not find_spec('rapidocr_onnxruntime') or not find_spec('pymupdf'):
  raise ValueError('Scanned PDF requires local OCR. Install backend/requirements-ocr.txt or upload a searchable PDF.')
 env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','PASSWORD'))}
 env['ORT_DISABLE_TELEMETRY_EVENTS']='1'
 try:r=subprocess.run([sys.executable,'-m','backend.app.ocr_worker'],input=raw,capture_output=True,timeout=60,env=env)
 except subprocess.TimeoutExpired:raise ValueError('Local OCR exceeded 60 seconds; split the PDF into smaller files')
 if r.returncode:raise ValueError('Local OCR could not extract reliable text. Check the scan, use at most 30 pages, or upload a searchable PDF.')
 try:return json.loads(r.stdout)
 except ValueError:raise ValueError('Local OCR returned invalid output')
