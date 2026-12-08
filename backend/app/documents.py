"""Bounded local document ingestion. Original bytes stay in the private database."""
import io,json,re,zipfile
from pathlib import Path
from . import tools
MIMES={'.pdf':'application/pdf','.txt':'text/plain','.md':'text/markdown','.docx':'application/vnd.openxmlformats-officedocument.wordprocessingml.document','.xlsx':'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet','.json':'application/json'}

def _format_json(obj,prefix=''):
 if isinstance(obj,dict):
  lines=[]
  for k,v in obj.items():
   key=f'{prefix}.{k}' if prefix else str(k)
   if isinstance(v,(dict,list)) and len(json.dumps(v,ensure_ascii=False))>120:lines.extend(_format_json(v,key))
   else:lines.append(f'{key}: {json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v}')
  return lines
 if isinstance(obj,list):
  lines=[]
  for i,item in enumerate(obj):
   item_prefix=f'{prefix}[{i}]' if prefix else f'item[{i}]'
   if isinstance(item,dict):
    row=' | '.join(f'{k}: {v}' for k,v in item.items())
    if len(row)<=240:lines.append(f'{item_prefix} | {row}')
    else:lines.extend(_format_json(item,item_prefix))
   else:lines.extend(_format_json(item,item_prefix))
  return lines
 return [f'{prefix}: {obj}' if prefix else str(obj)]

def extract(name,raw):
 ext=Path(name).suffix.lower();mime=MIMES.get(ext);ocr_method=None
 if not mime:raise ValueError('Unsupported document type')
 if ext in ('.docx','.xlsx'):
  try:
   with zipfile.ZipFile(io.BytesIO(raw)) as z:
    if sum(i.file_size for i in z.infolist())>50*1024*1024:raise ValueError('Expanded document exceeds 50 MB')
  except zipfile.BadZipFile:raise ValueError('Invalid Office document structure')
 if ext=='.pdf':
  from pypdf import PdfReader
  if not raw.startswith(b'%PDF-'):raise ValueError('Invalid PDF signature')
  r=PdfReader(io.BytesIO(raw))
  if len(r.pages)>200:raise ValueError('PDF maximum: 200 pages')
  pages=[]
  for i,p in enumerate(r.pages):
   txt=p.extract_text(extraction_mode='layout') or ''
   cleaned='\n'.join(re.sub(r' {3,}',' | ',ln.strip()) for ln in txt.splitlines() if ln.strip())
   pages.append((i+1,cleaned or txt))
  if any(not t.strip() for _,t in pages):
   from .ocr import extract as ocr_extract
   recognised=ocr_extract(raw);pages=[(i+1,t) for i,t in enumerate(recognised['pages'])];ocr_method=recognised['method']
 elif ext=='.docx':
  from docx import Document
  d=Document(io.BytesIO(raw));lines=[p.text for p in d.paragraphs if p.text.strip()]
  for table in d.tables:
   trows=[[c.text.strip() for c in row.cells] for row in table.rows]
   if len(trows)>=2 and all(trows[0]):
    headers=trows[0]
    lines.append(' | '.join(headers))
    for trow in trows[1:]:
     if any(trow):lines.append(' | '.join(f'{h}: {v}' for h,v in zip(headers,trow) if v))
   else:
    lines.extend(' | '.join(r) for r in trows if any(r))
  pages=[(None,'\n'.join(lines))]
 elif ext=='.xlsx':
  from openpyxl import load_workbook
  b=load_workbook(io.BytesIO(raw),read_only=True,data_only=True);pages=[]
  try:
   for sheet in b.worksheets:
    if sheet.max_row>50000 or sheet.max_column>200:raise ValueError('Spreadsheet maximum: 50,000 rows and 200 columns per sheet')
    raw_rows=[['' if c is None else str(c).strip() for c in row] for row in sheet.iter_rows(values_only=True)]
    non_empty=[r for r in raw_rows if any(r)]
    lines=['SHEET: '+sheet.title]
    if len(non_empty)>=2 and sum(bool(x) for x in non_empty[0])>=2:
     headers=non_empty[0]
     lines.append('Columns: '+' | '.join(h for h in headers if h))
     for r_idx,row in enumerate(non_empty[1:],start=1):
      pairs=[f'{h or f"col_{c_idx+1}"}: {v}' for c_idx,(h,v) in enumerate(zip(headers,row)) if v]
      if pairs:lines.append(f'Row {r_idx}: '+' | '.join(pairs))
    else:
     lines.extend(' | '.join(row) for row in non_empty)
    pages.append((None,'\n'.join(lines)))
  finally:b.close()
 elif ext=='.json':
  parsed=json.loads(raw.decode('utf-8-sig'))
  formatted='\n'.join(_format_json(parsed)) if isinstance(parsed,(dict,list)) and parsed else json.dumps(parsed,ensure_ascii=False,indent=2)
  pages=[(None,formatted)]
 else:pages=[(None,raw.decode('utf-8-sig'))]
 meta=tools.metadata(name,mime,raw)
 if ocr_method:meta["ocr_method"]=ocr_method;meta["recognition_warning"]="OCR can misread text and numbers; inspect the extracted preview."
 return pages,meta,mime
