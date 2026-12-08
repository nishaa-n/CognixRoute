"""Isolated, timeout-bounded local OCR worker. Never receives API credentials."""
import sys,json,os
import pymupdf
from rapidocr_onnxruntime import RapidOCR

def main():
 raw=sys.stdin.buffer.read(12*1024*1024+1)
 if len(raw)>12*1024*1024:raise ValueError('OCR file exceeds size limit')
 doc=pymupdf.open(stream=raw,filetype='pdf')
 if len(doc)>30:raise ValueError('Local OCR maximum: 30 PDF pages')
 engine=RapidOCR(intra_op_num_threads=2,inter_op_num_threads=1)
 pages=[]
 for page in doc:
  native=page.get_text().strip()
  if native:pages.append(native);continue
  scale=min(2.0,1800/max(page.rect.width,page.rect.height));pix=page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),alpha=False)
  result,_=engine(pix.tobytes('png'))
  if not result:raise ValueError('OCR could not read page '+str(page.number+1))
  # Low-confidence text is not silently trusted.
  lines=[text for box,text,score in result if score>=.65]
  if not lines:raise ValueError('OCR confidence too low on page '+str(page.number+1))
  pages.append('\n'.join(lines))
 doc.close();print(json.dumps({'pages':pages,'method':'RapidOCR ONNX local text recognition; possible recognition errors, inspect extracted text'}))
if __name__=='__main__':main()
