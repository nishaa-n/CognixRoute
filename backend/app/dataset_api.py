"""Authenticated workspace dataset and reference endpoints."""
import csv
import io
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import Response
from pydantic import BaseModel, Field
from . import custom_datasets as datasets, storage

router=APIRouter(prefix='/api/custom-datasets')

class DatasetBody(BaseModel):
    name:str=Field(min_length=1,max_length=160)
    cases:list=Field(max_length=500)
    reference_ids:list[str]=Field(default_factory=list,max_length=8)
    source:dict=Field(default_factory=dict)

@router.get('')
def listing():return datasets.list_all()

@router.get('/template/{kind}')
def template(kind:str):
    rows=[{'question':'Calculate 21 * 4','expected_answer':84,'category':'arithmetic','expected_complexity':'simple','required_capabilities':'math','expected_model':'calculator','evaluation_criteria':'numeric','tolerance':0.000001}]
    if kind=='json':return rows
    if kind!='csv':raise HTTPException(404,'Choose csv or json')
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    return Response(buf.getvalue(),media_type='text/csv')

@router.post('/parse')
async def parse(file:UploadFile=File(...)):
    raw=await file.read(datasets.MAX_BYTES+1)
    try:return datasets.parse(file.filename or 'dataset',raw)
    except (ValueError,TypeError,RecursionError) as exc:raise HTTPException(422,str(exc)[:300])

@router.post('/references')
async def reference(file:UploadFile=File(...)):
    name=Path(file.filename or 'reference').name
    suffix=Path(name).suffix.lower()
    raw=await file.read(datasets.MAX_BYTES+1)
    if len(raw)>datasets.MAX_BYTES:raise HTTPException(413,'Reference exceeds 12 MB')
    try:
        if suffix not in ('.pdf','.txt'):raise ValueError('Reference materials support PDF and TXT')
        from .documents import extract
        pages,meta,mime=extract(name,raw)
        doc_id=storage.ingest(name,pages,size=len(raw),raw=raw,metadata=meta,mime=mime)
        return {'id':doc_id,'name':name,'size':len(raw),'status':'indexed','pages':len(pages) if suffix=='.pdf' else None}
    except Exception as exc:
        raise HTTPException(422,'Reference could not be indexed: '+str(exc)[:160])

@router.post('/validate')
def validate(body:DatasetBody):
    try:return datasets.validate(body.cases,body.reference_ids)
    except ValueError as exc:raise HTTPException(422,str(exc))

@router.post('')
def create(body:DatasetBody):
    try:return datasets.save(body.name,body.cases,body.reference_ids,source=body.source)
    except ValueError as exc:raise HTTPException(422,str(exc))

@router.get('/{id}')
def read(id:str):
    try:return datasets.read(id)
    except ValueError as exc:raise HTTPException(404,str(exc))

@router.put('/{id}')
def update(id:str,body:DatasetBody):
    try:return datasets.save(body.name,body.cases,body.reference_ids,dataset_id=id,source=body.source)
    except ValueError as exc:raise HTTPException(422,str(exc))

@router.delete('/{id}')
def remove(id:str):
    try:datasets.delete(id);return {'ok':True}
    except ValueError as exc:raise HTTPException(404,str(exc))
