"""Private benchmark datasets. Expected answers never enter the knowledge index."""
import csv
import hashlib
import io
import json
import math
import os
import time
import uuid
import zipfile
from pathlib import Path
from . import storage, intent
import re

MAX_CASES = 500
MAX_BYTES = 12 * 1024 * 1024


def owner():
    from .auth.context import current_owner
    if current_owner()!="__local__":return current_owner()
    # Legacy trusted-service namespace. Clients may
    # not choose an owner; separate access-token namespaces cannot read each other.
    return hashlib.sha256(os.getenv('NEUROROUTE_ACCESS_TOKEN', 'local-workspace').encode()).hexdigest()


def ensure():
    with storage.db() as con:
        con.execute('CREATE TABLE IF NOT EXISTS benchmark_datasets (id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL, payload TEXT NOT NULL, updated REAL NOT NULL)')
    if not storage.config('benchmark_legacy_owner'):
        storage.set_config('benchmark_legacy_owner', owner())


def validate(cases, references=()):
    if not isinstance(cases, list) or len(cases) > MAX_CASES:
        raise ValueError('Dataset must contain a list of at most 500 test cases')
    result, errors, seen, ids = [], [], set(), set()
    valid_docs = set(storage.document_ids())
    if len(references)>8:raise ValueError('Use at most 8 reference documents')
    for i, row in enumerate(cases):
        row = dict(row) if isinstance(row, dict) else {}
        def field(*names, default=''):
            for name in names:
                if name in row: return row[name]
            return default
        prompt = str(field('question','prompt','input')).strip()
        expected = field('expected_answer','expected','answer',default=None)
        analysis = intent.classify(prompt, has_documents=bool(references or row.get('document_ids')))
        category = str(field('category','question_category',default=analysis['intent'])).strip() or analysis['intent']
        criteria = str(field('evaluation_criteria','criteria',default='')).strip().lower()
        case_errors = []
        if not prompt or len(prompt)>16000: case_errors.append('Question is missing or exceeds 16000 characters')
        norm = ' '.join(prompt.casefold().split())
        if norm in seen: case_errors.append('Duplicate question')
        seen.add(norm)
        if expected is None or expected == '' or (isinstance(expected, float) and not math.isfinite(expected)):
            case_errors.append('Expected answer is required')
        tolerance = field('tolerance',default=.01 if criteria else 1e-8)
        try:
            tolerance=float(tolerance if tolerance not in ('',None) else .01)
            if not math.isfinite(tolerance) or tolerance<0: raise ValueError()
        except (TypeError,ValueError): case_errors.append('Tolerance must be a nonnegative number');tolerance=.01
        expectation = None
        if isinstance(expected, dict):
            expectation=expected
            typ=expected.get('type')
            if typ == 'numeric':
                try:
                    if not math.isfinite(float(expected['value'])) or not math.isfinite(float(expected.get('tolerance',.01))) or float(expected.get('tolerance',.01))<0 or not math.isfinite(float(expected.get('rel_tolerance',1e-4))) or float(expected.get('rel_tolerance',1e-4))<0:raise ValueError()
                except (KeyError,ValueError,TypeError): case_errors.append('Invalid numeric expectation')
            elif typ == 'text':
                if not isinstance(expected.get('accept'),list) or not expected['accept'] or any(not isinstance(v,str) or not v.strip() for v in expected['accept']):case_errors.append('Text expectation needs accepted answers')
            elif typ == 'rubric':
                if not isinstance(expected.get('groups'),list) or not expected['groups'] or any(not isinstance(g,list) or not g or any(not isinstance(k,str) or not k.strip() for k in g) for g in expected['groups']):case_errors.append('Rubric needs nonempty keyword groups')
            elif typ not in ('absent','exact'): case_errors.append('Unsupported expectation type')
            elif typ=='exact' and not isinstance(expected.get('value'),str):case_errors.append('Exact expectation needs a text value')
            if typ=='rubric' and isinstance(expected.get('groups'),list):
                minimum=expected.get('min_groups',len(expected['groups']))
                if type(minimum) is not int or not 1<=minimum<=len(expected['groups']):case_errors.append('Rubric minimum must be an integer within its keyword-group count')
            if expected.get('unit') and not isinstance(expected['unit'],str):case_errors.append('Expected unit must be text')
            for key in ('unit_aliases','reject'):
                if key in expected and (not isinstance(expected[key],list) or any(not isinstance(v,str) for v in expected[key])):case_errors.append(key+' must be a list of text values')
        else:
            text='' if expected is None else str(expected).strip()
            if not criteria: criteria='numeric' if isinstance(expected,(int,float)) or re.fullmatch(r'[+-]?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?',text) else 'exact'
            if criteria == 'numeric':
                try:
                    number=float(text.replace(',',''))
                    if not math.isfinite(number):raise ValueError()
                    expectation={'type':'numeric','value':number,'tolerance':tolerance}
                except ValueError:case_errors.append('Numeric evaluation requires a numeric expected answer')
            elif criteria in ('exact','exact match'):expectation={'type':'exact','value':text}
            elif criteria in ('contains','accepted-form'):expectation={'type':'text','accept':[text]}
            elif criteria == 'rubric':
                try:
                    groups=json.loads(text)
                    if not isinstance(groups,list) or not groups or any(not isinstance(g,list) or not g or any(not isinstance(k,str) or not k.strip() for k in g) for g in groups):raise ValueError()
                    expectation={'type':'rubric','groups':groups}
                except (ValueError,TypeError):case_errors.append('For a rubric, expected answer must be JSON keyword groups, e.g. [["reliable"],["ordered"]]')
            else:case_errors.append('Evaluation criteria must be exact, contains, numeric or rubric')
        doc_ids=field('document_ids',default=[])
        if not isinstance(doc_ids,list):case_errors.append('Document references must be a list');doc_ids=[]
        if len(set(list(references)+doc_ids))>8:case_errors.append('Use at most 8 references per case')
        if any(d not in valid_docs for d in list(references)+doc_ids):case_errors.append('Reference document is missing')
        complexity=field('expected_complexity')
        if complexity and complexity not in ('simple','moderate','complex'):case_errors.append('Expected complexity must be simple, moderate or complex')
        capabilities=field('required_capabilities',default=[])
        if isinstance(capabilities,str):capabilities=[s.strip() for s in capabilities.split(',') if s.strip()]
        if not isinstance(capabilities,list) or any(not isinstance(v,str) for v in capabilities):case_errors.append('Capabilities must be strings');capabilities=[]
        case_id=str(field('id',default=None) or uuid.uuid4().hex)
        if case_id in ids:case_errors.append('Duplicate case ID')
        ids.add(case_id)
        result.append({'id':case_id,'prompt':prompt,'question':prompt,'expected':expectation,'expected_answer':expected,
                       'category':category,'evaluation_criteria':criteria,'expected_complexity':complexity,
                       'inferred_complexity':analysis['complexity'],'inferred_capabilities':analysis['capabilities'],
                       'routing_label_origin':'independent_reference' if complexity or capabilities or field('expected_model','expected_tool','expected_component') else 'inferred_not_ground_truth',
                       'required_capabilities':capabilities,'expected_component':field('expected_model','expected_tool','expected_component'),
                       'document_ids':doc_ids,'errors':case_errors})
        errors += [{'row':i+1,'message':message} for message in case_errors]
    return {'cases':result,'total':len(result),'valid':sum(not r['errors'] for r in result),'invalid':sum(bool(r['errors']) for r in result),
            'errors':errors,'categories':sorted({r['category'] for r in result}),'runnable':bool(result) and not errors}


def parse(name, raw):
    if len(raw)>MAX_BYTES:raise ValueError('Dataset exceeds the 12 MB limit')
    suffix=Path(name).suffix.lower()
    try:
        if suffix=='.csv':
            text=raw.decode('utf-8-sig');dialect=csv.Sniffer().sniff(text[:4096],delimiters=',;\t')
            reader=csv.DictReader(io.StringIO(text),dialect=dialect)
            headers=reader.fieldnames or []
            normalized=[str(h).strip().lower().replace(' ','_') for h in headers]
            if not headers or len(set(normalized))!=len(normalized) or any(not h for h in normalized):raise ValueError('Dataset headers must be nonempty and unique')
            rows=list(reader)
        elif suffix in ('.json','.jsonl'):
            text=raw.decode('utf-8-sig')
            rows=[json.loads(line) for line in text.splitlines() if line.strip()] if suffix=='.jsonl' else json.loads(text)
            if isinstance(rows,dict):rows=rows.get('cases',rows.get('questions'))
        elif suffix=='.xlsx':
            from openpyxl import load_workbook
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                if sum(x.file_size for x in z.infolist())>50*1024*1024:raise ValueError('Expanded spreadsheet exceeds the limit')
            book=load_workbook(io.BytesIO(raw),read_only=True,data_only=False)
            try:
                sheet=book.active
                iterator=sheet.iter_rows(values_only=True)
                headers=[str(v or '').strip().lower().replace(' ','_') for v in next(iterator)]
                if len(set(headers))!=len(headers) or any(not h for h in headers):raise ValueError('Spreadsheet headers must be nonempty and unique')
                rows=[]
                for position,row in enumerate(iterator):
                    if position>MAX_CASES:raise ValueError('Spreadsheet exceeds 500 data rows')
                    if len(rows)>MAX_CASES:raise ValueError('Dataset exceeds 500 cases')
                    if any(v is not None for v in row):rows.append(dict(zip(headers,row)))
            finally:book.close()
        else:raise ValueError('Use CSV, JSON, JSONL or XLSX for datasets; upload PDF/TXT as references')
    except (UnicodeError,json.JSONDecodeError,csv.Error,zipfile.BadZipFile,StopIteration,KeyError) as exc:
        raise ValueError('Dataset could not be read; check the file structure') from exc
    if not isinstance(rows,list):raise ValueError('Dataset must contain a list of cases')
    rows=[{str(k).strip().lower().replace(' ','_'):v for k,v in r.items()} if isinstance(r,dict) else r for r in rows]
    return {**validate(rows),'filename':name,'file_size':len(raw)}


def save(name,cases,reference_ids=(),dataset_id=None,namespace=None,source=None):
    ensure(); namespace=namespace or owner()
    checked=validate(cases,reference_ids)
    if not name.strip() or len(name)>160:raise ValueError('Provide a dataset name of 1–160 characters')
    if dataset_id:read(dataset_id,namespace)
    data={'id':dataset_id or 'custom-'+uuid.uuid4().hex,'name':name.strip(),'version':str(time.time_ns()),
          'cases':checked['cases'],'reference_ids':list(reference_ids),'validation':{k:v for k,v in checked.items() if k!='cases'},
          'custom':True,'source':source or {},'updated':time.time()}
    with storage.db() as con:
        con.execute('INSERT OR REPLACE INTO benchmark_datasets VALUES(?,?,?,?,?)',(data['id'],namespace,data['name'],json.dumps(data,allow_nan=False),data['updated']))
    return data


def read(dataset_id,namespace=None):
    ensure()
    with storage.db() as con:row=con.execute('SELECT payload FROM benchmark_datasets WHERE id=? AND owner=?',(dataset_id,namespace or owner())).fetchone()
    if not row:raise ValueError('Dataset not found in this workspace')
    data=json.loads(row[0])
    data['validation']={k:v for k,v in validate(data['cases'],data.get('reference_ids',[])).items() if k!='cases'}
    return data


def list_all(namespace=None):
    ensure()
    with storage.db() as con:rows=con.execute('SELECT payload FROM benchmark_datasets WHERE owner=? ORDER BY updated DESC',(namespace or owner(),)).fetchall()
    results=[]
    for row in rows:
        data=json.loads(row[0]);data['validation']={k:v for k,v in validate(data['cases'],data.get('reference_ids',[])).items() if k!='cases'};results.append(data)
    return results


def delete(dataset_id,namespace=None):
    read(dataset_id,namespace)
    with storage.db() as con:con.execute('DELETE FROM benchmark_datasets WHERE id=? AND owner=?',(dataset_id,namespace or owner()))
