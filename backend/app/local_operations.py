"""Bounded calendar/time and literal-text tools. No model or executable user code."""
from datetime import date, datetime, timedelta
import re

ISO = r'\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?'


def identify(prompt):
    low=prompt.lower()
    if re.search(r'\bprint\s*\(\s*(?:len|bool)\s*\(',low):
        try:code_output(prompt);return 'code_output'
        except ValueError:pass
    if re.search(r'\b(days?|hours?|minutes?|seconds?)\s+between\b|\b(?:weekday|day of (?:the )?week)\b|\b\d+\s+(?:days?|hours?|minutes?|seconds?)\s+(?:after|before)\b',low):
        return 'date_time'
    if re.search(r'^(?:please\s+|can you\s+)?(?:count|number of)\s+(?:the\s+)?(?:words?|characters?|lines?)\b|^(?:please\s+|can you\s+)?(?:sort lines|deduplicate lines|remove duplicate lines|uppercase|lowercase)\b',low):
        return 'text_processing'
    return None


def _missing(message):
    from .mathtools import MissingInfo
    raise MissingInfo(message,[message])


def calendar(prompt):
    low=prompt.lower();tokens=re.findall(ISO+r'(?![\w:/+.\-])',prompt)
    try:
        values=[datetime.fromisoformat(t.replace('Z','+00:00')) if 'T' in t else date.fromisoformat(t) for t in tokens]
        if re.search(r'weekday|day of (?:the )?week',low):
            if len(values)!=1:_missing('one valid date in YYYY-MM-DD format')
            p={'kind':'weekday','date':tokens[0]};value=values[0].strftime('%A')
        elif 'between' in low:
            if len(values)!=2:_missing('two valid ISO dates or timestamps, in start then end order')
            unit=re.search(r'\b(days?|hours?|minutes?|seconds?)\s+between',low).group(1).rstrip('s')
            if unit!='day' and any(not isinstance(v,datetime) for v in values):_missing('ISO timestamps including time for sub-day calculations')
            seconds=(values[1]-values[0]).total_seconds()
            divisor={'day':86400,'hour':3600,'minute':60,'second':1}[unit]
            value=seconds/divisor;p={'kind':'difference','start':tokens[0],'end':tokens[1],'unit':unit}
        else:
            match=re.search(r'\b(\d+)\s+(days?|hours?|minutes?|seconds?)\s+(after|before)\b',low)
            if not match or len(values)!=1:_missing('a duration and one valid ISO date or timestamp')
            amount=int(match[1])*(1 if match[3]=='after' else -1);unit=match[2].rstrip('s')
            if abs(amount)>3650000:_missing('a smaller duration within the supported calendar range')
            if unit!='day' and not isinstance(values[0],datetime):_missing('an ISO timestamp including time for sub-day arithmetic')
            delta=timedelta(**{unit+'s':amount});value=(values[0]+delta).isoformat();p={'kind':'offset','start':tokens[0],'unit':unit,'amount':amount}
    except (ValueError,TypeError,OverflowError):
        _missing('valid ISO dates; timestamps must consistently include or omit UTC offsets')
    formatted=f'{value:g} {p["unit"]}'+('s' if abs(value)!=1 else '') if isinstance(value,(float,int)) else value
    return {'operation':'date_time','params':p,'value':value,'formatted':formatted,'steps':['Calendar arithmetic uses explicit ISO dates; differences are signed end minus start. Fixed UTC offsets are respected; no daylight-saving adjustment is applied.']}


def verify_calendar(result):
    p=result['params'];kind=p['kind']
    def parse(s):return datetime.fromisoformat(s.replace('Z','+00:00')) if 'T' in s else date.fromisoformat(s)
    def scalar(s):
        v=parse(s)
        if isinstance(v,datetime):
            offset=v.utcoffset();return v.toordinal()*86400+v.hour*3600+v.minute*60+v.second-(offset.total_seconds() if offset else 0)
        return v.toordinal()*86400
    factors={'day':86400,'hour':3600,'minute':60,'second':1}
    if kind=='weekday':
        # Sakamoto Gregorian weekday algorithm, independently of strftime.
        d=parse(p['date']);y=d.year-(d.month<3);t=[0,3,2,5,0,3,5,1,4,6,2,4]
        expected=['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'][(y+y//4-y//100+y//400+t[d.month-1]+d.day)%7]
        passed=result['value']==expected
    elif kind=='difference':passed=result['value']==(scalar(p['end'])-scalar(p['start']))/factors[p['unit']]
    else:passed=scalar(result['value'])-scalar(p['start'])==p['amount']*factors[p['unit']]
    return {'passed':passed,'method':'Independent Gregorian weekday or ordinal/UTC-second invariant check'}


def text(prompt):
    low=prompt.lower()
    fenced=re.search(r'```[^\n]*\n([\s\S]*?)```\s*$',prompt)
    quoted=re.search(r'(["\'])([\s\S]*)\1\s*$',prompt)
    if fenced:payload=fenced[1].removesuffix('\n')
    elif quoted:payload=quoted[2]
    elif ':' in prompt:payload=prompt.split(':',1)[1].removeprefix(' ')
    else:_missing('literal text after a colon, in quotes, or in a fenced block')
    if len(payload)>100000:_missing('literal text of at most 100000 characters')
    if re.search(r'\b(?:count|number of)\s+(?:the\s+)?words?\b',low):kind='words';value=len(payload.split())
    elif re.search(r'\b(?:count|number of)\s+(?:the\s+)?characters?\b',low):kind='characters';value=len(payload)
    elif re.search(r'\b(?:count|number of)\s+(?:the\s+)?lines?\b',low):kind='lines';value=len(payload.splitlines())
    elif 'sort lines' in low:kind='sort_lines';value='\n'.join(sorted(payload.splitlines()))
    elif 'duplicate lines' in low or 'deduplicate lines' in low:kind='unique_lines';value='\n'.join(dict.fromkeys(payload.splitlines()))
    elif 'uppercase' in low:kind='uppercase';value=payload.upper()
    elif 'lowercase' in low:kind='lowercase';value=payload.lower()
    else:_missing('a supported literal text operation')
    if isinstance(value,str):
        fence='~'*max(3,max((len(x) for x in re.findall(r'~+',value)),default=0)+1);formatted=f'{fence}\n{value}\n{fence}'
    else:formatted=f'{value} {kind}'+(' (Unicode code points, including whitespace)' if kind=='characters' else '')
    return {'operation':'text_processing','params':{'kind':kind,'text':payload},'value':value,'formatted':formatted,'steps':['Literal text only. Words are whitespace-separated; lines use Unicode splitlines; ordering is case-sensitive Unicode order. No code is executed.']}


def verify_text(result):
    p=result['params'];s=p['text'];kind=p['kind'];value=result['value']
    if kind=='words':passed=value==len(re.findall(r'\S+',s))
    elif kind=='characters':passed=value==sum(1 for _ in s)
    elif kind=='lines':passed=value==len(s.splitlines())
    elif kind in ('sort_lines','unique_lines'):
        source=s.splitlines();out=value.splitlines()
        if kind=='sort_lines':passed=sorted(source)==out
        else:passed=len(out)==len(set(source)) and set(out)==set(source) and [source.index(x) for x in out]==sorted(source.index(x) for x in out)
    else:passed=value.casefold()==s.casefold() and value==(value.upper() if kind=='uppercase' else value.lower())
    return {'passed':passed,'method':'Independent literal-content count/transformation checks; no language-model confidence'}


def code_output(prompt):
    """Interpret ONLY print(len(LITERAL)) / print(bool(LITERAL)); never execute supplied code."""
    import ast
    from .mathtools import ParseError
    match=re.search(r'print\s*\((.*)\)\s*`*\s*(?:output)?\s*[?.]?\s*$',prompt)
    if not match or len(match[1])>2000:raise ParseError('Unsupported literal code-output question')
    try:
        tree=ast.parse(match[1],mode='eval')
        if sum(1 for _ in ast.walk(tree))>100:raise ValueError()
        call=tree.body
        if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.func.id not in ('len','bool') or len(call.args)!=1 or call.keywords:raise ValueError()
        value=ast.literal_eval(call.args[0])
        if not isinstance(value,(str,list,dict,tuple,set,int,float,bool,type(None))):raise ValueError()
        result=len(value) if call.func.id=='len' else bool(value)
    except (SyntaxError,ValueError,TypeError,RecursionError):raise ParseError('Only bounded literal len/bool expressions are supported; no code is executed')
    return {'operation':'code_output','params':{'kind':call.func.id,'literal_source':ast.get_source_segment(match[1],call.args[0])},'value':result,'formatted':str(result),'steps':['Static interpretation of one whitelisted operation on a literal; supplied code was not executed.']}


def verify_code_output(result):
    import ast
    value=ast.literal_eval(result['params']['literal_source']);kind=result['params']['kind']
    if kind=='len':expected=sum(1 for _ in value)
    elif isinstance(value,(str,list,dict,tuple,set)):expected=any(True for _ in value)
    else:expected=value is not None and value!=0 and value is not False
    return {'passed':result['value']==expected,'method':'Independent literal cardinality/truthiness invariant; no generated-code execution'}
