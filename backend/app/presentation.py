"""Task formatting and conservative completeness checks; never changes tool numbers."""
import re

FORMAT = r'''Answer only what was asked, in concise Markdown. Match requested detail.
For comparisons use a title and a GFM table, with subjects as columns and aligned features as rows; omit unsolicited conclusions.
For calculations use explicit LaTeX delimiters \( ... \) inline or \[ ... \] for blocks, never single dollar delimiters (currency stays literal).
Simple arithmetic needs only the calculation and final answer. Longer mathematical or financial calculations may need inputs, formula, substitution, calculation steps and final results.
Use short headings and separate lines for multiple findings. Use tables for structured data. For document questions give a short direct answer and the exact document/section citation; never expose chunk IDs or retrieval scores, and never invent pages.
For charts, images, CSV and multi-tool tasks show requested values, separate findings and requested calculations. Distinguish visual extraction uncertainty from numerical verification.
For audio provide transcription only when requested and separate speakers or actions only when supported. For code use fenced blocks; never claim execution without actual tool evidence.
Preserve verified tool values exactly. Do not claim numerical verification unless a deterministic tool actually ran. Explain useful calculation steps, never private internal reasoning or backend details.
Complete all tables, equations and lists within the token allowance; prioritize the final answer. No filler, repeated information or unsolicited executive summary.'''


def task_tokens(prompt, cap, complexity=None):
    if re.search(r'\b(briefly|brief|short|directly|one or two sentences|one sentence)\b',prompt,re.I) and not re.search(r'\b(code|implement|function|detailed)\b',prompt,re.I):
        return min(cap,256)
    detailed = bool(re.search(r'compare|comparison|each step|explain|verify|probability|derive|analy[sz]e|detailed', prompt, re.I))
    coding = bool(re.search(r'\b(code|implement|function|python|javascript|typescript|sql|algorithm)\b', prompt, re.I))
    if complexity == "simple" and not detailed and not coding:
        return min(cap, 256)
    if complexity == "moderate" and not detailed and not coding:
        return min(cap, 512)
    return min(cap, 3072 if detailed else 1024)


def incomplete(text, finish_reason=None):
    issues = []
    if finish_reason == 'MAX_TOKENS':
        issues.append('output-token limit')
    # Code contents are not prose or mathematics.
    if len(re.findall(r'^\s*```', text, re.M)) % 2:
        issues.append('unclosed code block')
    body = re.sub(r'```[\s\S]*?```|`[^`\n]*`', '', text)
    for left, right in [(r'\(', r'\)'), (r'\[', r'\]')]:
        if body.count(left) != body.count(right):
            issues.append('unclosed equation')
    if body.count('$$') % 2:
        issues.append('unclosed equation')
    rows = [line.strip() for line in body.splitlines()]
    for i, row in enumerate(rows):
        if re.match(r'^\|?\s*:?-{3,}', row) and '|' in row and i:
            cols = len(rows[i-1].strip('|').split('|'))
            data = []
            for r in rows[i+1:]:
                if '|' not in r: break
                data.append(r)
            if not data or any(len(r.strip('|').split('|')) != cols for r in data):
                issues.append('incomplete table')
    if re.search(r'(?:[:,;]|\b(?:and|or|because|which|the)|^\s*(?:[-*]|\d+\.)\s*)\s*$', body, re.I | re.M):
        # Only inspect the final line, not intentionally introduced lists above.
        tail = body.rstrip().split('\n')[-1] if body.strip() else ''
        if re.search(r'(?:[:,;]|\b(?:and|or|because|which|the)|^\s*(?:[-*]|\d+\.))\s*$', tail, re.I):
            issues.append('unfinished sentence or list')
    if body.count('**') % 2:
        issues.append('unclosed bold formatting')
    if not text.strip(): issues.append('empty answer')
    return list(dict.fromkeys(issues))
