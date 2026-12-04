"""Conservative heuristics: physical type is not semantic role or OCR accuracy."""
import re
from decimal import Decimal, InvalidOperation

MISSING={'','-','—','–','n/a','na','null'}
TOTAL=re.compile(r'^(grand\s+total|sub\s*total|total|overall total)\s*:?$',re.I)
IDENT=re.compile(r'\b(id|identifier|code|serial|sku|zip|postal|phone|account|invoice|reference|number|no)\b',re.I)
TIME=re.compile(r'\b(year|date|month|quarter|period|fy)\b',re.I)
MEASURE=re.compile(r'\b(revenue|sales|amount|cost|price|profit|loss|expense|income|weight|height|temperature|volume|mass|quantity|qty|count|rate|growth|margin|balance|pressure|length|distance|speed|dose|concentration|percentage|percent|value|population|score|yield|area|capacity|duration)\b|%|₹|\$|€',re.I)

def parse_number(value):
    s=str(value).strip().replace('−','-')
    if s.lower() in MISSING: return None
    negative=s.startswith('(') and s.endswith(')')
    if negative: s=s[1:-1].strip()
    # Only unambiguous English-style decimal / western or Indian grouping.
    if not re.fullmatch(r'[+-]?(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d+)?',s): return None
    try:
        n=Decimal(s.replace(',',''))
        if negative: n=-n
        # Fixed precision matches DuckDB storage. Never silently round.
        if n.as_tuple().exponent < -10 or n.adjusted()>=28: return None
        return n
    except InvalidOperation: return None

def profile(table):
    if not table.headers or any(len(r)!=len(table.headers) for r in table.rows):
        raise ValueError('Nonrectangular or headerless table')
    columns=[]; warnings=[]; used=set()
    for i,header in enumerate(table.headers):
        name=re.sub(r'[^a-zA-Z0-9]+','_',header).strip('_').lower() or f'column_{i+1}'
        base=name; suffix=2
        while name in used: name=f'{base}_{suffix}'; suffix+=1
        used.add(name)
        values=[r[i] for r in table.rows if str(r[i]).strip().lower() not in MISSING]
        nums=[parse_number(v) for v in values]
        ratio=sum(n is not None for n in nums)/len(values) if values else 0
        if IDENT.search(header): role='identifier'
        elif TIME.search(header): role='temporal'
        elif MEASURE.search(header) and ratio==1: role='measure'
        elif ratio==1: role='unknown_numeric'
        else: role='dimension'
        unit_match=re.search(r'\(([^()]+)\)',header)
        unit=unit_match.group(1) if unit_match else '%' if '%' in header else None
        additive=role=='measure' and bool(re.search(r'\b(revenue|sales|amount|cost|profit|loss|expense|income|quantity|qty|count|mass|weight|volume)\b',header,re.I)) and not re.search(r'%|rate|margin|average|per\b|price|unit cost|ratio',header,re.I)
        if 0<ratio<1: warnings.append(f'{name}: mixed numeric/text values')
        if role=='unknown_numeric': warnings.append(f'{name}: unresolved numeric semantics')
        columns.append({'name':name,'header':header,'role':role,'type':'decimal' if role=='measure' else 'text','unit':unit,'numeric_ratio':ratio,'additive_candidate':additive,'missing_count':len(table.rows)-len(values)})
    totals=any(TOTAL.fullmatch(str(v).strip()) for r in table.rows for v in r)
    if totals: warnings.append('Potential subtotal/total rows; aggregates blocked')
    if not table.pages: warnings.append('Missing source page provenance')
    return {'columns':columns,'has_quantitative_data':any(c['role']=='measure' for c in columns),'has_total_rows':totals,'warnings':warnings,'validation_status':'heuristic_only'}
