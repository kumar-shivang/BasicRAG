from typing import Literal
from pydantic import BaseModel, Field
from .profile import parse_number, MISSING

class Filter(BaseModel):
    column: str
    operator: Literal['eq','ne','gt','gte','lt','lte']
    value: str

class TableQuery(BaseModel):
    table_id: str
    operation: Literal['select','sum','avg','min','max','count']
    column: str | None = None
    columns: list[str] = Field(default_factory=list,max_length=30)
    filters: list[Filter] = Field(default_factory=list,max_length=20)
    group_by: list[str] = Field(default_factory=list,max_length=5)

class QueryRejected(ValueError): pass

def quote(name): return '"'+name.replace('"','""')+'"'

def compile_query(plan, meta):
    cols={c['name']:c for c in meta['columns']}
    def get(name):
        if name not in cols: raise QueryRejected(f'Unknown column: {name}')
        return cols[name]
    if not meta['pages']: raise QueryRejected('No source provenance')
    for name in plan.columns+plan.group_by: get(name)
    if len(set(plan.group_by))!=len(plan.group_by): raise QueryRejected('Duplicate grouping')
    op=plan.operation
    if op=='select':
        if plan.group_by or plan.column: raise QueryRejected('Invalid select plan')
        expr=', '.join(map(quote,plan.columns or list(cols)))
    else:
        if plan.columns: raise QueryRejected('Use group_by for aggregation')
        if meta['has_total_rows']: raise QueryRejected('Possible subtotal rows: aggregation blocked')
        if op=='count':
            if plan.column is not None: raise QueryRejected('v0 count means row count')
            agg='COUNT(*)'
        else:
            c=get(plan.column)
            if c['role']!='measure': raise QueryRejected('Not a recognized quantitative measure')
            if c['missing_count']: raise QueryRejected('Measure has missing values; cannot silently ignore them')
            if op=='sum' and not c['additive_candidate']: raise QueryRejected('Measure not recognized as additive')
            agg=f'{op.upper()}({quote(plan.column)})'
        expr=', '.join([*map(quote,plan.group_by),agg+' AS "result"'])
    where=[]; params=[]
    for f in plan.filters:
        c=get(f.column); val=f.value
        if c['type']=='decimal':
            val=parse_number(val)
            if val is None: raise QueryRejected('Invalid numeric filter')
        elif f.operator not in ('eq','ne'): raise QueryRejected('Only equality filters on text columns')
        where.append(f'{quote(f.column)} '+{'eq':'=','ne':'<>','gt':'>','gte':'>=','lt':'<','lte':'<='}[f.operator]+' ?'); params.append(val)
    sql='SELECT '+expr+' FROM data'
    if where: sql+=' WHERE '+' AND '.join(where)
    if plan.group_by: sql+=' GROUP BY '+', '.join(map(quote,plan.group_by))+' ORDER BY '+', '.join(map(quote,plan.group_by))
    return sql,params

def execute(catalog, plan, max_rows=200):
    import duckdb
    meta=catalog.describe(plan.table_id); raw=catalog.raw(plan.table_id)
    sql,params=compile_query(plan,meta)
    cols=meta['columns']
    with duckdb.connect(':memory:',config={'enable_external_access':'false','threads':'2'}) as conn:
        conn.execute('CREATE TABLE data ('+', '.join(quote(c['name'])+(' DECIMAL(38,10)' if c['type']=='decimal' else ' VARCHAR') for c in cols)+')')
        rows=[tuple(parse_number(v) if c['type']=='decimal' else str(v) for c,v in zip(cols,r,strict=True)) for r in raw['rows']]
        if rows: conn.executemany('INSERT INTO data VALUES ('+', '.join('?' for _ in cols)+')',rows)
        cursor=conn.execute(sql,params); headers=[c[0] for c in cursor.description]; data=cursor.fetchmany(max_rows+1)
    if len(data)>max_rows: raise QueryRejected('Result exceeds row budget; narrow query')
    return {'id':'table:'+plan.table_id,'table_id':plan.table_id,'doc':meta['doc'],'pages':meta['pages'],'sql':sql,'parameters':[str(p) for p in params],'columns':headers,'rows':[[str(v) if v is not None else None for v in r] for r in data],'validation_status':meta['validation_status'],'warnings':meta['warnings'],'unit':next((c['unit'] for c in cols if c['name']==plan.column),None),'scope':'one extracted table; not verified against PDF pixels'}
