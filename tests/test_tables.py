import sqlite3
import pytest
from basicrag.tables.extractor import RawTable
from basicrag.tables.profile import profile, parse_number
from basicrag.tables.catalog import TableCatalog
from basicrag.tables.query import TableQuery, Filter, compile_query, execute, QueryRejected

class Fake:
    def embed_query(self,text): return [float('revenue' in text.lower()),1.0]
    def embed_documents(self,texts): return [self.embed_query(t) for t in texts]

def sample():
    return RawTable(['Year','Employee ID','Revenue (INR crore)','Region'],[['2025','001','120','North'],['2025','002','80','South']],[3],'Regional revenue')

def test_profile():
    p=profile(sample())
    assert p['has_quantitative_data']
    assert [c['role'] for c in p['columns']]==['temporal','identifier','measure','dimension']
    assert str(parse_number('1,23,456.20'))=='123456.20'
    assert parse_number('1,23') is None
    assert not profile(RawTable(['Employee ID'],[['001'],['002']],[1]))['has_quantitative_data']

def test_catalog(tmp_path):
    db=sqlite3.connect(':memory:'); db.row_factory=sqlite3.Row
    c=TableCatalog(db,tmp_path,Fake())
    c.replace('report.pdf',[sample(),RawTable(['Employee ID'],[['001']],[1],'Directory')])
    for strategy in ('bm25','dense','hybrid'):
        hits=c.search('revenue',quantitative=True,strategy=strategy)
        assert len(hits)==1
        ident=hits[0]['id']
        assert c.raw(ident)['rows'][0][1]=='001'
        assert (tmp_path/ident/'table.csv').exists()
    c.invalidate('report.pdf'); assert not c.search('revenue')

def test_query_validation():
    meta=profile(sample()); meta['pages']=[3]
    plan=TableQuery(table_id='x',operation='sum',column='revenue_inr_crore',filters=[Filter(column='year',operator='eq',value='2025')])
    sql,params=compile_query(plan,meta)
    assert 'SUM("revenue_inr_crore")' in sql and params==['2025']
    for col in ('employee_id','bad"; DROP TABLE data;--'):
        with pytest.raises(QueryRejected): compile_query(plan.model_copy(update={'column':col}),meta)
    with pytest.raises(QueryRejected): compile_query(plan,dict(meta,has_total_rows=True))

def test_duckdb_execution(tmp_path):
    pytest.importorskip('duckdb')
    db=sqlite3.connect(':memory:'); db.row_factory=sqlite3.Row
    c=TableCatalog(db,tmp_path,Fake()); c.replace('report.pdf',[sample()]); ident=c.search('revenue')[0]['id']
    result=execute(c,TableQuery(table_id=ident,operation='sum',column='revenue_inr_crore'))
    assert parse_number(result['rows'][0][0])==200
    assert result['pages']==[3]
