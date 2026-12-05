import json

import pytest

pytest.importorskip('langgraph')
pytest.importorskip('langchain_core')
pytest.importorskip('langchain_text_splitters')
from langchain_core.messages import AIMessage, ToolMessage

from basicrag.providers import Decision
from basicrag.decision import D1DecisionModel
from basicrag.grounding import ComparisonSide, comparison_window, requested_date_is_supported
from basicrag.sandbox import INLINE_CHARS, ResultSandbox, serialize
from basicrag import workflow
from basicrag.workflow import build_graph


class Corpus:
    def catalog(self):
        return ['report']

    def search(self, query):
        return [{'id': 'a', 'doc': 'report', 'page': 1, 'text': 'Invoice A'}]

    def semantic(self, query):
        return [{'id': 'b', 'doc': 'report', 'page': 2, 'text': 'Payment details'}]

    def hybrid(self, query, k=8):
        return (self.search(query) + self.semantic(query))[:k]


class Decisions:
    def route(self, question, catalog):
        return Decision(mode='semantic', confidence=1)

    def assess(self, question, evidence):
        pytest.fail('The todo workflow must not invoke the binary evidence gate')


class Planner:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.bound = []
        self.observed = []

    def bind_tools(self, tools):
        self.bound.append({tool.name for tool in tools})
        return self

    def invoke(self, messages):
        self.observed.append(messages)
        calls = next(self.turns)
        return AIMessage(content='', tool_calls=[
            {'name': name, 'args': args, 'id': f'{len(self.observed)}-{i}'}
            for i, (name, args) in enumerate(calls)
        ])


class Generator:
    def invoke(self, messages):
        self.input = json.loads(messages[-1][1])
        return AIMessage(content='Invoice A [report, p. 1]')


def todo(status='pending'):
    return ('write_todos', {'items': [{'task': 'Find the invoice', 'status': status,
                                     'sources': [{'doc': 'report', 'page': 1}] if status == 'completed' else []}]})


@pytest.mark.parametrize('claims, missing, expected, checked', [
    ([
        {'text': 'The invoice is A.', 'sources': ['E1.1']},
        {'text': 'It was paid yesterday.', 'sources': ['E2.1']},
        {'text': 'The balance was $10.', 'sources': ['E2.2']},
        {'text': 'The due date was 2025.', 'sources': ['E1.1', 'E42.1']},
    ], [], 'The invoice is A. [report, p. 1]\n\nThe retrieved sources do not establish the remaining details.',
        ['The invoice is A.', 'It was paid yesterday.']),
    ([
        {'text': 'The invoice is A.', 'sources': ['E1.1']},
    ], ['when it was paid', 'the report was forged'],
        'The invoice is A. [report, p. 1]\n\nThe retrieved sources do not establish “when it was paid”.',
        ['The invoice is A.']),
    ([
        {'text': 'It was paid yesterday.', 'sources': ['E2.1']},
    ], [], 'The retrieved sources do not establish an answer to this question.', ['It was paid yesterday.']),
])
def test_answer_only_emits_located_and_verified_claims(claims, missing, expected, checked):
    class GroundedGenerator:
        def invoke(self, messages, *, format):
            assert 'claims' in format['properties']
            assert json.loads(messages[-1][1])['evidence'][0]['excerpts'] == {'E1.1': 'Invoice A'}
            return AIMessage(content=json.dumps({'claims': claims, 'complete': not missing, 'missing': missing}))

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            calls.append(claim)
            assert question == 'Find the invoice and when it was paid'
            assert sources[0]['doc'] == 'report'
            assert sources[0]['quote'] in sources[0]['passage']
            return claim == 'The invoice is A.'

    calls = []
    planner = Planner([todo()], [todo('completed')])
    result = build_graph(Corpus(), GroundedDecisions(), GroundedGenerator(), agent_model=planner).invoke(
        {'question': 'Find the invoice and when it was paid'},
    )

    assert calls == checked
    assert result['answer'] == expected
    assert result['citations'] == ([{'doc': 'report', 'page': 1}] if 'p. 1' in expected else [])
    if 'p. 1' in expected:
        assert result['verified_claims'][0]['sources'][0]['quote'] == 'Invoice A'


def test_repair_keeps_verified_claims_and_checks_every_replacement():
    first = [
        {'text': 'The invoice is A.', 'sources': ['E1.1']},
        {'text': 'The payment was logged on Friday.', 'sources': ['E2.1']},
    ]
    second = [
        *first,
        {'text': 'The report includes payment details.', 'sources': ['E2.1']},
        {'text': 'The balance was $20.', 'sources': ['E9.1']},
    ]
    drafts = iter([first, second])
    checked = []

    class GroundedGenerator:
        def invoke(self, messages, *, format):
            return AIMessage(content=json.dumps({'claims': next(drafts), 'complete': True, 'missing': []}))

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            checked.append(claim)
            return claim in ('The invoice is A.', 'The report includes payment details.')

    planner = Planner([todo()], [todo('completed')])
    result = build_graph(Corpus(), GroundedDecisions(), GroundedGenerator(), agent_model=planner).invoke(
        {'question': 'Find the invoice and its payment details'},
    )

    assert [claim['text'] for claim in result['verified_claims']] == [
        'The invoice is A.', 'The report includes payment details.',
    ]
    assert checked == [
        'The invoice is A.', 'The payment was logged on Friday.', 'The report includes payment details.',
    ]
    assert result['citations'] == [{'doc': 'report', 'page': 1}, {'doc': 'report', 'page': 2}]
    assert 'Friday' not in result['answer']
    assert '$20' not in result['answer']


def test_recorded_fact_survives_an_empty_draft():
    class EmptyGenerator:
        def invoke(self, messages, *, format):
            facts = json.loads(messages[-1][1])['verified_facts']
            assert facts == ['The invoice is A.']
            return AIMessage(content='{"claims":[],"complete":true,"missing":[]}')

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            return claim == 'The invoice is A.' and sources[0]['quote'] == 'Invoice A'

    planner = Planner(
        [('search_bm25', {'query': 'invoice'})],
        [('record_evidence', {'doc': 'report', 'page': 1, 'quote': 'Invoice A',
                              'fact': 'The invoice is A.', 'todo_id': 'initial'})],
        [('write_todos', {'items': [{'id': 'initial', 'task': 'Find invoice', 'status': 'completed'}]})],
    )
    result = build_graph(Corpus(), GroundedDecisions(), EmptyGenerator(), agent_model=planner).invoke(
        {'question': 'Find invoice'},
    )
    assert result['answer'] == 'The invoice is A. [report, p. 1]'
    assert result['todos'][0]['status'] == 'completed'
    assert result['verified_claims'][0]['sources'][0]['quote'] == 'Invoice A'
    assert 'grounding:record_verified' in result['trace']
    assert 'grounding:included:1' in result['trace']


def test_rejected_paraphrase_can_keep_a_verified_exact_quote():
    class GroundedGenerator:
        def invoke(self, messages, *, format):
            return AIMessage(content=json.dumps({'claims': [
                {'text': 'The invoice is B.', 'sources': ['E1.1'], 'quote': 'Invoice A'},
                {'text': 'Unrelated payment terms.', 'sources': ['E2.1'], 'quote': 'invented quote'},
            ], 'complete': False, 'missing': []}))

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            return False

        def verify_excerpt(self, question, source):
            return source['quote'] == 'Invoice A'

    planner = Planner([todo()], [todo('completed')])
    result = build_graph(Corpus(), GroundedDecisions(), GroundedGenerator(), agent_model=planner).invoke(
        {'question': 'Which invoice is listed?'},
    )
    assert result['verified_claims'][0]['text'] == '“Invoice A”'
    assert result['citations'] == [{'doc': 'report', 'page': 1}]
    assert 'Invoice B' not in result['answer']
    assert 'invented quote' not in result['answer']


def test_a_quotation_cannot_bypass_the_writing_date_guard():
    class DateCorpus(Corpus):
        def search(self, query):
            return [{'id': 'a', 'doc': 'report', 'page': 1, 'text': 'WAR AND PEACE 1864–1869. Parts IX to XI.'}]

    class GroundedGenerator:
        def invoke(self, messages, *, format):
            return AIMessage(content=json.dumps({'claims': [
                {'text': 'It was written in 1864–1869.', 'sources': ['E1.1'], 'quote': 'WAR AND PEACE 1864–1869'},
            ], 'complete': True, 'missing': []}))

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            pytest.fail('A bare date range must fail before the model can approve it.')

        def verify_excerpt(self, question, source):
            pytest.fail('A bare date range cannot qualify as an exact answer.')

    planner = Planner([todo()], [todo('completed')])
    result = build_graph(DateCorpus(), GroundedDecisions(), GroundedGenerator(), agent_model=planner).invoke(
        {'question': 'In which years was War and Peace written?'},
    )
    assert result['citations'] == []
    assert result['verified_claims'] == []


def test_incomplete_comparison_recovers_each_source_before_drafting_a_contrast():
    class PairCorpus(Corpus):
        def search(self, query):
            return [{'id': 'a', 'doc': 'alpha.pdf', 'page': 1, 'text': 'Alpha saves disk space.'}]

        def semantic(self, query):
            return [{'id': 'b', 'doc': 'beta.pdf', 'page': 2, 'text': 'Beta reduces processing time.'}]

    class GroundedGenerator:
        def invoke(self, messages, *, format):
            payload = json.loads(messages[-1][1])
            if 'sides' in format['properties']:
                return AIMessage(content='{"sides":[]}')
            if 'excerpt' in format['properties']:
                snippet = payload['evidence'][0]['excerpts']
                return AIMessage(content=json.dumps({
                    'excerpt': next(iter(snippet)), 'quote': next(iter(snippet.values())),
                }))
            if payload['verified_facts']:
                assert set(payload['verified_facts']) == {'“Alpha saves disk space.”', '“Beta reduces processing time.”'}
                return AIMessage(content=json.dumps({'claims': [
                    {'text': 'Alpha saves space while Beta saves time.', 'sources': ['E1.1', 'E2.1'],
                     'section': 'comparison'},
                ], 'complete': True, 'missing': []}))
            return AIMessage(content='{"claims":[],"complete":false,"missing":[]}')

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            return {source['doc'] for source in sources} == {'alpha.pdf', 'beta.pdf'}

        def verify_excerpt(self, question, source):
            return source['quote'].startswith(('Alpha saves', 'Beta reduces'))

    planner = Planner([], [])
    result = build_graph(PairCorpus(), GroundedDecisions(), GroundedGenerator(), max_rounds=1,
                         agent_model=planner).invoke({'question': 'Compare Alpha and Beta'})
    assert 'Alpha saves space while Beta saves time.' in result['answer']
    assert result['answer'].count('p. 1') == result['answer'].count('p. 2') == 2
    assert result['trace'].count('grounding:comparison_quote_verified') == 2


@pytest.mark.parametrize('recover_beta', [False, True])
def test_comparison_searches_and_verifies_each_side_separately(recover_beta):
    searches, checks = [], []

    class PairCorpus(Corpus):
        def catalog(self):
            return ['alpha.pdf', 'beta.pdf']

        def hybrid(self, query, k=8, *, document_id=None, diversify=False):
            searches.append((query, document_id))
            if query == 'Alpha disk storage' and document_id == 'alpha.pdf':
                return [{'doc': 'alpha.pdf', 'page': 5, 'text': 'Alpha saves disk space.'}]
            if query == 'Beta processing' and recover_beta:
                return [
                    {'doc': 'beta.pdf', 'page': 2, 'text': 'Beta only appears in the index.'},
                    {'doc': 'beta.pdf', 'page': 4, 'text': 'Beta was mentioned in a separate study.'},
                    {'doc': 'beta.pdf', 'page': 3, 'text': 'Beta processes independent tasks in parallel.'},
                ]
            return [{'doc': 'beta.pdf', 'page': 2, 'text': 'Beta only appears in the index.'}]

    class GroundedGenerator:
        def invoke(self, messages, *, format):
            payload = json.loads(messages[-1][1])
            if 'sides' in format['properties']:
                return AIMessage(content=json.dumps({'sides': [
                    {'subject': 'Alpha', 'question': 'Compare how Alpha and Beta improve efficiency.',
                     'query': 'Alpha disk storage', 'document': 'alpha.pdf'},
                    {'subject': 'Beta', 'question': 'How does Beta improve efficiency?',
                     'query': 'Beta processing', 'document': 'beta.pdf'},
                ]}))
            if 'excerpts' in format['properties']:
                snippet = payload['evidence'][0]['excerpts']
                return AIMessage(content=json.dumps({'excerpts': ['E999.1', next(iter(snippet))]}))
            return AIMessage(content='{"claims":[],"complete":false,"missing":[]}')

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            return False

        def verify_excerpt(self, question, source):
            checks.append((question, source['doc'], source['page']))
            return source['page'] in (3, 5)

    graph = build_graph(PairCorpus(), GroundedDecisions(), GroundedGenerator(), max_rounds=1,
                        agent_model=Planner([], []))
    result = graph.invoke({'question': 'Compare how Alpha and Beta improve efficiency.'})

    assert ('Alpha disk storage', 'alpha.pdf') in searches
    assert ('Beta processing', 'beta.pdf') in searches
    expected = [
        ('What do the sources establish about Alpha in relation to Alpha disk storage?', 'alpha.pdf', 5),
        ('How does Beta improve efficiency?', 'beta.pdf', 2),
    ]
    if recover_beta:
        expected.extend([
            ('How does Beta improve efficiency?', 'beta.pdf', 4),
            ('How does Beta improve efficiency?', 'beta.pdf', 3),
        ])
        assert '“Beta processes independent tasks in parallel.” [beta.pdf, p. 3]' in result['answer']
        assert 'grounding:comparison_retry' in result['trace']
    else:
        assert 'do not establish the requested details for “Beta”' in result['answer']
    assert checks == expected
    assert '“Alpha saves disk space.” [alpha.pdf, p. 5]' in result['answer']
    assert 'appears in the index' not in result['answer']


@pytest.mark.parametrize('beta_supported', [False, True])
def test_comparison_answer_uses_verified_facts_from_multiple_windows(beta_supported):
    question = 'Compare how Alpha and Beta improve efficiency.'
    payload = workflow.answer_payload(question, 'compare', [
        {'doc': 'alpha.pdf', 'page': 2, 'text': 'Alpha skips duplicate blocks. This reduces its disk use.'},
        {'doc': 'alpha.pdf', 'page': 3, 'text': 'Alpha also reuses a shared cache.'},
        {'doc': 'beta.pdf', 'page': 4, 'text': 'Beta caches every result.' if beta_supported else 'pne I2 143.44 27 see _'},
    ], [])
    sides = [(ComparisonSide(subject='Alpha', question='How does Alpha improve efficiency?', query='Alpha'), ['E1', 'E2']),
             (ComparisonSide(subject='Beta', question='How does Beta improve efficiency?', query='Beta'), ['E3'])]
    checked = []

    class Model:
        def invoke(self, messages, *, format):
            data = json.loads(messages[-1][1])
            if 'claims' in format['properties']:
                assert 'Beta caches every result.' in data['verified_facts']
                return AIMessage(content=json.dumps({'claims': [
                    {'text': 'Both skip duplicate blocks.', 'sources': ['E1.1', 'E2.1'], 'section': 'comparison'},
                    {'text': 'Alpha skips duplicates, while Beta caches results.', 'sources': ['E1.1', 'E3.1'],
                     'section': 'comparison'},
                ], 'complete': True, 'missing': []}))
            windows = data['windows']
            marker = windows[0]['id']
            facts = {
                'E1': [{'window': 'E1', 'aspect': 'effect', 'fact': 'Skipping duplicate blocks reduces Alpha’s disk use.'},
                       {'window': 'E3', 'aspect': 'effect', 'fact': 'Beta saves disk space.'}],
                'E2': [{'window': 'E2', 'aspect': 'mechanism', 'fact': 'Alpha reuses a shared cache.'}],
                'E3': [{'window': 'E3', 'aspect': 'mechanism', 'fact': 'Beta caches every result.'}],
            }
            return AIMessage(content=json.dumps({'facts': facts[marker]}))

    def verify(side_question, fact, source):
        checked.append((side_question, source['page']))
        return 'unsupported' if source['page'] == 4 and not beta_supported else 'supported'

    result = workflow.generate_grounded(Model(), payload, lambda *args: True, lambda *args: False,
                                         comparison_sides=sides, verify_comparison_fact=verify)
    assert checked == [('How does Alpha improve efficiency?', 2), ('How does Alpha improve efficiency?', 3),
                       ('How does Beta improve efficiency?', 4)]
    assert 'Skipping duplicate blocks reduces Alpha’s disk use. [alpha.pdf, p. 2]' in result['answer']
    assert 'Alpha reuses a shared cache. [alpha.pdf, p. 3]' in result['answer']
    if beta_supported:
        assert 'Alpha skips duplicates, while Beta caches results.' in result['answer']
        assert 'Both skip duplicate blocks.' not in result['answer']
    else:
        assert 'requested details for “Beta”' in result['answer']
        assert 'Beta caches every result' not in result['answer']


def test_comparison_window_prioritizes_mechanism_and_effect_over_introduction():
    text = ('Alpha is a tool. The first version was published in May. '
            'This chapter covers the project history. '
            'Independent jobs run in parallel. This reduces runtime and resource use.')
    window = comparison_window(text, 'How does Alpha improve data efficiency?')
    assert 'Independent jobs run in parallel. This reduces runtime' in window
    assert 'published in May' not in window


def test_verified_runtime_reduction_answers_one_efficiency_dimension(monkeypatch):
    model = D1DecisionModel('unused')
    calls = iter([('supported', .9)])
    monkeypatch.setattr(model, '_choose', lambda *args: next(calls))
    fact = 'Alpha runs independent steps in parallel to reduce runtime.'
    assert model.verify_comparison_fact('How does Alpha improve storage and data efficiency?', fact,
                                        {'doc': 'alpha', 'subject': 'Alpha', 'passage': fact}) == 'supported'


@pytest.mark.parametrize('source_supported, aspect_answers, expected', [
    (True, True, 'supported'),
    (True, False, 'irrelevant'),
    (False, True, 'unsupported'),
])
def test_comparison_rechecks_source_supported_fact_against_a_narrow_aspect(
    monkeypatch, source_supported, aspect_answers, expected,
):
    model = D1DecisionModel('unused')
    calls = []
    fact = 'The service converts experiment metadata from tabular records to a named format.'

    def choose(state, name, instructions, criteria):
        calls.append((name, state))
        return {
            'comparison_fact_support': ('supported' if source_supported else 'unsupported', .9),
            'comparison_fact_relevance': ('irrelevant', .8),
            'comparison_fact_aspect': ('answers' if aspect_answers else 'does_not_answer', .9),
        }[name]

    monkeypatch.setattr(model, '_choose', choose)
    result = model.verify_comparison_fact(
        'How is data structured in healthcare systems?', fact,
        {'doc': 'study.pdf', 'subject': 'healthcare systems', 'passage': fact},
    )
    assert result == expected
    assert [name for name, _ in calls] == (
        ['comparison_fact_support', 'comparison_fact_relevance', 'comparison_fact_aspect']
        if source_supported else ['comparison_fact_support']
    )
    if source_supported:
        assert 'format' in calls[-1][1]['aspect_question']
        assert calls[-1][1]['verified_fact'] == fact


@pytest.mark.parametrize('broad_confidence, expected', [(.51, 'supported'), (.82, 'irrelevant')])
def test_narrow_aspect_can_resolve_an_uncertain_general_rejection(monkeypatch, broad_confidence, expected):
    model = D1DecisionModel('unused')
    choices = iter([('supported', .9), ('irrelevant', broad_confidence), ('answers', .708)])
    monkeypatch.setattr(model, '_choose', lambda *args: next(choices))
    fact = 'The service converts experiment metadata from tabular records to a named format.'
    assert model.verify_comparison_fact(
        'How is data structured in healthcare systems?', fact,
        {'doc': 'study.pdf', 'subject': 'healthcare systems', 'passage': fact},
    ) == expected


@pytest.mark.parametrize('requirement', [
    'does not require matched controls', 'works without matched controls', 'works without requiring control data',
])
def test_avoiding_an_input_answers_data_efficiency_only_for_the_named_subject(monkeypatch, requirement):
    model = D1DecisionModel('unused')
    monkeypatch.setattr(model, '_choose', lambda state, name, *args: {
        'comparison_fact_support': ('supported', .9),
        'comparison_fact_relevance': ('irrelevant', .9),
    }[name])
    question = 'How does Alpha handle data and compute efficiency?'
    source = {'doc': 'comparison.pdf', 'subject': 'Alpha', 'passage': f'Alpha {requirement}.'}
    assert model.verify_comparison_fact(question, source['passage'], source) == 'supported'
    source['passage'] = f'Beta {requirement}.'
    assert model.verify_comparison_fact(question, source['passage'], source) == 'irrelevant'


@pytest.mark.parametrize('claim, passage, supported', [
    ('The book was written from 1864 to 1869.', 'WAR AND PEACE 1864-1869. Parts IX, X and XI.', False),
    ('The book was published from 1864 to 1869.', 'The book was written from 1864 to 1869.', False),
    ('The book was written from 1864 to 1869.', 'Tolstoy wrote the book between 1864 and 1869.', True),
    ('The book was written from 1864 to 1869.', 'The book was written in 1864. The edition dates from 1869.', False),
])
def test_document_dates_must_describe_the_requested_event(claim, passage, supported):
    question = "In which years was 'War and Peace' written?"
    assert requested_date_is_supported(question, claim, [{'passage': passage}]) is supported


@pytest.mark.parametrize('initial_status', ['pending', 'in_progress'])
def test_todos_can_be_updated_after_retrieval(initial_status):
    planner = Planner(
        [('search_bm25', {'query': 'invoice'})],
        [todo(initial_status)],
        [(name, {'query': 'invoice'}) for name in ('search_bm25', 'search_dense', 'search_hybrid')],
        [todo('completed')],
    )
    generator = Generator()

    result = build_graph(Corpus(), Decisions(), generator, agent_model=planner).invoke({'question': 'Find invoice'})

    assert {'write_todos', 'search_bm25'} <= planner.bound[0]
    assert '"id": "initial"' in planner.observed[0][0].content
    created = next(m for m in planner.observed[2] if isinstance(m, ToolMessage) and m.name == 'write_todos')
    assert json.loads(created.content)['items'][0]['status'] == 'pending'
    assert result['trace'][:3] == ['route:semantic', 'search_bm25', 'initial_search']
    assert result['trace'][-4:] == ['search_bm25', 'search_dense', 'search_hybrid', 'write_todos']
    assert result['todos'][0]['status'] == 'completed'
    assert 'Invoice A' in result['answer']
    assert {entry['text'] for entry in generator.input['evidence']} == {'Invoice A', 'Payment details'}


def test_large_result_can_be_read_after_an_invalid_file_request():
    class LargeCorpus(Corpus):
        def search(self, query):
            return [
                {'doc': 'report', 'page': page, 'text': f'page {page} ' + 'x' * 650}
                for page in range(1, 11)
            ]

    planner = Planner(
        [todo()],
        [('search_bm25', {'query': 'invoice'})],
        [('read_result', {'file_id': '../../etc/passwd'})],
        [('read_result', {'file_id': 'result-1', 'start_line': 10, 'line_count': 1})],
        [todo('blocked')],
    )
    generator = Generator()

    result = build_graph(LargeCorpus(), Decisions(), generator, agent_model=planner).invoke({'question': 'Find invoice'})

    messages = {message.tool_call_id: json.loads(message.content)
                for message in planner.observed[-1] if isinstance(message, ToolMessage)}
    assert messages['2-0']['file_id'] == 'result-1'
    assert messages['2-0']['line_count'] == 10
    assert messages['2-0']['excerpts'][0]['page'] == 1
    assert 'error' in messages['3-0']
    assert messages['4-0']['items'][0]['page'] == 10
    assert generator.input['evidence'][0]['page'] == 10
    assert generator.input['todos'][0]['status'] == 'blocked'
    assert 'Invoice A' in result['answer']


def test_page_spill_returns_the_relevant_excerpt_without_requiring_a_second_read():
    class LongPage(Corpus):
        def read(self, doc, page):
            padding = 'irrelevant text ' * 400
            return [{'doc': doc, 'page': page, 'text': padding + 'The invoice was settled Monday.'}]

    planner = Planner([todo()], [('read_page', {'document_id': 'report', 'page': 8})], [todo('completed')])
    generator = Generator()
    build_graph(LongPage(), Decisions(), generator, agent_model=planner).invoke(
        {'question': 'When was the invoice settled?'},
    )
    message = next(m for m in planner.observed[-1] if isinstance(m, ToolMessage) and m.name == 'read_page')
    result = json.loads(message.content)
    assert result['file_id'] == 'result-1'
    assert result['excerpts'][0]['page'] == 8
    assert result['excerpts'][0]['start_line'] > 1
    assert 'The invoice was settled Monday.' in result['excerpts'][0]['text']
    assert len(message.content) <= INLINE_CHARS
    assert any('The invoice was settled Monday.' in item['text'] for item in generator.input['evidence'])


def test_result_file_pages_are_bounded_and_preserve_large_json(tmp_path):
    sandbox = ResultSandbox(tmp_path)
    original = {'rows': [{'amount': i, 'label': 'data ' * 50} for i in range(60)]}
    ref = sandbox.save('query_table', original)
    fragments = []
    line = 1
    while line is not None:
        page = sandbox.read(ref['file_id'], start_line=line, line_count=8)
        assert len(serialize(page)) <= INLINE_CHARS
        assert page['source_tool'] == 'query_table'
        assert page['next_line'] is None or page['next_line'] > line
        fragments.extend(item['text'] for item in page['items'])
        line = page['next_line']
    assert json.loads(''.join(fragments)) == original


def test_query_temp_files_are_removed_when_planner_fails(monkeypatch, tmp_path):
    temporary_directory = workflow.TemporaryDirectory
    monkeypatch.setattr(workflow, 'TemporaryDirectory', lambda **kwargs: temporary_directory(dir=tmp_path, **kwargs))

    class FailingPlanner(Planner):
        def invoke(self, messages):
            if len(self.observed) == 2:
                assert next(tmp_path.glob('*/result-1')).is_file()
                raise RuntimeError('Planner interrupted')
            return super().invoke(messages)

    class LargeCorpus(Corpus):
        def search(self, query):
            return [{'doc': 'report', 'page': 1, 'text': 'x' * 5000}]

    planner = FailingPlanner([todo()], [('search_bm25', {'query': 'invoice'})])
    with pytest.raises(RuntimeError, match='Planner interrupted'):
        build_graph(LargeCorpus(), Decisions(), Generator(), agent_model=planner).invoke({'question': 'Find invoice'})
    assert not list(tmp_path.iterdir())


def test_sandbox_accepts_an_oversized_line_count(tmp_path):
    sandbox = ResultSandbox(tmp_path)
    ref = sandbox.save('search_bm25', [{'doc': 'book', 'page': 1, 'text': 'a passage'}])
    page = sandbox.read(ref['file_id'], start_line=1, line_count=100)
    assert page['items'][0]['text'] == 'a passage'
    assert page['next_line'] is None


def test_initial_retrieval_covers_todos_even_if_planner_stalls():
    class TopicCorpus(Corpus):
        def hybrid(self, query, k=8):
            if query == 'alpha definition':
                return [{'doc': 'alpha.pdf', 'page': 2, 'text': 'Alpha uses rotating backups.'}]
            if query == 'beta definition':
                return [{'doc': 'beta.pdf', 'page': 3, 'text': 'Beta processes inputs in parallel.'}]
            return []

    planner = Planner(
        [('write_todos', {'items': [
            {'task': 'Find the first mechanism', 'query': 'alpha definition'},
            {'task': 'Find the second mechanism', 'query': 'beta definition'},
        ]})],
        [],
        [],
    )
    generator = Generator()
    build_graph(TopicCorpus(), Decisions(), generator, max_rounds=2, agent_model=planner).invoke(
        {'question': 'Compare Alpha and Beta'},
    )
    assert {item['doc'] for item in generator.input['evidence']} == {'alpha.pdf', 'beta.pdf'}


def test_planner_tool_names_can_have_leading_whitespace():
    planner = Planner(
        [(' write_todos', {'items': [{'task': 'Find invoice', 'status': 'pending'}]})],
        [(' search_bm25', {'query': 'invoice'})],
        [(' write_todos', {'items': [{'task': 'Find invoice', 'status': 'completed',
                                    'sources': [{'doc': 'report', 'page': 1}]}]})],
    )
    generator = Generator()
    result = build_graph(Corpus(), Decisions(), generator, max_rounds=2, agent_model=planner).invoke(
        {'question': 'Find invoice'},
    )
    assert result['todos'][0]['status'] == 'completed'
    assert 'search_bm25' in result['trace']


def test_named_source_gets_scoped_search_and_canonical_citation():
    class NamedCorpus(Corpus):
        def catalog(self):
            return ['/index/scanned lab notebook.pdf', '/index/handbook.pdf']

        def hybrid(self, query, k=8, *, document_id=None, diversify=False):
            if document_id == '/index/scanned lab notebook.pdf':
                return [{'doc': document_id, 'page': 9, 'text': 'The notebook records fitness measurements.'}]
            return [{'doc': '/index/handbook.pdf', 'page': 72, 'text': 'General laboratory practices.'}]

    class CitingGenerator(Generator):
        def invoke(self, messages):
            super().invoke(messages)
            return AIMessage(content='It records fitness measurements [E1]. [E999]')

    planner = Planner([todo()], [], [])
    generator = CitingGenerator()
    result = build_graph(NamedCorpus(), Decisions(), generator, max_rounds=2, agent_model=planner).invoke(
        {'question': 'What measurements are recorded in the lab notebook?'},
    )
    first = generator.input['evidence'][0]
    assert first['doc'] == 'scanned lab notebook.pdf' and first['page'] == 9
    assert 'scanned lab notebook.pdf, p. 9' in result['answer']
    assert 'E999' not in result['answer']


def test_retrieval_workers_use_isolated_queries_under_the_existing_scope_budget():
    class ScopedCorpus(Corpus):
        def __init__(self):
            self.searches = []

        def catalog(self):
            return ['first manual.pdf', 'second manual.pdf']

        def hybrid(self, query, k=8, *, document_id=None, diversify=False):
            self.searches.append((query, document_id))
            return [{'doc': document_id or 'first manual.pdf', 'page': 1, 'text': 'Stored policy.'}]

    class ScopedPlanner(Planner):
        def bind_tools(self, tools):
            if {tool.name for tool in tools} == {'search_scope'}:
                return worker
            return super().bind_tools(tools)

    worker = Planner([('search_scope', {'query': 'backup schedule'})],
                     [('search_scope', {'query': 'retention policy'})])
    question = 'Compare first manual with second manual'
    for enabled in (False, True):
        corpus = ScopedCorpus()
        result = build_graph(corpus, Decisions(), Generator(), max_rounds=1,
                             agent_model=ScopedPlanner([], []), retrieval_workers=enabled).invoke({'question': question})
        assert result['calls'] == 3
        assert corpus.searches == [
            ('backup schedule' if enabled else question, 'first manual.pdf'),
            ('retention policy' if enabled else question, 'second manual.pdf'),
            (question, None),
        ]
    assert len(worker.observed) == 2
    assert 'backup schedule' not in worker.observed[1][-1][1]


def test_comparison_outline_guides_retrieval_and_orders_verified_sections():
    class GroundedGenerator:
        def invoke(self, messages, *, format):
            payload = json.loads(messages[-1][1])
            assert [slot['id'] for slot in payload['outline']] == ['evidence', 'comparison']
            return AIMessage(content=json.dumps({'complete': True, 'missing': [], 'claims': [
                {'text': 'The two entries provide different details.', 'sources': ['E1.1', 'E2.1'],
                 'section': 'comparison'},
                {'text': 'The report lists invoice A.', 'sources': ['E1.1'], 'section': 'evidence'},
            ]}))

    class GroundedDecisions(Decisions):
        def verify_claim(self, question, claim, sources):
            return True

    planner = Planner([todo()], [todo('completed')])
    result = build_graph(Corpus(), GroundedDecisions(), GroundedGenerator(), agent_model=planner).invoke(
        {'question': 'Compare invoice and payment details'},
    )
    assert '"id": "comparison"' in planner.observed[0][0].content
    assert result['answer'].index('Evidence by subject') < result['answer'].index('Comparison')


def test_todo_tool_normalizes_serialized_items_and_empty_slots():
    from basicrag.workflow import write_todos

    items = json.dumps([
        {'task': 'Find the main fact', 'query': ''},
        {'task': ' ', 'query': ''},
    ])
    assert write_todos.invoke({'items': items}) == {
        'items': [{'task': 'Find the main fact', 'status': 'pending'}],
    }


def test_agent_can_search_immediately_and_edits_reset_stale_evidence():
    planner = Planner(
        [('search_bm25', {'query': 'invoice'})],
        [('write_todos', {'items': [{'id': 'initial', 'task': 'Find invoice', 'status': 'completed',
                                    'sources': [{'doc': 'report', 'page': 1}]}]})],
    )
    result = build_graph(Corpus(), Decisions(), Generator(), agent_model=planner).invoke({'question': 'Find invoice'})
    assert 'search_bm25' in result['trace']
    assert result['todos'][0]['status'] == 'completed'
    assert result['todos'][0]['sources'] == [{'doc': 'report', 'page': 1}]

    edited = workflow.merge_todos(result['todos'], [
        {'id': 'initial', 'task': 'Find payment', 'status': 'completed',
         'sources': [{'doc': 'report', 'page': 1}]},
    ], result['evidence'])
    assert edited == [{'id': 'initial', 'task': 'Find payment', 'status': 'pending'}]
