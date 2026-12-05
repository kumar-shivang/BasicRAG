"""Draft short cited claims and retain only claims supported by the cited passages."""

import json
import re
from typing import Annotated
from unicodedata import normalize

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from .sandbox import serialize


NO_ANSWER = 'The retrieved sources do not establish an answer to this question.'
PARTIAL_ANSWER = 'The retrieved sources do not establish the remaining details.'


class SourceQuote(BaseModel):
    marker: Annotated[str, StringConstraints(pattern=r'^E[1-9][0-9]*$')]
    quote: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]


class Claim(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=420)]
    sources: Annotated[list[SourceQuote], Field(min_length=1, max_length=3)]


class Draft(BaseModel):
    claims: Annotated[list[Claim], Field(max_length=8)]
    complete: bool


def normalized_quote(text):
    return ' '.join(normalize('NFC', text).split())


def source_text(item):
    if item.get('tool') == 'query_table':
        fields = ('columns', 'rows', 'unit', 'scope', 'warnings', 'validation_status')
        return serialize({field: item[field] for field in fields if field in item})
    return item.get('text', '')


def draft_answer(generator, payload, system, verify_claim):
    passages = payload['evidence']
    by_marker = {item['source_marker']: item for item in passages if 'source_marker' in item}
    payload = {**payload, 'evidence': [
        {**item, 'text': source_text(item)} if item.get('tool') == 'query_table' else item
        for item in passages
    ]}
    prompt = (
        'Return JSON with claims and complete. Each claim is one short factual sentence, '
        'without citations or markup in its text, followed by sources with marker and quote. '
        'Copy a short, exact, contiguous quote per source from its text field. A quote must '
        'contain the fact or relationship you are claiming. Keep the answer concise. Use up to '
        'eight claims and omit unsupported claims. Use multiple sources when a claim depends '
        'on multiple facts. Do not substitute a related date, entity, event, or document for '
        'the requested one. When the cited facts logically establish a comparison, distinguish '
        'your synthesis from what the documents explicitly state. Set complete to false if '
        'any part cannot be established, and use an empty claims list if nothing is supported.'
    )
    response = generator.invoke(
        [('system', system + '\n' + prompt), ('human', serialize(payload))],
        format=Draft.model_json_schema(),
    )
    try:
        draft = json.loads(response.content)
        if not isinstance(draft, dict) or not isinstance(draft.get('claims'), list):
            raise ValueError('Invalid answer structure')
    except (TypeError, ValueError):
        return [], False, ['grounding:invalid_draft']

    accepted, trace = [], []
    claims = draft['claims'][:8]
    complete = draft.get('complete') is True and len(claims) == len(draft['claims'])
    for draft_claim in claims:
        try:
            claim = Claim.model_validate(draft_claim)
        except ValidationError:
            trace.append('grounding:invalid_claim')
            continue
        if re.search(r'[\r\n\[\]<>]', claim.text):
            trace.append('grounding:invalid_claim')
            continue
        sources = []
        for citation in claim.sources:
            item = by_marker.get(citation.marker)
            if item is None:
                break
            passage = normalized_quote(source_text(item))
            quoted = normalized_quote(citation.quote)
            offset = passage.find(quoted) if quoted else -1
            if offset < 0:
                break
            # Include surrounding qualifiers and keep long pages within the verifier's budget.
            context = passage[max(0, offset - 500):offset + len(quoted) + 500]
            sources.append({
                'doc': item['doc'], 'page': item.get('page'), 'pages': item.get('pages'),
                'tool': item.get('tool'), 'quote': quoted, 'passage': context,
            })
        if len(sources) != len(claim.sources):
            trace.append('grounding:quote_not_found')
            continue
        if not verify_claim(payload['question'], claim.text, sources):
            trace.append('grounding:unsupported_claim')
            continue
        accepted.append((claim.text, ', '.join(dict.fromkeys(source.marker for source in claim.sources))))
    return accepted, complete and len(accepted) == len(claims), [*trace, f'grounding:accepted:{len(accepted)}']
