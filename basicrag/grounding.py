"""Resolve answer claims to source excerpts and verify the cited evidence."""

import json
import re
from typing import Annotated
from unicodedata import normalize

from pydantic import BaseModel, Field, StringConstraints, ValidationError

from .sandbox import serialize


NO_ANSWER = 'The retrieved sources do not establish an answer to this question.'
PARTIAL_ANSWER = 'The retrieved sources do not establish the remaining details.'

YEAR = re.compile(r'\b[12][0-9]{3}\b')
DATE_QUESTION = re.compile(r'^\s*(?:when\b|(?:in\s+)?(?:what|which)\s+(?:years?|dates?)\b)', re.I)
DATE_EVENTS = (
    re.compile(r'\b(?:writ(?:e|es|ing|ten)|wrote|draft(?:ed|ing)?|compos(?:e|ed|ing|ition))\b', re.I),
    re.compile(r'\b(?:publish(?:ed|ing)?|publication|print(?:ed|ing)?|releas(?:e|ed|ing))\b', re.I),
)


ExcerptID = Annotated[str, StringConstraints(pattern=r'^E[1-9][0-9]*\.[1-9][0-9]*$')]


class Claim(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=420)]
    sources: Annotated[list[ExcerptID], Field(min_length=1, max_length=4)]


class Draft(BaseModel):
    claims: Annotated[list[Claim], Field(max_length=8)]
    complete: bool
    missing: Annotated[list[str], Field(max_length=3)]


def source_text(item):
    if item.get('tool') == 'query_table':
        fields = ('columns', 'rows', 'unit', 'scope', 'warnings', 'validation_status')
        return serialize({field: item[field] for field in fields if field in item})
    return item.get('text', '')


def index_excerpts(passages):
    supplied, index = [], {}
    for item in passages:
        if 'source_marker' not in item:
            continue
        marker = item['source_marker']
        metadata = {key: item[key] for key in ('doc', 'page', 'pages', 'tool') if key in item}
        passage = ' '.join(normalize('NFC', source_text(item)).split())
        excerpts = {}
        for number, match in enumerate(re.finditer(r'\S+(?:\s+\S+){0,34}', passage), 1):
            excerpt_id = f'{marker}.{number}'
            quote = match.group()
            excerpts[excerpt_id] = quote
            index[excerpt_id] = {
                **metadata, 'marker': marker, 'excerpt_id': excerpt_id, 'quote': quote,
                'passage': passage[max(0, match.start() - 275):match.end() + 275],
            }
        if excerpts:
            supplied.append({**metadata, 'excerpts': excerpts})
    return supplied, index


def requested_date_is_supported(question, claim, sources):
    """A printed year cannot establish an unrelated event in a document's history."""
    years = set(YEAR.findall(claim))
    if not years or not DATE_QUESTION.search(question):
        return True
    events = [event for event in DATE_EVENTS if event.search(question)]
    if len(events) != 1:
        return True
    event = events[0]
    if not event.search(claim):
        return False
    supported_years = {
        year for source in sources for clause in re.split(r'[.!?;]', source['passage'])
        if event.search(clause) for year in YEAR.findall(clause)
    }
    return years <= supported_years


def draft_answer(generator, payload, system, verify_claim):
    supplied, index = index_excerpts(payload['evidence'])
    if not index:
        return [], False, [], ['grounding:no_citable_excerpts']
    payload = {**payload, 'evidence': supplied}
    prompt = (
        'Return JSON with claims and complete. Each claim is one short factual sentence, '
        'without citations or markup in its text, followed by sources, a list of excerpt IDs '
        'such as E2.1. Select only excerpts that establish the fact or relationship you are '
        'claiming. Include adjacent excerpts if a relevant sentence crosses their boundary. '
        'Write one claim per requested fact. For a simple who, what, or when question, one '
        'claim may be enough. Do not include additional context or background unless the '
        'question asks for it. Copy names, dates, and quantities as written in the evidence. '
        'Use multiple sources when a claim depends '
        'on multiple facts. Do not substitute a related date, entity, event, or document for '
        'the requested one. When the cited facts logically establish a comparison, distinguish '
        'your synthesis from what the documents explicitly state. Set complete to false if '
        'any part cannot be established, and use an empty claims list if nothing is supported. '
        'For missing, copy up to three short phrases directly from the question that identify '
        'the unsupported parts. Use an empty list when every requested part is supported.'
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
        return [], False, [], ['grounding:invalid_draft']

    accepted, trace = [], []
    claims = draft['claims'][:8]
    missing = draft.get('missing')
    gaps = []
    if isinstance(missing, list):
        question = ' '.join(payload['question'].split())
        for phrase in missing[:3]:
            if isinstance(phrase, str):
                phrase = ' '.join(phrase.split())
                if 4 <= len(phrase) <= 160 and phrase in question and phrase not in gaps:
                    gaps.append(phrase)
    complete = draft.get('complete') is True and len(claims) == len(draft['claims']) and not gaps
    for draft_claim in claims:
        try:
            claim = Claim.model_validate(draft_claim)
        except ValidationError:
            trace.append('grounding:invalid_claim')
            continue
        if re.search(r'[\r\n\[\]<>]', claim.text):
            trace.append('grounding:invalid_claim')
            continue
        if any(excerpt_id not in index for excerpt_id in claim.sources):
            trace.append('grounding:unknown_excerpt')
            continue
        sources = [index[excerpt_id] for excerpt_id in dict.fromkeys(claim.sources)]
        if not requested_date_is_supported(payload['question'], claim.text, sources):
            trace.append('grounding:unlinked_document_date')
            continue
        if not verify_claim(payload['question'], claim.text, sources):
            trace.append('grounding:unsupported_claim')
            continue
        accepted.append({'text': claim.text, 'sources': sources})
    return accepted, complete and len(accepted) == len(claims), gaps, [*trace, f'grounding:accepted:{len(accepted)}']
