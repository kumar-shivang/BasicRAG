"""Temporary, read-only access to tool results through query-local file IDs."""

import json
from itertools import islice
from pathlib import Path


INLINE_CHARS = 4000
LINE_CHARS = 1200


def serialize(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=False, default=str, sort_keys=sort_keys)


def result_lines(result):
    for item in result if isinstance(result, list) else [result]:
        encoded = serialize(item)
        if len(encoded) <= LINE_CHARS:
            yield encoded
            continue

        # Keep source metadata on every excerpt from a long PDF passage.
        metadata = {key: value for key, value in item.items() if key != 'text'} if isinstance(item, dict) else {}
        if isinstance(item, dict) and isinstance(item.get('text'), str) and len(serialize(metadata)) < LINE_CHARS // 2:
            text = item['text']
        else:
            text = encoded
            metadata = {'format': 'json_fragment'}

        offset = 0
        while offset < len(text):
            length = min(len(text) - offset, LINE_CHARS)
            while True:
                position = {'start': metadata.get('start', 0) + offset} if 'doc' in metadata else {}
                line = serialize({**metadata, **position, 'text': text[offset:offset + length]})
                if len(line) <= LINE_CHARS:
                    break
                length //= 2
            yield line
            offset += length


class ResultSandbox:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.files = {}

    def save(self, tool, result, excerpts=()):
        file_id = f'result-{len(self.files) + 1}'
        line_count = 0
        sources = []
        excerpts = [dict(passage) for passage in excerpts]
        staged = self.directory / f'{file_id}.tmp'
        with staged.open('w', encoding='utf-8') as file:
            for line_count, line in enumerate(result_lines(result), 1):
                file.write(line + '\n')
                if line_count <= 8 or any('start_line' not in passage for passage in excerpts):
                    item = json.loads(line)
                    if isinstance(item, dict) and 'doc' in item:
                        if line_count <= 8:
                            sources.append({'line': line_count, 'doc': str(item['doc'])[-240:], 'page': item.get('page')})
                        for passage in excerpts:
                            start = item.get('start', 0)
                            if ('start_line' not in passage and item.get('id') == passage.get('id')
                                    and item['doc'] == passage['doc'] and item.get('page') == passage.get('page')
                                    and start <= passage.get('start', 0) < start + len(item.get('text', ''))):
                                passage['start_line'] = line_count
        staged.replace(self.directory / file_id)
        self.files[file_id] = (tool, line_count)
        ref = {
            'file_id': file_id, 'source_tool': tool, 'line_count': line_count,
            'source_preview': sources,
        }
        if excerpts:
            ref['excerpts'] = []
            for passage in excerpts:
                excerpt = {key: passage[key] for key in ('doc', 'page', 'start_line', 'text') if key in passage}
                if len(serialize({**ref, 'excerpts': [*ref['excerpts'], excerpt]})) <= INLINE_CHARS:
                    ref['excerpts'].append(excerpt)
        return ref

    def read(self, file_id, start_line=1, line_count=3):
        # The ID must have been minted by this sandbox. It is never a user-supplied path.
        if file_id not in self.files:
            raise ValueError('Unknown result file ID')
        tool, total = self.files[file_id]
        if not 1 <= start_line <= total:
            raise ValueError(f'Start line must be between 1 and {total}')
        line_count = min(8, max(1, line_count))
        result = {
            'file_id': file_id, 'source_tool': tool, 'line_count': total,
            'start_line': start_line, 'next_line': start_line, 'items': [],
        }
        with (self.directory / file_id).open(encoding='utf-8') as file:
            end = min(start_line + line_count - 1, total)
            for number, line in enumerate(islice(file, start_line - 1, end), start_line):
                items = [*result['items'], json.loads(line)]
                page = {**result, 'items': items, 'next_line': number + 1 if number < total else None}
                if len(serialize(page)) > INLINE_CHARS:
                    break
                result = page
        return result
