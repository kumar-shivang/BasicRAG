"""Internal one-document extraction process."""
import sys
from pathlib import Path
from dataclasses import asdict
import json
from .extractor import DoclingExtractor
from ..offline import offline_env

if __name__=='__main__':
    offline_env()
    source, artifacts, device, output, *flags=sys.argv[1:]
    if flags:
        pictures, tables = map(lambda x: bool(int(x)), flags)
        extracted, figures = DoclingExtractor(Path(artifacts), device, pictures=pictures, tables=tables).extract_document(Path(source), Path(output).parent)
        data = {'tables': [asdict(t) for t in extracted], 'figures': figures}
    else:
        data = [asdict(t) for t in DoclingExtractor(Path(artifacts),device).extract(Path(source))]
    Path(output).write_text(json.dumps(data,ensure_ascii=False))
