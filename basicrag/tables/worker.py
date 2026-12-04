"""Internal one-document extraction process."""
import sys
from pathlib import Path
from dataclasses import asdict
import json
from .extractor import DoclingExtractor
from ..offline import offline_env

if __name__=='__main__':
    offline_env()
    source, artifacts, device, output=sys.argv[1:]
    result=DoclingExtractor(Path(artifacts),device).extract(Path(source))
    Path(output).write_text(json.dumps([asdict(t) for t in result],ensure_ascii=False))
