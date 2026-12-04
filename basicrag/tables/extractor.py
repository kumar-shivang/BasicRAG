from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

@dataclass
class RawTable:
    headers: list[str]
    rows: list[list[str]]
    pages: list[int]
    caption: str = ''
    provenance: dict = field(default_factory=dict)

class TableExtractor(Protocol):
    def extract(self, path: Path) -> list[RawTable]: ...

class DoclingExtractor:
    def __init__(self): self._converter = None
    def extract(self, path):
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
            from docling.document_converter import DocumentConverter, PdfFormatOption
            opts=PdfPipelineOptions(do_ocr=True, do_table_structure=True)
            opts.table_structure_options.mode=TableFormerMode.ACCURATE
            self._converter=DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        result=self._converter.convert(path, raises_on_error=True)
        if getattr(result.status,'value',result.status) != 'success':
            raise ValueError(f'PDF extraction not successful: {result.status}')
        doc=result.document
        output=[]
        for table in doc.tables:
            df=table.export_to_dataframe(doc=doc).fillna('')
            output.append(RawTable([str(c) for c in df.columns],
                [[str(v) for v in row] for row in df.itertuples(index=False,name=None)],
                sorted({p.page_no for p in table.prov}),table.caption_text(doc=doc),
                table.model_dump(mode='json')))
        return output
