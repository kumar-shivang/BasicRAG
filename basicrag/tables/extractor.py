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
    def __init__(self, artifacts_path=None, device="cuda"):
        self._converter = None
        self.artifacts_path = artifacts_path
        self.device = device
    def extract(self, path):
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, TesseractCliOcrOptions
            from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
            from docling.document_converter import DocumentConverter, PdfFormatOption
            opts=PdfPipelineOptions(do_ocr=True, do_table_structure=True, enable_remote_services=False,
                artifacts_path=self.artifacts_path, ocr_options=TesseractCliOcrOptions(lang=['eng']), accelerator_options=AcceleratorOptions(device=AcceleratorDevice(self.device)))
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


class IsolatedDoclingExtractor:
    """Run GPU extraction in a disposable process, never retain CUDA allocations."""
    def __init__(self, artifacts_path, device='cuda'):
        self.artifacts_path=Path(artifacts_path); self.device=device
    def extract(self,path):
        import subprocess, sys, tempfile, json
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'tables.json'
            subprocess.run([sys.executable,'-m','basicrag.tables.worker',str(path.resolve()),
                str(self.artifacts_path.resolve()),self.device,str(output)],check=True)
            return [RawTable(**t) for t in json.loads(output.read_text())]
