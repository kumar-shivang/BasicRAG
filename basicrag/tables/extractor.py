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
    def __init__(self, artifacts_path=None, device="cuda", *, pictures=False, tables=True):
        self._converter = None
        self.artifacts_path = artifacts_path
        self.device = device
        self.pictures, self.tables = pictures, tables
    def _convert(self, path):
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode, TesseractCliOcrOptions
            from docling.datamodel.accelerator_options import AcceleratorOptions, AcceleratorDevice
            from docling.document_converter import DocumentConverter, PdfFormatOption
            opts=PdfPipelineOptions(do_ocr=True, do_table_structure=self.tables, enable_remote_services=False,
                generate_picture_images=self.pictures, images_scale=2.0,
                artifacts_path=self.artifacts_path, ocr_options=TesseractCliOcrOptions(lang=['eng']), accelerator_options=AcceleratorOptions(device=AcceleratorDevice(self.device)))
            opts.table_structure_options.mode=TableFormerMode.ACCURATE
            self._converter=DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        result=self._converter.convert(path, raises_on_error=True)
        if getattr(result.status,'value',result.status) != 'success':
            raise ValueError(f'PDF extraction not successful: {result.status}')
        return result.document

    def _tables(self, doc):
        output=[]
        for table in doc.tables if self.tables else []:
            df=table.export_to_dataframe(doc=doc).fillna('')
            output.append(RawTable([str(c) for c in df.columns],
                [[str(v) for v in row] for row in df.itertuples(index=False,name=None)],
                sorted({p.page_no for p in table.prov}),table.caption_text(doc=doc),
                table.model_dump(mode='json')))
        return output


    def extract(self, path):
        return self._tables(self._convert(path))

    def extract_document(self, path, directory):
        doc = self._convert(path)
        figures = []
        if self.pictures:
            for i, picture in enumerate(doc.pictures, 1):
                pages = {p.page_no for p in picture.prov}
                if len(pages) != 1: raise ValueError('Picture must have exactly one source page')
                image = picture.get_image(doc)
                if image is None: raise ValueError(f'No crop for figure {i}')
                target = directory / f'figure-{i}.png'
                image.save(target, 'PNG')
                figures.append({'id': i, 'page': pages.pop(), 'path': str(target)})
        return self._tables(doc), figures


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

    def extract_document(self, path, directory, *, pictures=True, tables=True, manager=None):
        import subprocess, sys, json
        output = directory / 'document.json'
        def run():
            result = subprocess.run([sys.executable, '-m', 'basicrag.tables.worker', str(path.resolve()),
                str(self.artifacts_path.resolve()), self.device, str(output), str(int(pictures)), str(int(tables))],
                capture_output=True, text=True)
            if result.returncode: raise RuntimeError(f'Docling failed: {result.stderr} {result.stdout}')
            data = json.loads(output.read_text())
            return [RawTable(**t) for t in data['tables']], data['figures']
        return manager.run('docling', run) if manager and self.device == 'cuda' else run()
