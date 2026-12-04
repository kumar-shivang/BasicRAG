from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, Protocol
from pydantic import BaseModel, Field

class OCR(ABC):
    @abstractmethod
    def extract(self, path: Path) -> list[str]:
        """Return text in source page order."""

class LocalOCR(OCR):
    def extract(self, path: Path) -> list[str]:
        if path.suffix.lower() in {'.txt', '.md', '.csv'}:
            return [path.read_text(encoding='utf-8')]
        import pytesseract
        from PIL import Image
        if path.suffix.lower() == '.pdf':
            import pymupdf
            with pymupdf.open(path) as pdf:
                pages = []
                for page in pdf:
                    text = page.get_text()
                    if not text.strip():
                        pix = page.get_pixmap(dpi=200, alpha=False)
                        text = pytesseract.image_to_string(Image.frombytes('RGB', (pix.width, pix.height), pix.samples))
                    pages.append(text)
                return pages
        with Image.open(path) as image:
            return [pytesseract.image_to_string(image)]

Mode = Literal['exact', 'semantic', 'multihop', 'compare', 'aggregate', 'summary', 'direct', 'tabular', 'mixed']
class Decision(BaseModel):
    mode: Mode
    subqueries: list[str] = Field(default_factory=list, max_length=6)
    confidence: float = Field(ge=0, le=1)
    document_ids: list[str] = Field(default_factory=list)

class Assessment(BaseModel):
    sufficient: bool
    next_queries: list[str] = Field(default_factory=list, max_length=4)

class DecisionModel(Protocol):
    def route(self, question: str, catalog: list[str]) -> Decision: ...
    def assess(self, question: str, evidence: str) -> Assessment: ...
