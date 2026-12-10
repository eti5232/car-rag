"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


# def chunk_by_headings(doc: Doc) -> list[Chunk]:
#     """TODO (step 2): one chunk per "## " section.

#     - Every chunk starts with a heading path line: "<document title> › <section heading>".
#       The text before the first "## " goes in a chunk whose path line is just the title.
#     - Skip the "# " title line itself (the path line already carries the title).
#     - Keep each section whole, so a table stays together with its header row.
#     - Copy the document metadata and add meta["section"] = the section heading.
#     - Ids: f"{doc.id}#{n}", numbered from 0.
#     """
#     raise NotImplementedError("step 2: write chunk_by_headings")

def chunk_by_headings(doc: Doc) -> list[Chunk]:
    sections = []              # רשימה של (כותרת או None, שורות)
    heading, lines = None, []

    for line in doc.text.splitlines():
        if line.startswith("## "):
            sections.append((heading, lines))
            heading, lines = line[3:].strip(), []
        elif line.startswith("# "):
            continue           # שורת הכותרת הראשית, כבר בשורת הנתיב
        else:
            lines.append(line)
    sections.append((heading, lines))

    chunks = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if heading is None and not body and len(sections) > 1:
            continue           # אין פתיחה לפני ה-"## " הראשון
        path = doc.title if heading is None else f"{doc.title} › {heading}"
        text = path + ("\n\n" + body if body else "")
        meta = dict(doc.meta)
        meta["section"] = heading
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, text, meta))
    return chunks
