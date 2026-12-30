"""File system tools (Listings 5.15-5.20): unzip, list, read, and analyze media.

Structure-based search: instead of embedding everything, let the agent explore files the
way a person would (list a folder, open a file, read a range of lines).

Safety note: these tools can read any path the process can. Run evals inside a throwaway
workspace (main.py does), and never point an agent with these tools at your home directory.
Media analysis calls the OpenAI client directly (not LiteLLM), so its cost is not tracked by main.py.
"""

import base64
import zipfile
from pathlib import Path

TEXT_EXTENSIONS = ['.txt', '.py', '.js', '.json', '.md', '.html',
                   '.css', '.xml', '.yaml', '.yml', '.log', '.sh']
SPREADSHEET_EXTENSIONS = ['.xlsx', '.xls', '.csv']
IMAGE_EXTENSIONS = ['.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp']
AUDIO_EXTENSIONS = ['.mp3', '.wav', '.m4a', '.flac', '.ogg', '.webm']
PDF_EXTENSIONS = ['.pdf']

# The book hard-codes these; they are module settings here so evals can use a cheaper model.
MEDIA_MODEL = "gpt-5.5"
AUDIO_MODEL = "gpt-audio"


def unzip_file(zip_path: str, extract_to: str = None) -> str:
    """Extract a zip file to the specified directory."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        return f"File not found: {zip_path}"

    # Default extraction path: a folder named after the zip, next to it
    extract_to = zip_path.parent / zip_path.stem if extract_to is None else Path(extract_to)
    extract_to.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        file_list = zip_ref.namelist()
        zip_ref.extractall(extract_to)

    # Show at most 20 names: the listing goes into the LLM's context
    result = f"Extracted {len(file_list)} files to {extract_to}/\n\nContents:\n"
    for f in file_list[:20]:
        result += f"  - {f}\n"
    if len(file_list) > 20:
        result += f"  ... and {len(file_list) - 20} more files\n"
    return result


def list_files(path: str = ".") -> str:
    """List files and directories in the given path."""
    path = Path(path)
    if not path.exists():
        return f"Path not found: {path}"
    if not path.is_dir():
        return f"Not a directory: {path}"

    items = []
    for item in sorted(path.iterdir()):
        if item.name.startswith('.'):
            continue
        items.append(f"{item.name}/" if item.is_dir() else item.name)

    dirs = [i for i in items if i.endswith('/')]
    files = [i for i in items if not i.endswith('/')]
    result = f"Directory: {path}\n"
    for item in dirs + files:
        result += f"  {item}\n"
    return result


def read_file(file_path: str, start_line: int = 1, end_line: int = -1) -> str:
    """Read file content. Supports txt, py, json, md, csv, xlsx, docx."""
    path = Path(file_path)
    if not path.exists():
        return f"File not found: {file_path}"

    ext = path.suffix.lower()
    if ext in TEXT_EXTENSIONS:
        return _read_text_file(file_path, start_line, end_line)
    elif ext == '.csv':
        return _read_csv(file_path)
    elif ext in SPREADSHEET_EXTENSIONS:
        return _read_excel(file_path)
    elif ext == '.docx':
        return _read_docx(file_path, start_line, end_line)
    else:
        # Unknown types are tried as text; binary files raise, and act() turns that into an error result
        return _read_text_file(file_path, start_line, end_line)


def read_media_file(file_path: str, query: str) -> str:
    """Analyze an image, audio, or PDF file using LLM."""
    ext = Path(file_path).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return _analyze_image(file_path, query)
    elif ext in AUDIO_EXTENSIONS:
        return _analyze_audio(file_path, query)
    elif ext in PDF_EXTENSIONS:
        return _analyze_pdf(file_path, query)
    else:
        return f"Unsupported media format: {ext}"


def _read_text_file(file_path: str, start_line: int, end_line: int) -> str:
    """Line-numbered output, so the agent can ask for a precise range next time."""
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    start_idx = max(0, start_line - 1)  # 1-indexed -> 0-indexed
    end_idx = len(lines) if end_line == -1 else min(end_line, len(lines))

    return '\n'.join(
        f"{i:4d} | {line.rstrip()}"
        for i, line in enumerate(lines[start_idx:end_idx], start=start_line)
    )


def _read_docx(file_path: str, start_line: int, end_line: int) -> str:
    """Word documents, one paragraph per numbered line (not in the book; added in ch10).

    The ch10 error analysis found a GAIA problem with a .docx attachment that the agent called
    "unsolvable" in 11 of 12 runs, because read_file decoded the zip as text and raised.
    A .docx is a zip of XML: paragraphs are <w:p>, their text runs are <w:t>. Stdlib only.
    Tables come out as one paragraph per cell; formatting, images and headers are dropped."""
    import zipfile
    import xml.etree.ElementTree as ET

    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(file_path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    paragraphs = ["".join(t.text or "" for t in p.iter(f"{{{ns['w']}}}t")) for p in root.iter(f"{{{ns['w']}}}p")]
    paragraphs = [p for p in paragraphs if p.strip()]

    start_idx = max(0, start_line - 1)
    end_idx = len(paragraphs) if end_line == -1 else min(end_line, len(paragraphs))
    return '\n'.join(
        f"{i:4d} | {text}" for i, text in enumerate(paragraphs[start_idx:end_idx], start=start_line)
    )


def _read_csv(file_path: str) -> str:
    import pandas as pd
    return pd.read_csv(file_path).to_markdown(index=False)


def _read_excel(file_path: str) -> str:
    import pandas as pd
    return pd.read_excel(file_path).to_markdown(index=False)


def _analyze_image(file_path: str, query: str) -> str:
    from openai import OpenAI

    with open(file_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")
    ext = Path(file_path).suffix.lower().lstrip('.')
    media_type = "image/jpeg" if ext == "jpg" else f"image/{ext}"

    response = OpenAI().chat.completions.create(
        model=MEDIA_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": query},
            {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{image_data}"}},
        ]}],
    )
    return response.choices[0].message.content


def _analyze_audio(file_path: str, query: str) -> str:
    from openai import OpenAI

    with open(file_path, "rb") as f:
        audio_data = base64.b64encode(f.read()).decode("utf-8")
    ext = Path(file_path).suffix.lower().lstrip('.')

    response = OpenAI().chat.completions.create(
        model=AUDIO_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": query},
            {"type": "input_audio", "input_audio": {"data": audio_data, "format": ext}},
        ]}],
    )
    return response.choices[0].message.content


def _analyze_pdf(file_path: str, query: str) -> str:
    """Send both extracted text (first 3000 chars) and page images (first 5 pages):
    text alone loses tables and figures, images alone lose exact wording."""
    import pymupdf
    from openai import OpenAI

    doc = pymupdf.open(file_path)
    text_content = "".join(page.get_text() for page in doc)

    images = []
    for page in doc[:5]:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2))
        images.append(base64.b64encode(pix.tobytes("png")).decode('utf-8'))

    content = [{"type": "text", "text": f"{query}\n\nExtracted text:\n{text_content[:3000]}"}]
    for img_b64 in images:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}})

    response = OpenAI().chat.completions.create(model=MEDIA_MODEL, messages=[{"role": "user", "content": content}])
    return response.choices[0].message.content
