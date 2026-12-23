"""Meeting notes: what the AI is asked for, and how its answer is laid out.

The AI returns the content as structured data (NOTES_SCHEMA) and the layout is
done here, so decisions and action points always look the same, and the text
shown in the browser and the Word file say the same thing.
"""
import io
from datetime import date, timedelta

FORMATS = {
    "anteckningar": "Mötesanteckningar",
    "protokoll": "Mötesprotokoll",
}
DEFAULT_FORMAT = "anteckningar"

NO_OWNER = "ej utsedd"

# Two A4 pages in the Word layout below hold roughly 800 words, headings and
# the action table included.
TARGET_WORDS = 600

NOTES_SCHEMA = {
    "type": "object",
    "properties": {
        "place": {"type": "string", "description": "Var mötet hölls, eller tom sträng om det inte framgår."},
        "attendees": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Alla närvarande, en per post.",
        },
        "summary": {"type": "string", "description": "Mötet i två till tre meningar."},
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Kort rubrik för frågan."},
                    "summary": {"type": "string", "description": "Det viktigaste som sades, i löpande text. Tom sträng om "
                                               "besluten redan säger allt."},
                    "decisions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Beslut som fattades i frågan, ett per post, t.ex. 'Avsätta 1000 kronor "
                                       "till klubbkläder.' Rubriken 'Beslut:' sätts dit efteråt. Tom lista om "
                                       "inget beslutades.",
                    },
                },
                "required": ["title", "summary", "decisions"],
                "additionalProperties": False,
            },
        },
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "Vad som ska göras, börjar med ett verb."},
                    "owner": {"type": "string", "description": "Vem som ska göra det, eller tom sträng om ingen utsågs."},
                    "due": {
                        "type": "string",
                        "description": "Deadline som ÅÅÅÅ-MM-DD om den går att räkna ut från mötesdatumet, "
                                       "annars som den uttrycktes. Tom sträng om ingen nämndes.",
                    },
                },
                "required": ["task", "owner", "due"],
                "additionalProperties": False,
            },
        },
        "next_meeting": {"type": "string", "description": "När och var nästa möte är, eller tom sträng."},
    },
    "required": ["place", "attendees", "summary", "topics", "actions", "next_meeting"],
    "additionalProperties": False,
}


def build_prompt(transcript: str, meta: dict) -> str:
    details = [f"Mötestyp: {meta['type']}"]
    for key, label in (
        ("date", "Mötesdatum"),
        ("chair", "Mötesledare"),
        ("secretary", "Antecknat av"),
        ("attendees", "Närvarande"),
        ("extra", "Övrig information"),
    ):
        if meta.get(key):
            details.append(f"{label}: {meta[key]}")

    return (
        "Du är sekreterare för en ideell förening (t.ex. en löparförening) i Sverige och ska "
        "sammanfatta mötestranskriptet nedan till mötesanteckningar på svenska.\n\n"
        + "\n".join(details) + "\n\n"
        f"Längd: anteckningarna ska få plats på två A4-sidor, så sikta på högst {TARGET_WORDS} ord "
        "totalt. Var mötet långt kortar du ner diskussionerna och slår ihop småfrågor, men tar "
        "alltid med varje beslut och varje åtgärdspunkt.\n\n"
        "Innehåll:\n"
        "- Skriv för någon som inte var med: vad frågan gällde och vad man kom fram till, inte vem "
        "som sa vad i vilken ordning.\n"
        "- Ett beslut är något mötet enades om. Förslag och funderingar är inte beslut.\n"
        "- En åtgärdspunkt är något någon ska göra efter mötet. Skriv den så att den går att förstå "
        "utan resten av anteckningarna, med en ansvarig per punkt.\n"
        "- Datum räknas från mötesdatumet. Deadlines och nästa möte ligger efter mötet, så på ett möte "
        "i december är \"den 15 januari\" i januari året därpå.\n"
        "- Använd bara det som finns i transkriptet eller uppgifterna ovan. Hitta inte på beslut, "
        "namn eller datum. Personer som bara är märkta \"Talare N\" kallas så.\n"
        "- Transkriptet är automatgjort. Rätta uppenbara felhörningar, särskilt namn som finns i "
        "uppgifterna ovan.\n\n"
        f"Transkript:\n{transcript}"
    )


def fix_due_years(notes: dict, meta: dict) -> None:
    """Moves deadlines that landed in the wrong year. At a December meeting "15
    January" sometimes comes back as the January before it, which would make the
    task overdue from the start. Only dates over half a year before the meeting
    are moved: one just before it more likely means the meeting date is off."""
    try:
        meeting = date.fromisoformat(meta.get("date") or "")
    except ValueError:
        return
    for action in notes["actions"]:
        try:
            due = date.fromisoformat(action["due"])
            if meeting - due > timedelta(days=183):
                action["due"] = due.replace(year=due.year + 1).isoformat()
        except ValueError:
            continue  # not a date ("före nyår"), or 29 February


def add_formalities(notes: dict, meta: dict, fmt: str) -> None:
    """Adds the opening and closing lines of a formal protocol. They are part of
    the notes, not of the layout, so that they can be edited like the rest."""
    formal = fmt == "protokoll"
    chair = meta.get("chair")
    notes["opening"] = (f"{chair} öppnade mötet." if chair else "Mötet öppnades.") if formal else ""
    notes["closing"] = "Mötet avslutades." if formal else ""


# Limits on what the editor may send back: far more than any real notes, but
# not enough to fill the server's memory.
MAX_FIELD_CHARS = 5_000
MAX_ITEMS = 200


def clean(content: dict, meta: dict) -> tuple[dict, dict]:
    """Notes as they came from the editor, checked and tidied: only known fields,
    no empty rows. Raises ValueError if they are not notes at all."""
    def text(source: dict, key: str, multiline: bool = False) -> str:
        value = source.get(key) or ""
        if not isinstance(value, str) or len(value) > MAX_FIELD_CHARS:
            raise ValueError(f"Ogiltigt fält: {key}")
        if multiline:
            return "\n".join(line.strip() for line in value.strip().splitlines())
        return " ".join(value.split())

    def items(source: dict, key: str, kind: type) -> list:
        value = source.get(key) or []
        if not isinstance(value, list) or len(value) > MAX_ITEMS or not all(isinstance(v, kind) for v in value):
            raise ValueError(f"Ogiltig lista: {key}")
        return value

    def strings(source: dict, key: str) -> list[str]:
        return [v for v in (text({key: item}, key) for item in items(source, key, str)) if v]

    if not isinstance(content, dict) or not isinstance(meta, dict):
        raise ValueError("Ogiltiga anteckningar")

    topics = [
        {"title": text(t, "title"), "summary": text(t, "summary", True), "decisions": strings(t, "decisions")}
        for t in items(content, "topics", dict)
    ]
    actions = [
        {key: text(a, key) for key in ("task", "owner", "due")}
        for a in items(content, "actions", dict)
    ]
    return (
        {
            "place": text(content, "place"),
            "attendees": strings(content, "attendees"),
            "summary": text(content, "summary", True),
            "opening": text(content, "opening", True),
            "topics": [t for t in topics if any(t.values())],
            "actions": [a for a in actions if a["task"]],
            "next_meeting": text(content, "next_meeting", True),
            "closing": text(content, "closing", True),
        },
        {key: text(meta, key) for key in ("type", "date", "chair", "secretary")},
    )


def _blocks(notes: dict, meta: dict, fmt: str) -> list[tuple]:
    """The document as a list of (kind, ...) blocks, shared by the text and
    Word versions."""
    formal = fmt == "protokoll"
    out: list[tuple] = [("title", " – ".join(filter(None, [FORMATS[fmt], meta["type"]])))]

    for label, value in (
        ("Datum", meta.get("date")),
        ("Plats", notes["place"]),
        ("Närvarande", ", ".join(notes["attendees"])),
        ("Mötesordförande" if formal else "Mötesledare", meta.get("chair")),
        ("Sekreterare" if formal else "Antecknat av", meta.get("secretary")),
    ):
        if value:
            out.append(("meta", label, value))

    if formal:
        out += [("heading", "§1 Mötets öppnande"), ("para", notes["opening"])]
    elif notes["summary"]:
        out += [("heading", "Sammanfattning"), ("para", notes["summary"])]

    number = 2 if formal else 1
    for topic in notes["topics"]:
        title = topic["title"] or "Övrigt"
        out.append(("heading", f"§{number} {title}" if formal else f"{number}. {title}"))
        if topic["summary"]:
            out.append(("para", topic["summary"]))
        out += [("decision", d) for d in topic["decisions"]]
        number += 1

    if notes["actions"]:
        out += [("heading", "Åtgärdspunkter"), ("actions", notes["actions"])]
    if notes["next_meeting"]:
        out += [("heading", "Nästa möte"), ("para", notes["next_meeting"])]
    if formal:
        out += [("heading", f"§{number} Mötets avslutande"), ("para", notes["closing"])]
    return [block for block in out if block != ("para", "")]


def render_text(notes: dict, meta: dict, fmt: str) -> str:
    lines: list[str] = []
    for kind, *args in _blocks(notes, meta, fmt):
        if kind == "meta":
            lines.append(f"{args[0]}: {args[1]}")
        elif kind == "heading":
            lines += ["", args[0]]
        elif kind == "decision":
            lines.append(f"Beslut: {args[0]}")
        elif kind == "actions":
            for a in args[0]:
                due = f", klart: {a['due']}" if a["due"] else ""
                lines.append(f"- {a['task']} (ansvarig: {a['owner'] or NO_OWNER}{due})")
        else:
            lines.append(args[0])
    return "\n".join(lines)


def render_docx(notes: dict, meta: dict, fmt: str) -> bytes:
    from docx import Document  # imported lazily, only needed for downloads
    from docx.shared import Cm, Pt

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.3)
    section.top_margin = section.bottom_margin = Cm(2)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.0
    heading = doc.styles["Heading 2"]
    heading.font.size = Pt(12)
    heading.paragraph_format.space_before = Pt(8)
    heading.paragraph_format.space_after = Pt(2)

    def labelled(label: str, text: str):
        p = doc.add_paragraph()
        p.add_run(f"{label}: ").bold = True
        p.add_run(text)
        return p

    for kind, *args in _blocks(notes, meta, fmt):
        if kind == "title":
            doc.add_heading(args[0], level=1)
        elif kind == "heading":
            doc.add_heading(args[0], level=2)
        elif kind == "meta":
            labelled(args[0], args[1]).paragraph_format.space_after = Pt(0)
        elif kind == "decision":
            labelled("Beslut", args[0])
        elif kind == "actions":
            widths = (Cm(9.4), Cm(4), Cm(3))
            table = doc.add_table(rows=1, cols=3)
            table.style = "Table Grid"
            table.autofit = False
            # Word goes by the cells' widths, LibreOffice and Google Docs by the columns'.
            for column, width in zip(table.columns, widths):
                column.width = width
            for cell, text in zip(table.rows[0].cells, ("Vad", "Ansvarig", "Klart")):
                cell.paragraphs[0].add_run(text).bold = True
            for a in args[0]:
                row = table.add_row().cells
                for cell, text in zip(row, (a["task"], a["owner"] or NO_OWNER, a["due"])):
                    cell.text = text
            for row in table.rows:
                for cell, width in zip(row.cells, widths):
                    cell.width = width
                    cell.paragraphs[0].paragraph_format.space_after = Pt(1)
        else:
            doc.add_paragraph(args[0])

    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
