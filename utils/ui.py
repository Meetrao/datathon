"""Small HTML building blocks for the Streamlit page. Styles live in styles/app.css."""
import re
from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parent.parent / "styles" / "app.css"


@st.cache_resource(show_spinner=False)
def _css_text(signature: float) -> str:
    return CSS_PATH.read_text(encoding="utf-8")


def inject_css() -> None:
    st.markdown(f"<style>{_css_text(CSS_PATH.stat().st_mtime)}</style>", unsafe_allow_html=True)


def html(markup: str, target=st) -> None:
    """Renders HTML. Lines are joined so Markdown never treats indented HTML as a code block."""
    target.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def md_inline(text) -> str:
    """Turns **bold** and `code` into HTML, for Markdown text placed inside an HTML block."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", str(text))
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", text)


def chip(text: str, tone: str = "neutral", dot: bool = True) -> str:
    """A rounded label. tone: neutral, accent, good, warning or critical."""
    dot_html = "<span class='ia-chip-dot'></span>" if dot else ""
    return f"<span class='ia-chip ia-chip--{tone}'>{dot_html}<span class='ia-chip-text'>{text}</span></span>"


def section_header(title: str, subtitle: str = "", aside: str = "") -> None:
    sub = f"<p class='ia-section-sub'>{subtitle}</p>" if subtitle else ""
    html(f"""
    <div class='ia-section'>
        <div><div class='ia-section-title'>{title}</div>{sub}</div>
        <div>{aside}</div>
    </div>""")


def subhead(text: str) -> None:
    html(f"<div class='ia-subhead'>{text}</div>")


def _kpi_html(label: str, value, unit: str = "", note: str = "", tone: str = "neutral") -> str:
    unit_html = f"<span class='ia-kpi-unit'>{unit}</span>" if unit else ""
    if note and tone != "neutral":
        note_html = chip(note, tone)
    elif note:
        note_html = f"<span class='ia-kpi-note'>{note}</span>"
    else:
        note_html = ""
    return (f"<div class='ia-kpi'><div class='ia-kpi-label'>{label}</div>"
            f"<div class='ia-kpi-value'>{value}{unit_html}</div>"
            f"<div class='ia-kpi-foot'>{note_html}</div></div>")


def kpi_row(items: list) -> None:
    """Metric tiles in one row of equal height. Each item is a dict with label, value and
    optionally unit, note and tone; a tone other than neutral shows the note as a coloured chip."""
    html(f"<div class='ia-kpi-wrap'><div class='ia-kpi-grid'>{''.join(_kpi_html(**item) for item in items)}</div></div>")


def plural(n, word: str, plural_word: str = "") -> str:
    """'1 chunk', '3 chunks'."""
    return f"{n:,} {word if n == 1 else (plural_word or word + 's')}"


def score_tone(score: float) -> str:
    if score >= 95:
        return "good"
    if score >= 85:
        return "accent"
    return "warning"
