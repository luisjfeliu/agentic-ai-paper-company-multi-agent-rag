"""Date normalization and deterministic catalog item resolution helpers."""

from datetime import datetime, timedelta
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

# Explicit keywords for items known not to be carried in paper_supplies.
NON_CATALOG_KEYWORDS: Tuple[str, ...] = (
    "balloon",
    "ticket",
    "cardboard",
    "sticker",
    "vinyl",
    "frame",
    "magazine",
    "straw",
    "paper clip",
    "paperclip",
)

# Packaging units that cannot be silently equated 1:1 with individual sheets/items.
AMBIGUOUS_UNIT_PATTERN = re.compile(
    r"\b(ream(?:s)?|packet(?:s)?|pack(?:s)?|box(?:es)?|case(?:s)?|carton(?:s)?)\b",
    re.IGNORECASE,
)

# Ordered alias rules mapping customer phrasing to exact paper_supplies names.
# Product nouns MUST precede finish adjectives (e.g., cardstock before glossy/matte),
# and generic finish rules require a paper/sheet noun to avoid false matches.
CATALOG_ALIAS_RULES: List[Tuple[Tuple[str, ...], str]] = [
    # Large-format & specialty specs (checked first)
    (("24x36", "poster"), "Large poster paper (24x36 inches)"),
    (("large poster",), "Large poster paper (24x36 inches)"),
    (("36-inch", "banner"), "Rolls of banner paper (36-inch width)"),
    (("rolls of banner",), "Rolls of banner paper (36-inch width)"),
    (("banner paper",), "Banner paper"),
    (("220 gsm", "poster"), "220 gsm poster paper"),
    (("250 gsm", "cardstock"), "250 gsm cardstock"),
    (("100 lb", "cover"), "100 lb cover stock"),
    (("cover stock",), "100 lb cover stock"),
    (("80 lb", "text"), "80 lb text paper"),
    (("text paper",), "80 lb text paper"),
    # Specific product nouns
    (("washi tape",), "Decorative adhesive tape (washi tape)"),
    (("decorative adhesive tape",), "Decorative adhesive tape (washi tape)"),
    (("party bag",), "Paper party bags"),
    (("name tag",), "Name tags with lanyards"),
    (("lanyard",), "Name tags with lanyards"),
    (("presentation folder",), "Presentation folders"),
    (("invitation card",), "Invitation cards"),
    (("sticky note",), "Sticky notes"),
    (("notepad",), "Notepads"),
    (("flyer",), "Flyers"),
    (("streamer",), "Party streamers"),
    (("table cover",), "Table covers"),
    (("envelope",), "Envelopes"),
    (("napkin",), "Paper napkins"),
    (("paper plate",), "Paper plates"),
    (("disposable cup",), "Disposable cups"),
    (("paper cup",), "Paper cups"),
    # Cardstock & poster paper nouns BEFORE generic finishes (glossy/matte/colored)
    (("cardstock",), "Cardstock"),
    (("poster paper",), "Poster paper"),
    (("poster board",), "Poster paper"),
    (("posters",), "Poster paper"),
    (("photo paper",), "Photo paper"),
    (("construction paper",), "Construction paper"),
    (("wrapping paper",), "Wrapping paper"),
    (("glitter paper",), "Glitter paper"),
    (("decorative paper",), "Decorative paper"),
    (("letterhead",), "Letterhead paper"),
    (("legal-size",), "Legal-size paper"),
    (("legal size",), "Legal-size paper"),
    (("letter-sized",), "Letter-sized paper"),
    (("letter size",), "Letter-sized paper"),
    (("crepe paper",), "Crepe paper"),
    (("uncoated paper",), "Uncoated paper"),
    (("butcher paper",), "Butcher paper"),
    (("bright-colored", "paper"), "Bright-colored paper"),
    (("bright colored", "paper"), "Bright-colored paper"),
    (("patterned paper",), "Patterned paper"),
    (("eco-friendly paper",), "Eco-friendly paper"),
    (("eco friendly paper",), "Eco-friendly paper"),
    (("heavyweight paper",), "Heavyweight paper"),
    (("kraft paper",), "Kraft paper"),
    # Finish/material rules requiring a paper/sheet noun
    (("glossy", "paper"), "Glossy paper"),
    (("glossy", "sheet"), "Glossy paper"),
    (("matte", "paper"), "Matte paper"),
    (("matte", "sheet"), "Matte paper"),
    (("recycled", "paper"), "Recycled paper"),
    (("recycled", "sheet"), "Recycled paper"),
    (("colored", "paper"), "Colored paper"),
    (("colored", "sheet"), "Colored paper"),
    (("colorful", "paper"), "Colored paper"),
    (("colorful", "sheet"), "Colored paper"),
    # Size / general office paper rules
    (("a4", "printer"), "A4 paper"),
    (("a4", "printing"), "A4 paper"),
    (("a4", "copy"), "A4 paper"),
    (("a4", "white"), "A4 paper"),
    (("a4", "size"), "A4 paper"),
    (("a4", "sheet"), "A4 paper"),
    (("a4 paper",), "A4 paper"),
    (("standard copy paper",), "Standard copy paper"),
    (("standard printer paper",), "Standard copy paper"),
    (("standard printing paper",), "Standard copy paper"),
    (("white printer paper",), "Standard copy paper"),
    (("copy paper",), "Standard copy paper"),
    (("printer paper",), "Standard copy paper"),
    (("printing paper",), "Standard copy paper"),
]


def _normalize_query_text(raw: str) -> str:
    """Normalize quotes, whitespace, dimensions, and weight units for matching."""
    text = re.sub(r"\s+", " ", raw.strip())
    # Curly quotes/primes -> straight quotes
    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u00d7", "x")
    )
    lower = text.lower()
    # Normalize dimension strings: 24" x 36", 24 x 36, 24"x36" -> 24x36
    lower = re.sub(r'(\d+)\s*["\']?\s*x\s*(\d+)\s*["\']?', r"\1x\2", lower)
    # Normalize weight units: 250gsm -> 250 gsm, 100lb -> 100 lb
    lower = re.sub(r"(\d+)\s*(gsm|lb)\b", r"\1 \2", lower)
    return lower


def detect_ambiguous_unit(text: str) -> Optional[str]:
    """Return the matched packaging unit (e.g., 'reams', 'packets') if present."""
    match = AMBIGUOUS_UNIT_PATTERN.search(text or "")
    return match.group(1).lower() if match else None


def normalize_date_str(date_value: Union[str, datetime]) -> str:
    """Normalize a date string or datetime object strictly to ``YYYY-MM-DD``.

    SQLite compares ``transaction_date`` lexicographically, so all dates passed
    to database helper functions must use ``YYYY-MM-DD`` (no ``T00:00:00``
    suffix) to ensure same-day transactions match ``<=`` filters.
    """
    if isinstance(date_value, datetime):
        return date_value.strftime("%Y-%m-%d")
    raw = str(date_value).strip()
    if not raw:
        raise ValueError("Date value must not be empty.")
    date_part = raw.split("T")[0].strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%y", "%m/%d/%Y", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(date_part, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return datetime.fromisoformat(date_part).strftime("%Y-%m-%d")


_REQUEST_DATE_PATTERN = re.compile(
    r"\(\s*date\s+of\s+request\s*:\s*([^)]+?)\s*\)",
    re.IGNORECASE,
)

_DEADLINE_DATE_PATTERN = re.compile(
    r"\b(on\s+or\s+before|no\s+later\s+than|before|by|due)\s+"
    r"((?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}/\d{1,2}/\d{2,4})",
    re.IGNORECASE,
)


def extract_request_date(text: str) -> Optional[str]:
    """Extract and normalize ``(Date of request: <date>)`` to ``YYYY-MM-DD``."""
    match = _REQUEST_DATE_PATTERN.search(text or "")
    if not match:
        return None
    try:
        return normalize_date_str(match.group(1).strip())
    except (ValueError, TypeError):
        return None


def extract_deadline_date(text: str) -> Optional[str]:
    """Extract and normalize a customer delivery deadline to ``YYYY-MM-DD``.

    Strips any ``(Date of request: ...)`` clause first so request dates are
    never mistaken for delivery deadlines. Strict ``before <date>`` (when not
    preceded by ``on or``) is normalized to the previous calendar day so an
    arrival on ``<date>`` itself fails the deadline check.
    """
    cleaned = _REQUEST_DATE_PATTERN.sub(" ", text or "")
    match = _DEADLINE_DATE_PATTERN.search(cleaned)
    if not match:
        return None
    qualifier = re.sub(r"\s+", " ", match.group(1).strip().lower())
    raw = match.group(2).strip()
    # Strip ordinal suffixes (1st, 2nd, 3rd, 4th) and optional period after abbreviated month.
    raw = re.sub(r"(\d{1,2})(?:st|nd|rd|th)\b", r"\1", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\b([A-Za-z]{3,4})\.\s+", r"\1 ", raw)
    raw = re.sub(r"\bSept\s+", "Sep ", raw, flags=re.IGNORECASE)
    try:
        normalized = normalize_date_str(raw)
        if qualifier == "before":
            dt = datetime.strptime(normalized, "%Y-%m-%d") - timedelta(days=1)
            return dt.strftime("%Y-%m-%d")
        return normalized
    except (ValueError, TypeError):
        return None


def get_min_stock_level(db_engine: Any, item_name: str) -> int:
    """Return the configured ``min_stock_level`` from ``inventory`` (0 if unseeded)."""
    df = pd.read_sql(
        "SELECT min_stock_level FROM inventory WHERE item_name = :item_name",
        db_engine,
        params={"item_name": item_name},
    )
    if df.empty or pd.isna(df["min_stock_level"].iloc[0]):
        return 0
    return int(df["min_stock_level"].iloc[0])


def find_canonical_name(
    item_name: str, catalog_by_name: Dict[str, Dict[str, Any]]
) -> Optional[str]:
    """Return the exact catalog key matching ``item_name`` case-insensitively."""
    if item_name in catalog_by_name:
        return item_name
    target = item_name.strip().lower()
    for key in catalog_by_name:
        if key.lower() == target:
            return key
    return None


def resolve_catalog_item(
    query: str, catalog_by_name: Dict[str, Dict[str, Any]]
) -> Dict[str, Union[bool, str, float, None]]:
    """Resolve free-text item phrasing to an exact ``paper_supplies`` entry.

    Non-catalog items (such as balloons, tickets, cardboard, stickers, vinyl,
    frames, magazines, or plain A3 paper without a matching finish/type) are
    explicitly rejected with ``matched=False`` and ``item_name=None``. Also
    flags packaging units (reams, packets, boxes, etc.) via ``ambiguous_unit``.
    """
    cleaned = re.sub(r"\s+", " ", query.strip())
    lower = _normalize_query_text(cleaned)
    detected_unit = detect_ambiguous_unit(cleaned)

    if not lower:
        return {
            "query": query,
            "matched": False,
            "item_name": None,
            "category": None,
            "unit_price": None,
            "ambiguous_unit": False,
            "detected_unit": None,
            "substitution_required": False,
            "substitution_reason": None,
            "match_note": "Empty item query.",
        }

    # 1. Exact case-insensitive catalog match
    exact_name = find_canonical_name(cleaned, catalog_by_name)
    if exact_name is not None:
        entry = catalog_by_name[exact_name]
        return {
            "query": query,
            "matched": True,
            "item_name": exact_name,
            "category": entry["category"],
            "unit_price": float(entry["unit_price"]),
            "ambiguous_unit": bool(detected_unit),
            "detected_unit": detected_unit,
            "substitution_required": False,
            "substitution_reason": None,
            "match_note": "Exact catalog match.",
        }

    # 2. Explicit non-catalog rejection guard
    for bad_kw in NON_CATALOG_KEYWORDS:
        if bad_kw in lower:
            return {
                "query": query,
                "matched": False,
                "item_name": None,
                "category": None,
                "unit_price": None,
                "ambiguous_unit": bool(detected_unit),
                "detected_unit": detected_unit,
                "substitution_required": False,
                "substitution_reason": None,
                "match_note": f"Not carried in catalog (non-catalog item: '{bad_kw}').",
            }

    # 2b. Reject generic non-party paper bags (while preserving "paper party bags")
    if re.search(r"\bbags?\b", lower) and "party" not in lower:
        return {
            "query": query,
            "matched": False,
            "item_name": None,
            "category": None,
            "unit_price": None,
            "ambiguous_unit": bool(detected_unit),
            "detected_unit": detected_unit,
            "substitution_required": False,
            "substitution_reason": None,
            "match_note": "Not carried in catalog (only Paper party bags are carried).",
        }

    # 3. Reject bare A3 paper when no matching finish/type SKU exists
    if re.search(r"\ba3\b", lower) and not any(
        attr in lower
        for attr in ("glossy", "matte", "colored", "color", "poster", "cardstock")
    ):
        return {
            "query": query,
            "matched": False,
            "item_name": None,
            "category": None,
            "unit_price": None,
            "ambiguous_unit": bool(detected_unit),
            "detected_unit": detected_unit,
            "substitution_required": False,
            "substitution_reason": None,
            "match_note": "No plain A3 paper SKU is carried in the catalog.",
        }

    # 4. Deterministic alias/phrase matching (all keywords in rule must appear)
    for keywords, target_name in CATALOG_ALIAS_RULES:
        if all(kw in lower for kw in keywords):
            entry = catalog_by_name[target_name]
            notes = [f"Mapped alias '{cleaned}' to catalog item '{target_name}'."]
            substitution_required = False
            substitution_reason: Optional[str] = None
            if target_name == "Cardstock" and "recycled" in lower:
                substitution_required = True
                substitution_reason = (
                    "Exact recycled cardstock is not carried; standard Cardstock "
                    "requires customer approval as a substitute before purchase or charging."
                )
                notes.append(
                    "Note: exact recycled cardstock SKU is unavailable; matched standard Cardstock."
                )
            if (
                target_name in {"Poster paper", "Large poster paper (24x36 inches)"}
                and "poster board" in lower
            ):
                substitution_required = True
                substitution_reason = (
                    f"Rigid poster board is not carried; {target_name} requires "
                    "customer approval as a substitute before purchase or charging."
                )
                notes.append(
                    f"Note: material substitution — rigid poster board is not carried; matched {target_name}."
                )
            if target_name in {
                "Paper plates",
                "Paper cups",
                "Disposable cups",
                "Paper napkins",
            } and any(spec in lower for spec in ("biodegradable", "compostable")):
                substitution_required = True
                substitution_reason = (
                    f"Catalog does not verify a biodegradable/compostable specification "
                    f"for {target_name}; customer approval is required before purchase or charging."
                )
                notes.append(
                    f"Note: biodegradable/compostable specification is not confirmed for {target_name}."
                )
            if target_name == "Cardstock" and any(
                f in lower for f in ("glossy", "matte")
            ):
                notes.append(
                    "Note: specialty glossy/matte cardstock finish is not separate; matched standard Cardstock."
                )
            if target_name == "Recycled paper" and "printer" in lower:
                notes.append(
                    "Note: matched Recycled paper to preserve recycled requirement."
                )
            if re.search(r"\b(a3|a5)\b", lower):
                notes.append(
                    "Note: size variant matched to closest catalog finish/type."
                )
            if detected_unit:
                notes.append(
                    f"Ambiguous packaging unit detected ('{detected_unit}'); confirm per-unit vs. pack quantity."
                )
            return {
                "query": query,
                "matched": True,
                "item_name": target_name,
                "category": entry["category"],
                "unit_price": float(entry["unit_price"]),
                "ambiguous_unit": bool(detected_unit),
                "detected_unit": detected_unit,
                "substitution_required": substitution_required,
                "substitution_reason": substitution_reason,
                "match_note": " ".join(notes),
            }

    return {
        "query": query,
        "matched": False,
        "item_name": None,
        "category": None,
        "unit_price": None,
        "ambiguous_unit": bool(detected_unit),
        "detected_unit": detected_unit,
        "substitution_required": False,
        "substitution_reason": None,
        "match_note": f"No matching catalog item found for '{cleaned}'.",
    }
