"""Date normalization and deterministic catalog item resolution helpers."""

from datetime import datetime
import re
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

# Explicit keywords for items known not to be carried in paper_supplies.
NON_CATALOG_KEYWORDS: Tuple[str, ...] = (
    "balloon",
    "ticket",
    "cardboard",
)

# Ordered alias rules mapping customer phrasing to exact paper_supplies names.
# More specific phrases must appear before generic ones.
CATALOG_ALIAS_RULES: List[Tuple[Tuple[str, ...], str]] = [
    (("24x36",), "Large poster paper (24x36 inches)"),
    (('24" x 36"',), "Large poster paper (24x36 inches)"),
    (('24"x36"',), "Large poster paper (24x36 inches)"),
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
    (("photo paper",), "Photo paper"),
    (("glossy",), "Glossy paper"),
    (("matte",), "Matte paper"),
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
    (("bright-colored",), "Bright-colored paper"),
    (("bright colored",), "Bright-colored paper"),
    (("patterned paper",), "Patterned paper"),
    (("eco-friendly paper",), "Eco-friendly paper"),
    (("eco friendly paper",), "Eco-friendly paper"),
    (("heavyweight paper",), "Heavyweight paper"),
    (("kraft paper",), "Kraft paper"),
    (("poster",), "Poster paper"),
    (("cardstock",), "Cardstock"),
    (("colored paper",), "Colored paper"),
    (("colorful paper",), "Colored paper"),
    (("recycled paper",), "Recycled paper"),
    (("a4", "printer"), "A4 paper"),
    (("a4", "printing"), "A4 paper"),
    (("a4", "white"), "A4 paper"),
    (("a4 paper",), "A4 paper"),
    (("standard copy paper",), "Standard copy paper"),
    (("standard printer paper",), "Standard copy paper"),
    (("standard printing paper",), "Standard copy paper"),
    (("white printer paper",), "Standard copy paper"),
    (("copy paper",), "Standard copy paper"),
    (("printer paper",), "Standard copy paper"),
    (("printing paper",), "Standard copy paper"),
]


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

    Non-catalog items (such as balloons, tickets, cardboard, or plain A3 paper
    without a matching finish) are explicitly rejected with ``matched=False``
    and ``item_name=None``.
    """
    cleaned = re.sub(r"\s+", " ", query.strip())
    lower = cleaned.lower()

    if not lower:
        return {
            "query": query,
            "matched": False,
            "item_name": None,
            "category": None,
            "unit_price": None,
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
                "match_note": f"Not carried in catalog (non-catalog item: '{bad_kw}').",
            }

    # 3. Reject bare A3 paper when no matching finish/attribute SKU exists
    if re.search(r"\ba3\b", lower) and not any(
        finish in lower for finish in ("glossy", "matte", "colored", "color", "poster")
    ):
        return {
            "query": query,
            "matched": False,
            "item_name": None,
            "category": None,
            "unit_price": None,
            "match_note": "No plain A3 paper SKU is carried in the catalog.",
        }

    # 4. Deterministic alias/phrase matching (all keywords in rule must appear)
    for keywords, target_name in CATALOG_ALIAS_RULES:
        if all(kw in lower for kw in keywords):
            entry = catalog_by_name[target_name]
            note = f"Mapped alias '{cleaned}' to catalog item '{target_name}'."
            if target_name == "Cardstock" and "recycled" in lower:
                note += (
                    " Note: exact recycled cardstock SKU is unavailable; "
                    "matched standard Cardstock."
                )
            if re.search(r"\b(a3|a5)\b", lower):
                note += " Note: size variant matched to closest catalog finish/type."
            return {
                "query": query,
                "matched": True,
                "item_name": target_name,
                "category": entry["category"],
                "unit_price": float(entry["unit_price"]),
                "match_note": note,
            }

    return {
        "query": query,
        "matched": False,
        "item_name": None,
        "category": None,
        "unit_price": None,
        "match_note": f"No matching catalog item found for '{cleaned}'.",
    }
