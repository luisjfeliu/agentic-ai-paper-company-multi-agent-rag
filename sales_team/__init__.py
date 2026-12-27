"""Modular multi-agent sales and inventory package for Beaver's Choice."""

from sales_team.agents import create_inventory_agent, create_quoting_agent
from sales_team.catalog import (
    find_canonical_name,
    get_min_stock_level,
    normalize_date_str,
    resolve_catalog_item,
)
from sales_team.config import DEFAULT_MODEL_NAME, DEFAULT_OPENAI_BASE_URL, build_model
from sales_team.schemas import (
    InventoryAssessment,
    OrderContext,
    PaperCompanyBackend,
    QuoteInputItem,
    QuoteLineItem,
    QuoteProposal,
    ResolvedLineItem,
)

__all__ = [
    "DEFAULT_MODEL_NAME",
    "DEFAULT_OPENAI_BASE_URL",
    "InventoryAssessment",
    "OrderContext",
    "PaperCompanyBackend",
    "QuoteInputItem",
    "QuoteLineItem",
    "QuoteProposal",
    "ResolvedLineItem",
    "build_model",
    "create_inventory_agent",
    "create_quoting_agent",
    "find_canonical_name",
    "get_min_stock_level",
    "normalize_date_str",
    "resolve_catalog_item",
]
