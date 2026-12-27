"""Modular multi-agent sales and inventory package for Beaver's Choice."""

from sales_team.agents import (
    create_inventory_agent,
    create_quoting_agent,
    create_sales_fulfillment_agent,
)
from sales_team.agents.sales import UnresolvedSaleError, build_receipt_from_context
from sales_team.catalog import (
    find_canonical_name,
    get_min_stock_level,
    normalize_date_str,
    resolve_catalog_item,
)
from sales_team.config import DEFAULT_MODEL_NAME, DEFAULT_OPENAI_BASE_URL, build_model
from sales_team.schemas import (
    FulfillmentLineResult,
    FulfillmentReceipt,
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
    "FulfillmentLineResult",
    "FulfillmentReceipt",
    "InventoryAssessment",
    "OrderContext",
    "PaperCompanyBackend",
    "QuoteInputItem",
    "QuoteLineItem",
    "QuoteProposal",
    "ResolvedLineItem",
    "UnresolvedSaleError",
    "build_model",
    "build_receipt_from_context",
    "create_inventory_agent",
    "create_quoting_agent",
    "create_sales_fulfillment_agent",
    "find_canonical_name",
    "get_min_stock_level",
    "normalize_date_str",
    "resolve_catalog_item",
]
