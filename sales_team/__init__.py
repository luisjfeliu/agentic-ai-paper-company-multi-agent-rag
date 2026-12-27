"""Modular multi-agent sales and inventory package for Beaver's Choice."""

from sales_team.agents import (
    build_customer_response_from_context,
    create_inventory_agent,
    create_orchestrator_agent,
    create_quoting_agent,
    create_sales_fulfillment_agent,
    handle_customer_request,
)
from sales_team.animation import TerminalProgressAnimator
from sales_team.agents.sales import (
    UnresolvedSaleError,
    build_receipt_from_context,
    compute_full_inventory_value,
)
from sales_team.catalog import (
    extract_deadline_date,
    extract_request_date,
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
    RequestedOrderLine,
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
    "RequestedOrderLine",
    "ResolvedLineItem",
    "TerminalProgressAnimator",
    "UnresolvedSaleError",
    "build_customer_response_from_context",
    "build_model",
    "build_receipt_from_context",
    "compute_full_inventory_value",
    "create_inventory_agent",
    "create_orchestrator_agent",
    "create_quoting_agent",
    "create_sales_fulfillment_agent",
    "extract_deadline_date",
    "extract_request_date",
    "find_canonical_name",
    "get_min_stock_level",
    "handle_customer_request",
    "normalize_date_str",
    "resolve_catalog_item",
]
