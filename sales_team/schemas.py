"""Shared backend dependency container and Pydantic data contracts."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class PaperCompanyBackend:
    """Dependency container injecting starter database helpers without circular imports."""

    db_engine: Any
    paper_supplies: List[Dict[str, Any]]
    create_transaction: Callable[..., int]
    get_all_inventory: Callable[[str], Dict[str, int]]
    get_stock_level: Callable[..., Any]
    get_supplier_delivery_date: Callable[[str, int], str]
    get_cash_balance: Callable[..., float]
    generate_financial_report: Callable[..., Dict[str, Any]]
    search_quote_history: Callable[..., List[Dict[str, Any]]]

    @property
    def catalog_by_name(self) -> Dict[str, Dict[str, Any]]:
        """Map exact catalog ``item_name`` strings to their metadata dicts."""
        return {item["item_name"]: item for item in self.paper_supplies}


class RequestedOrderLine(BaseModel):
    """Single customer-requested line parsed verbatim before catalog lookup."""

    model_config = ConfigDict(allow_inf_nan=False)

    requested_text: str
    quantity: int = Field(gt=0)


class ResolvedLineItem(BaseModel):
    """Inventory assessment for a single customer-requested line item."""

    model_config = ConfigDict(allow_inf_nan=False)

    requested_text: str
    canonical_item_name: Optional[str] = None
    quantity: int = Field(gt=0)
    unit_price: Optional[float] = None
    on_hand_stock: int = Field(default=0, ge=0)
    restock_qty: int = Field(default=0, ge=0)
    restock_ordered: bool = False
    estimated_delivery_date: Optional[str] = None
    status: Literal[
        "in_stock",
        "restocked",
        "unavailable",
        "deadline_missed",
        "ambiguous_unit",
        "needs_approval",
    ]
    note: str = ""


class InventoryAssessment(BaseModel):
    """Structured output returned by the Inventory Agent."""

    model_config = ConfigDict(allow_inf_nan=False)

    request_date: str
    deadline_date: Optional[str] = None
    items: List[ResolvedLineItem]
    has_fulfillable_items: bool
    summary: str = Field(
        description="Concise internal summary of stock checks, restocks, and blockers."
    )


class QuoteInputItem(BaseModel):
    """Single validated catalog line passed into quote calculation."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str
    quantity: int = Field(gt=0)


class QuoteLineItem(BaseModel):
    """Itemized pricing breakdown for a single quoted catalog item."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str
    quantity: int = Field(gt=0)
    unit_price: float
    line_subtotal: float
    discounted_line_total: float


class QuoteProposal(BaseModel):
    """Structured quote output returned by the Quoting Agent."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: List[QuoteLineItem]
    subtotal: float
    discount_pct: float
    discount_amount: float
    final_total: float
    discount_rationale: str
    historical_reference_note: str = ""


class FulfillmentLineResult(BaseModel):
    """Result of attempting to finalize a single sales line item."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str
    quantity: int = Field(gt=0)
    total_price: float = Field(ge=0.0)
    committed: bool
    remaining_stock: Optional[int] = Field(default=None, ge=0)
    reason: str = ""


class FulfillmentReceipt(BaseModel):
    """Structured output returned by the Sales / Fulfillment Agent."""

    model_config = ConfigDict(allow_inf_nan=False)

    status: Literal["fulfilled", "partially_fulfilled", "rejected"]
    lines: List[FulfillmentLineResult]
    total_charged: float = Field(ge=0.0)
    expected_delivery_date: Optional[str] = None
    customer_summary: str
    declined_items_summary: str = ""


@dataclass
class OrderContext:
    """Request-scoped context injected into pydantic-ai tools via ``RunContext``."""

    backend: PaperCompanyBackend
    request_date: str
    deadline_date: Optional[str] = None
    customer_context: str = ""
    requested_quantities: Optional[Dict[str, int]] = None
    ambiguous_unit_items: Optional[Dict[str, int]] = None
    ambiguous_unit_labels: Dict[str, str] = field(default_factory=dict)
    substitution_approval_items: Optional[Dict[str, int]] = None
    substitution_reasons: Dict[str, str] = field(default_factory=dict)
    approved_substitutes: Optional[set[str]] = None
    approved_quote_quantities: Optional[Dict[str, int]] = None
    approved_sale_lines: Optional[Dict[str, Dict[str, Any]]] = None
    inventory_assessment: Optional[InventoryAssessment] = None
    quote_proposal: Optional[QuoteProposal] = None
    fulfillment_receipt: Optional[FulfillmentReceipt] = None
    non_catalog_requests: List[Dict[str, Any]] = field(default_factory=list)
    pending_verification: bool = False
    service_error: bool = False
    progress_callback: Optional[Callable[[str, str, str], None]] = None
    restocked_items: Dict[str, int] = field(default_factory=dict)
    restock_receipts: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    checked_items: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    committed_sales: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    declined_sales: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    uncertain_sales: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    last_quote_calculation: Optional[Dict[str, Any]] = None
    historical_quotes_checked: bool = False
    financial_health_checked: bool = False
    financial_health_ok: Optional[bool] = None
    financial_health_snapshot: Optional[Dict[str, Any]] = None
