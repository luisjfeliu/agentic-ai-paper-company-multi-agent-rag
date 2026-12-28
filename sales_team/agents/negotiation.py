"""Optional S11 Customer Negotiation Agent and bounded multi-turn demo runner."""

import contextlib
import io
import os
import re
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from sqlalchemy import create_engine

from sales_team.agents.inventory import get_in_transit_stock_info
from sales_team.agents.orchestrator import (
    _sanitize_non_catalog_label,
    handle_customer_request_with_context,
)
from sales_team.agents.quoting import select_discount_tier
from sales_team.animation import TerminalProgressAnimator
from sales_team.catalog import (
    detect_ambiguous_unit,
    find_canonical_name,
    normalize_date_str,
    resolve_catalog_item,
)
from sales_team.schemas import (
    CustomerNegotiationTurn,
    NegotiationOutcome,
    NegotiationPersona,
    OrderContext,
    PaperCompanyBackend,
    RequestedOrderLine,
)

CUSTOMER_NEGOTIATION_SYSTEM_PROMPT = """
You are simulating a B2B paper-supplies customer negotiating with Beaver's Choice
Paper Company. Stay strictly in character using the provided context:
- `job`, `need_size`, `event`, `mood`, `max_budget`, and `accepts_substitutes`.

Rules for every turn:
1. Review the sales team's latest pre-acceptance offer (fulfillable items, unit prices,
   bulk discount tier, total price, delivery date, and any items requiring unit
   clarification or substitution approval).
2. Decide one of:
   - `"accept"`: accept the current offer as-is (or accept listed substitutes by copying
     their exact canonical names into `approved_substitutes`). Only accept when the
     fulfillable offer fits your budget and deadline needs.
   - `"counter"`: propose concrete adjustments via `revised_lines` (e.g., clarify
     ambiguous units into sheets/items, adjust quantities to reach a better bulk tier or
     fit budget), `revised_deadline` (`YYYY-MM-DD`, e.g., relax deadline if lead time
     missed), and/or `approved_substitutes` (explicit canonical substitute names).
   - `"walk_away"`: end the negotiation politely if core items cannot be fulfilled by
     your deadline or within budget.
3. Never invent catalog items or demand prices below standard bulk-discount rules; work
   within the actual offer returned by the sales team.
4. Keep `customer_message` concise, realistic, and consistent with your `mood` and role.
""".strip()


def build_negotiation_offer(
    backend: PaperCompanyBackend,
    request_date: str,
    deadline_date: Optional[str],
    requested_lines: List[RequestedOrderLine],
    approved_substitutes: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Compute a strictly read-only, pre-acceptance sales offer (ZERO DB writes).

    Evaluates catalog resolution, ambiguous units, material-substitution approval,
    dated stock/lead-time feasibility, and deterministic catalog bulk pricing.
    """
    norm_req = normalize_date_str(request_date)
    norm_dl = normalize_date_str(deadline_date) if deadline_date else None
    catalog = backend.catalog_by_name
    approved_lower = {
        s.strip().lower() for s in (approved_substitutes or set()) if s.strip()
    }
    dummy_ctx = OrderContext(backend=backend, request_date=norm_req, deadline_date=norm_dl)

    fulfillable: List[Dict[str, Any]] = []
    held_or_declined: List[Dict[str, Any]] = []
    req_totals: Dict[str, int] = {}

    for line in requested_lines:
        qty = int(line.quantity)
        match = resolve_catalog_item(line.requested_text, catalog)
        if not match.get("matched") or not match.get("item_name"):
            label = _sanitize_non_catalog_label(line.requested_text, qty, dummy_ctx)
            held_or_declined.append(
                {
                    "item": label,
                    "quantity": qty,
                    "status": "unavailable",
                    "reason": "Not carried in our catalog.",
                }
            )
            continue

        canon = str(match["item_name"])
        if match.get("ambiguous_unit"):
            unit = match.get("detected_unit") or detect_ambiguous_unit(line.requested_text)
            held_or_declined.append(
                {
                    "item": canon,
                    "quantity": qty,
                    "status": "ambiguous_unit",
                    "reason": f"Clarify packaging unit ('{unit}') in individual sheets/units.",
                }
            )
            continue

        if match.get("substitution_required") and canon.lower() not in approved_lower:
            held_or_declined.append(
                {
                    "item": canon,
                    "quantity": qty,
                    "status": "needs_approval",
                    "suggested_substitute": canon,
                    "reason": str(match.get("substitution_reason") or "Substitute requires approval."),
                }
            )
            continue

        req_totals[canon] = req_totals.get(canon, 0) + qty

    latest_eta: Optional[str] = None
    total_units = 0
    subtotal = 0.0
    for canon, qty in req_totals.items():
        info = get_in_transit_stock_info(
            backend, canon, norm_req, norm_dl, needed_qty=qty
        )
        avail = int(info["available_by_deadline"])
        eta = info["earliest_fulfillment_date"]
        if avail < qty:
            shortfall = qty - avail
            restock_eta = backend.get_supplier_delivery_date(norm_req, shortfall)
            if norm_dl is not None and restock_eta > norm_dl:
                held_or_declined.append(
                    {
                        "item": canon,
                        "quantity": qty,
                        "status": "deadline_missed",
                        "earliest_possible_date": restock_eta,
                        "reason": f"Earliest supplier arrival is {restock_eta} (after {norm_dl}).",
                    }
                )
                continue
            eta = max(eta, restock_eta) if eta else restock_eta
        eta = eta or norm_req
        unit_price = float(catalog[canon]["unit_price"])
        line_sub = round(unit_price * qty, 2)
        total_units += qty
        subtotal += line_sub
        latest_eta = max(latest_eta, eta) if latest_eta else eta
        fulfillable.append(
            {
                "item_name": canon,
                "quantity": qty,
                "unit_price": unit_price,
                "line_subtotal": line_sub,
                "estimated_delivery_date": eta,
            }
        )

    subtotal = round(subtotal, 2)
    discount_pct, tier_label = select_discount_tier(total_units, subtotal)
    tier_disc = round(subtotal * (discount_pct / 100.0), 2)
    raw_after = round(subtotal - tier_disc, 2)
    if discount_pct > 0.0 and raw_after >= 50.0:
        final_total = float(int(raw_after))
    else:
        final_total = raw_after
    discount_amount = round(subtotal - final_total, 2)

    return {
        "request_date": norm_req,
        "deadline_date": norm_dl,
        "fulfillable_items": fulfillable,
        "held_or_declined": held_or_declined,
        "subtotal": subtotal,
        "discount_pct": discount_pct,
        "discount_tier": tier_label,
        "discount_amount": discount_amount,
        "final_total": final_total,
        "estimated_delivery_date": latest_eta,
        "note": (
            "Pre-acceptance quote only — no restock or sale has been committed yet."
        ),
    }


def create_customer_negotiation_agent(
    model: OpenAIChatModel,
) -> Agent[None, CustomerNegotiationTurn]:
    """Build the optional S11 customer persona agent for negotiation demos."""
    return Agent(
        model,
        output_type=CustomerNegotiationTurn,
        retries=2,
        system_prompt=CUSTOMER_NEGOTIATION_SYSTEM_PROMPT,
    )


def _format_lines_as_request(
    lines: List[RequestedOrderLine],
    request_date: str,
    deadline_date: Optional[str],
) -> str:
    """Format negotiated lines back into an explicit customer order string."""
    bullets = "\n".join(f"- {int(l.quantity)} {l.requested_text}" for l in lines)
    dl_clause = f"I need these delivered by {deadline_date}." if deadline_date else ""
    return f"Please fulfill:\n{bullets}\n{dl_clause} (Date of request: {request_date})"


def _normalize_lines_signature(
    lines: List[RequestedOrderLine],
) -> List[tuple[str, int]]:
    """Return a normalized sorted signature for comparing presented vs. revised lines."""
    return sorted(
        (re.sub(r"\s+", " ", line.requested_text or "").strip().lower(), int(line.quantity))
        for line in lines
    )


def run_negotiation_session(
    backend: PaperCompanyBackend,
    customer_agent: Agent[None, CustomerNegotiationTurn],
    orchestrator_agent: Agent[OrderContext, str],
    persona: NegotiationPersona,
    max_rounds: int = 3,
    progress_callback: Optional[Callable[[str, str, str], None]] = None,
) -> NegotiationOutcome:
    """Run a bounded (1–3 round) context-driven negotiation with zero pre-commit writes.

    Persona constraints (``max_budget``, ``accepts_substitutes``) are enforced in
    code. Any changed lines, deadline, or newly approved substitutes on an ``accept``
    turn are treated as a counter-offer so revised prices are always presented before
    commitment. Database mutations occur ONLY on an unchanged, in-policy ``accept``
    bound to the exact offered SKU quantities, deadline, and total.
    """
    bounded_rounds = max(1, min(3, int(max_rounds)))
    norm_req = normalize_date_str(persona.request_date)
    current_dl = (
        normalize_date_str(persona.deadline_date) if persona.deadline_date else None
    )
    current_lines: List[RequestedOrderLine] = list(persona.initial_lines)
    approved_subs: set[str] = set()
    transcript: List[Dict[str, Any]] = []
    catalog = backend.catalog_by_name
    policy_feedback: Optional[str] = None

    for round_num in range(1, bounded_rounds + 1):
        offer = build_negotiation_offer(
            backend=backend,
            request_date=norm_req,
            deadline_date=current_dl,
            requested_lines=current_lines,
            approved_substitutes=approved_subs,
        )
        transcript.append(
            {
                "round": round_num,
                "speaker": "sales_team",
                "offer": offer,
            }
        )

        feedback_block = f"\nPolicy / Process Feedback: {policy_feedback}\n" if policy_feedback else ""
        policy_feedback = None
        prompt = (
            f"Persona:\n"
            f"- Job: {persona.job}\n"
            f"- Order size: {persona.need_size}\n"
            f"- Event: {persona.event}\n"
            f"- Mood: {persona.mood}\n"
            f"- Max budget: {f'${persona.max_budget:.2f}' if persona.max_budget else 'Flexible'}\n"
            f"- Accepts substitutes if needed: {persona.accepts_substitutes}\n"
            f"- Initial request: {persona.initial_request}\n"
            f"- Round {round_num} of {bounded_rounds}\n"
            f"{feedback_block}\n"
            f"Sales team pre-acceptance offer:\n{offer}\n\n"
            f"Prior approved substitutes: {sorted(approved_subs)}\n"
            "Respond with decision='accept', 'counter', or 'walk_away'."
        )
        turn: CustomerNegotiationTurn = customer_agent.run_sync(prompt).output

        disallowed_sub_attempt = (
            not persona.accepts_substitutes and bool(turn.approved_substitutes)
        )
        newly_added_subs: set[str] = set()
        if persona.accepts_substitutes:
            for raw_sub in turn.approved_substitutes:
                canon = find_canonical_name(raw_sub, catalog)
                if canon and canon not in approved_subs:
                    newly_added_subs.add(canon)

        turn_entry: Dict[str, Any] = {
            "round": round_num,
            "speaker": "customer",
            "decision": turn.decision,
            "message": turn.customer_message,
            "rationale": turn.rationale,
            "approved_substitutes": sorted(approved_subs | newly_added_subs),
        }
        transcript.append(turn_entry)

        if turn.decision == "walk_away":
            turn_entry["effective_decision"] = "walk_away"
            return NegotiationOutcome(
                status="declined",
                customer_decision="declined",
                fulfillment_status="not_attempted",
                rounds_completed=round_num,
                transcript=transcript,
                final_response=(
                    f"Negotiation ended after round {round_num}: customer walked away. "
                    "No items were ordered and no charge was made."
                ),
                total_charged=0.0,
                approved_substitutes=sorted(approved_subs),
            )

        if turn.decision == "accept":
            proposed_lines = list(turn.revised_lines) if turn.revised_lines else current_lines
            invalid_dl = False
            proposed_dl = current_dl
            if turn.revised_deadline:
                try:
                    proposed_dl = normalize_date_str(turn.revised_deadline)
                except (ValueError, TypeError):
                    invalid_dl = True

            # Enforce persona substitute policy before accepting any changes.
            if disallowed_sub_attempt:
                reason = (
                    "Persona policy forbids approving substitutes "
                    "(accepts_substitutes=False)."
                )
                turn_entry["effective_decision"] = "policy_blocked"
                turn_entry["policy_reason"] = reason
                if round_num < bounded_rounds:
                    policy_feedback = f"{reason} Counter without substitutes or walk away."
                    continue
                return NegotiationOutcome(
                    status="declined",
                    customer_decision="policy_blocked",
                    fulfillment_status="not_attempted",
                    rounds_completed=round_num,
                    transcript=transcript,
                    final_response=(
                        f"Acceptance blocked by persona policy: {reason} "
                        "No items were ordered and no charge was made."
                    ),
                    total_charged=0.0,
                    approved_substitutes=sorted(approved_subs),
                )

            terms_changed = (
                invalid_dl
                or _normalize_lines_signature(proposed_lines)
                != _normalize_lines_signature(current_lines)
                or proposed_dl != current_dl
                or bool(newly_added_subs)
            )
            if terms_changed:
                turn_entry["effective_decision"] = "counter"
                turn_entry["note"] = (
                    "Changed terms on accept; presenting revised offer before commitment."
                )
                current_lines = proposed_lines
                if not invalid_dl:
                    current_dl = proposed_dl
                approved_subs.update(newly_added_subs)
                if round_num < bounded_rounds:
                    policy_feedback = (
                        "You changed order lines, deadline, or approved substitutes while "
                        "accepting. Review the revised offer and explicitly accept it "
                        "unchanged to finalize."
                    )
                    continue
                return NegotiationOutcome(
                    status="max_rounds_reached",
                    customer_decision="max_rounds_reached",
                    fulfillment_status="not_attempted",
                    rounds_completed=round_num,
                    transcript=transcript,
                    final_response=(
                        f"Negotiation ended after {bounded_rounds} rounds: terms changed "
                        "on final turn without presenting the revised offer. "
                        "No items were ordered and no charge was made."
                    ),
                    total_charged=0.0,
                    approved_substitutes=sorted(approved_subs),
                )

            # Enforce fulfillability and persona budget on unchanged offer.
            if not offer["fulfillable_items"]:
                reason = "No fulfillable items matched the accepted offer."
                turn_entry["effective_decision"] = "policy_blocked"
                turn_entry["policy_reason"] = reason
                if round_num < bounded_rounds:
                    policy_feedback = f"{reason} Adjust lines/deadline or walk away."
                    continue
                return NegotiationOutcome(
                    status="declined",
                    customer_decision="policy_blocked",
                    fulfillment_status="not_attempted",
                    rounds_completed=round_num,
                    transcript=transcript,
                    final_response=(
                        f"{reason} No items were ordered and no charge was made."
                    ),
                    total_charged=0.0,
                    approved_substitutes=sorted(approved_subs),
                )

            offer_total = round(float(offer["final_total"]), 2)
            if (
                persona.max_budget is not None
                and round(offer_total * 100)
                > round(float(persona.max_budget) * 100)
            ):
                reason = (
                    f"Offer total ${offer_total:.2f} exceeds max budget "
                    f"${float(persona.max_budget):.2f}."
                )
                turn_entry["effective_decision"] = "policy_blocked"
                turn_entry["policy_reason"] = reason
                if round_num < bounded_rounds:
                    policy_feedback = (
                        f"{reason} Counter with lower quantities or walk away."
                    )
                    continue
                return NegotiationOutcome(
                    status="declined",
                    customer_decision="policy_blocked",
                    fulfillment_status="not_attempted",
                    rounds_completed=round_num,
                    transcript=transcript,
                    final_response=(
                        f"Acceptance blocked by persona policy: {reason} "
                        "No items were ordered and no charge was made."
                    ),
                    total_charged=0.0,
                    approved_substitutes=sorted(approved_subs),
                )

            turn_entry["effective_decision"] = "accept"
            accepted_lines = [
                RequestedOrderLine(
                    requested_text=str(item["item_name"]),
                    quantity=int(item["quantity"]),
                )
                for item in offer["fulfillable_items"]
            ]
            accepted_qty_map = {
                str(item["item_name"]): int(item["quantity"])
                for item in offer["fulfillable_items"]
            }
            req_str = _format_lines_as_request(accepted_lines, norm_req, current_dl)
            final_resp, order_ctx = handle_customer_request_with_context(
                backend=backend,
                orchestrator_agent=orchestrator_agent,
                request_text=req_str,
                request_date=norm_req,
                deadline_date=current_dl,
                customer_context=(
                    f"{persona.job} organizing {persona.event} "
                    f"({persona.need_size}, mood: {persona.mood})"
                ),
                progress_callback=progress_callback,
                approved_substitutes=approved_subs,
                accepted_offer_quantities=accepted_qty_map,
                accepted_offer_total=offer_total,
                accepted_offer_deadline=current_dl,
            )

            # Derive verified outcome strictly from OrderContext, never prose regex.
            receipt = order_ctx.fulfillment_receipt
            has_committed = receipt is not None and any(
                line.committed for line in receipt.lines
            )
            if order_ctx.pending_verification:
                fulfillment_status = "pending_verification"
                outcome_status = "pending_verification"
                charged: Optional[float] = None
            elif has_committed and receipt is not None:
                charged = round(float(receipt.total_charged), 2)
                if receipt.status == "fulfilled" and not order_ctx.service_error:
                    fulfillment_status = "fulfilled"
                    outcome_status = "fulfilled"
                else:
                    fulfillment_status = "partially_fulfilled"
                    outcome_status = "partially_fulfilled"
            elif order_ctx.service_error:
                fulfillment_status = "service_error"
                outcome_status = "failed"
                charged = 0.0
            else:
                fulfillment_status = "rejected"
                outcome_status = "failed"
                charged = 0.0

            return NegotiationOutcome(
                status=outcome_status,
                customer_decision="accepted",
                fulfillment_status=fulfillment_status,
                rounds_completed=round_num,
                transcript=transcript,
                final_response=final_resp,
                total_charged=charged,
                approved_substitutes=sorted(approved_subs),
            )

        # Counter-offer: apply customer revisions while enforcing persona substitute policy.
        turn_entry["effective_decision"] = "counter"
        if disallowed_sub_attempt:
            policy_feedback = (
                "Persona policy forbids approving substitutes "
                "(accepts_substitutes=False); substitute approval ignored."
            )
            turn_entry["policy_reason"] = policy_feedback
        elif newly_added_subs:
            approved_subs.update(newly_added_subs)
        if turn.revised_lines:
            current_lines = list(turn.revised_lines)
        if turn.revised_deadline:
            try:
                current_dl = normalize_date_str(turn.revised_deadline)
            except (ValueError, TypeError):
                pass

    return NegotiationOutcome(
        status="max_rounds_reached",
        customer_decision="max_rounds_reached",
        fulfillment_status="not_attempted",
        rounds_completed=bounded_rounds,
        transcript=transcript,
        final_response=(
            f"Negotiation ended after {bounded_rounds} rounds without agreement. "
            "No items were ordered and no charge was made."
        ),
        total_charged=0.0,
        approved_substitutes=sorted(approved_subs),
    )


def run_negotiation_demo(
    model: OpenAIChatModel,
    orchestrator_agent: Agent[OrderContext, str],
    init_db_fn: Callable[[Any], None],
    paper_supplies: List[Dict[str, Any]],
    helper_factory: Callable[[Any], PaperCompanyBackend],
    animate: bool = False,
    diagnostics_stream: Optional[Any] = None,
) -> List[NegotiationOutcome]:
    """Run two contrasting negotiation scenarios on an isolated temporary SQLite DB."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    engine = create_engine(f"sqlite:///{tmp.name}")
    diag_out = (
        diagnostics_stream
        if diagnostics_stream is not None
        else (io.StringIO() if animate else sys.stderr)
    )
    try:
        if animate:
            with contextlib.redirect_stdout(diag_out):
                init_db_fn(engine)
        else:
            init_db_fn(engine)
        demo_backend = helper_factory(engine)
        customer_agent = create_customer_negotiation_agent(model)

        scenarios = [
            NegotiationPersona(
                job="business owner",
                need_size="large",
                event="exhibition",
                mood="pragmatic",
                request_date="2025-04-07",
                deadline_date="2025-04-15",
                initial_request='500 glossy A4 paper, 300 poster boards (24" x 36"), and 200 heavyweight cardstock',
                initial_lines=[
                    RequestedOrderLine(requested_text="glossy A4 paper", quantity=500),
                    RequestedOrderLine(requested_text='poster boards (24" x 36")', quantity=300),
                    RequestedOrderLine(requested_text="heavyweight cardstock", quantity=200),
                ],
                max_budget=420.0,
                accepts_substitutes=True,
            ),
            NegotiationPersona(
                job="event manager",
                need_size="medium",
                event="urgent gala",
                mood="impatient",
                request_date="2025-04-14",
                deadline_date="2025-04-15",
                initial_request="1,000 sheets of A4 paper and 200 balloons by April 15, 2025",
                initial_lines=[
                    RequestedOrderLine(requested_text="sheets of A4 paper", quantity=1000),
                    RequestedOrderLine(requested_text="balloons", quantity=200),
                ],
                max_budget=100.0,
                accepts_substitutes=False,
            ),
        ]

        outcomes: List[NegotiationOutcome] = []
        for idx, persona in enumerate(scenarios, start=1):
            print(f"\n=== Negotiation Demo {idx}: {persona.job} ({persona.event}, mood={persona.mood}) ===")
            customer_out = sys.stdout
            with TerminalProgressAnimator(enabled=animate, stream=customer_out) as animator:
                if animate:
                    with contextlib.redirect_stdout(diag_out):
                        outcome = run_negotiation_session(
                            backend=demo_backend,
                            customer_agent=customer_agent,
                            orchestrator_agent=orchestrator_agent,
                            persona=persona,
                            max_rounds=3,
                            progress_callback=animator.emit,
                        )
                else:
                    outcome = run_negotiation_session(
                        backend=demo_backend,
                        customer_agent=customer_agent,
                        orchestrator_agent=orchestrator_agent,
                        persona=persona,
                        max_rounds=3,
                        progress_callback=None,
                    )
            for entry in outcome.transcript:
                if entry["speaker"] == "sales_team":
                    off = entry["offer"]
                    print(
                        f"  [Round {entry['round']} Sales Offer] "
                        f"fulfillable={len(off['fulfillable_items'])}, "
                        f"held/declined={len(off['held_or_declined'])}, "
                        f"total=${off['final_total']:.2f} ({off['discount_tier']})"
                    )
                else:
                    print(
                        f"  [Round {entry['round']} Customer ({entry['decision']})] "
                        f"{entry['message']}"
                    )
            if outcome.status == "pending_verification" or outcome.total_charged is None:
                charge_label = "charge pending verification"
            else:
                charge_label = f"charged=${outcome.total_charged:.2f}"
            print(
                f"  => Outcome: {outcome.status} "
                f"(customer={outcome.customer_decision}, "
                f"fulfillment={outcome.fulfillment_status}) | "
                f"{charge_label}"
            )
            outcomes.append(outcome)
        return outcomes
    finally:
        engine.dispose()
        if os.path.exists(tmp.name):
            os.remove(tmp.name)
