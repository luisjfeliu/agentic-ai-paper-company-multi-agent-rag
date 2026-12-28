# Business Advisory Report (2025-04-17)

## Executive Summary

As of 2025-04-17, Beaver's Choice Paper Company holds $44,968.80 in cash and $4,699.60 in inventory across 17 positive-stock SKUs (0.00 unseeded value), totaling $49,668.40 in assets—a -$331.60 decline from the initial $50,000.00 baseline. Critically, that -$331.60 asset decline matches total discounts given ($331.60) exactly, showing that orders are priced at procurement cost before discounting, turning every discount into direct margin erosion. Across 33 real sales rows (32,850 units, $3,493.90 revenue) and 28 post-seed restock rows (31,038 units, $3,584.80 cost), high-volume SKUs such as Flyers, Poster paper, Matte paper, and Recycled paper generated net cash losses equal to discounts granted. Operationally, 4 seeded SKUs are depleted or at minimum stock (Colored paper at 0/143, A4 paper at 135/135, Glossy paper at 147/147, and Cardstock at 148/148). Of 20 analyzed customer requests (7 Fulfilled, 9 Partially Fulfilled, 4 Unable to Fulfill), 27 unfulfilled lines break down into deadline missed (16), needs approval (5), unavailable (4), and ambiguous unit (2). Immediate priorities are enforcing cost-plus pricing/discount floors, replenishing critical SKUs with velocity-based safety stock, shortening supplier lead times, and tightening quoting workflows.

## Key Metrics

- **real_sales_rows:** `33`
- **full_inventory_value:** `$4,699.60`
- **unfulfilled_line_counts:** `{'deadline missed': 16, 'unavailable': 4, 'ambiguous unit': 2, 'needs approval': 5}`
- **total_discounts_given:** `$331.60`
- **real_sales_units:** `32850`
- **total_unfulfilled_lines:** `27`
- **post_seed_restock_cost:** `$3,584.80`
- **cash_balance:** `$44,968.80`
- **post_seed_restock_rows:** `28`
- **full_total_assets:** `$49,668.40`
- **total_requests_analyzed:** `20`
- **real_sales_revenue:** `$3,493.90`

## Operational Recommendations

### 1. [HIGH] Enforce Cost-Plus Margin Floors and Discount Governance (`pricing`)
- **Evidence:** Total asset change vs. initial $50,000.00 is -$331.60 ($49,668.40 full total assets), matching total_discounts_given ($331.60) exactly. Across 33 real sales rows (32,850 units, $3,493.90 revenue) vs. 28 post-seed restock rows (31,038 units, $3,584.80 cost), pass-through SKUs show net cash losses identical to discounts: Flyers (5,000 sold/restocked, $675.00 revenue vs. $750.00 cost, $75.00 discount, -$75.00 net cash flow), Poster paper (2,500 sold/restocked, $568.75 revenue vs. $625.00 cost, $56.25 discount, -$56.25 net cash flow), Matte paper (2,300 sold/restocked, $378.67 revenue vs. $414.00 cost, $35.33 discount, -$35.33 net cash flow), and Recycled paper (3,000 sold/restocked, $216.00 revenue vs. $240.00 cost, $24.00 discount, -$24.00 net cash flow). A4 paper also had negative cash flow of -$43.15 (10,250 units sold, $462.50 revenue, $50.00 discount vs. 10,113 units restocked, $505.65 cost).
- **Recommended Action:** Implement a mandatory cost-plus gross margin floor (e.g., 15–20% markup over landed unit restock cost) before allowing any promotional or volume discounts, and cap discounts so net selling prices never drop below unit procurement cost. Pair discount eligibility with minimum order volumes or rapid payment terms.
- **Expected Impact:** Eliminates the -$331.60 asset erosion caused by below-cost discounting. On equivalent pre-discount sales volume ($3,825.50), shifting from 0% markup to a 15% cost-plus floor with capped discounting moves gross margin cleanly into positive territory.

### 2. [HIGH] Replenish Depleted Seeded SKUs and Set Velocity-Based Safety Stock (`inventory`)
- **Evidence:** Four seeded SKUs are completely depleted or sitting at exact minimum thresholds: Colored paper (0 units vs. 143 min_stock_level; 2,800 units sold vs. 2,012 restocked), A4 paper (135 units vs. 135 min_stock_level; 10,250 units sold vs. 10,113 restocked), Glossy paper (147 units vs. 147 min_stock_level; 2,300 units sold vs. 1,860 restocked), and Cardstock (148 units vs. 148 min_stock_level; 2,800 units sold vs. 2,353 restocked). Only 17 of 46 catalog SKUs carry positive stock ($4,699.60 total inventory value; $0.00 unseeded). These static minimums cover less than 1.5% of A4 paper's observed sales volume.
- **Recommended Action:** Issue immediate replenishment orders for Colored paper, A4 paper, Cardstock, and Glossy paper above their current minimums, funded from the $44,968.80 cash reserve. Replace static 135–148 unit min_stock_level settings with velocity-based reorder points calibrated to actual order sizes and restock lead times.
- **Expected Impact:** Restores service readiness on depleted and at-minimum core SKUs, stabilizes buffer coverage for recurring bulk orders, and reduces reactive emergency restocking cycles.

### 3. [HIGH] Shorten Supplier Lead Times and Pre-Position Buffer Stock for Deadline-Sensitive SKUs (`lead_time`)
- **Evidence:** Out of 20 analyzed requests (7 Fulfilled, 9 Partially Fulfilled, 4 Unable to Fulfill), 16 of 27 unfulfilled lines (59.3%) are in the 'deadline missed' category. Strictly within 'deadline missed', unfulfilled demand totals 32,100 units across 9 SKUs: A4 paper (6 requests, 17,200 units), Colored paper (2 requests, 5,500 units), Glossy paper (1 request, 2,000 units), Paper napkins (1 request, 2,000 units), Poster paper (1 request, 2,000 units), Matte paper (1 request, 1,500 units), Standard copy paper (1 request, 1,000 units), Cardstock (2 requests, 700 units), and Construction paper (1 request, 200 units).
- **Recommended Action:** Negotiate shorter lead-time SLAs and backup supplier options for high-velocity paper SKUs, pre-position rolling buffer stock for the top recurring grades (starting with A4 paper and Colored paper), and align quote delivery-date commitments with verified supplier turnaround windows.
- **Expected Impact:** Directly targets the largest source of unfulfilled demand (16 of 27 unfulfilled lines), lifting full-order fulfillment above 35% (7/20 requests) and recovering substantial revenue lost to missed delivery deadlines.

### 4. [MEDIUM] Assess Selective Catalog Expansion and Partner Sourcing for Non-Catalog Demand (`catalog`)
- **Evidence:** Strictly within the 'unavailable' category, 4 of 27 unfulfilled lines (14.8%) stem from non-catalog requests totaling 15,700 units: tickets (1 request, 10,000 units), sheets of A3 paper (1 request, 5,000 units), reams of cardboard for signage (1 request, 500 units), and balloons (1 request, 200 units).
- **Recommended Action:** Evaluate adding high-fit paper and signage SKUs (A3 paper and signage cardboard) to the catalog or establishing drop-ship partnerships, while setting clear sourcing guidelines or referral partners for non-core event supplies (tickets, balloons).
- **Expected Impact:** Captures incremental adjacent paper demand (e.g., A3 paper, signage cardboard) through asset-light sourcing without tying up working capital in slow-moving novelty inventory.

### 5. [MEDIUM] Streamline Packaging-Unit Intake and Substitution Approval Workflows (`operations`)
- **Evidence:** Seven of 27 unfulfilled lines (25.9%) stem from quoting and approval friction rather than stock or lead time. Strictly within 'needs approval' (5 lines, 2,400 units): Paper cups (1 request, 1,000 units), Cardstock (1 request, 500 units), Paper plates (1 request, 500 units), Large poster paper (24x36 inches) (1 request, 300 units), and Poster paper (1 request, 100 units). Strictly within 'ambiguous unit' (2 lines, 550 units): Standard copy paper (1 request, 500 units) and Envelopes (1 request, 50 units).
- **Recommended Action:** Standardize intake forms to require explicit packaging units (sheets, reams, boxes, or cases) on every line item—especially for frequently ambiguous SKUs—and deploy streamlined, one-click customer approval prompts for material substitutions and size clarifications before delivery deadlines tighten.
- **Expected Impact:** Eliminates avoidable back-and-forth on 7 of 27 unfulfilled lines, accelerates quote-to-order conversion, and lowers the share of Partially Fulfilled orders (currently 9 of 20 requests).
