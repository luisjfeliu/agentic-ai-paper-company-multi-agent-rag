import contextlib
import io
import pandas as pd
import numpy as np
import os
import sys
import time
import dotenv
import ast
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Union
from sqlalchemy import create_engine, Engine

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Set up and load your env parameters and instantiate your model.
# Implementation lives in the modular `sales_team` package; starter helpers
# above are injected via `PaperCompanyBackend` to avoid circular imports.
from sales_team import (
    PaperCompanyBackend,
    TerminalProgressAnimator,
    build_model,
    compute_full_inventory_value,
    create_business_advisor_agent,
    create_customer_negotiation_agent,
    create_inventory_agent,
    create_orchestrator_agent,
    create_quoting_agent,
    create_sales_fulfillment_agent,
    format_advisory_report_markdown,
    handle_customer_request,
    run_business_advisory,
    run_negotiation_demo,
)

backend = PaperCompanyBackend(
    db_engine=db_engine,
    paper_supplies=paper_supplies,
    create_transaction=create_transaction,
    get_all_inventory=get_all_inventory,
    get_stock_level=get_stock_level,
    get_supplier_delivery_date=get_supplier_delivery_date,
    get_cash_balance=get_cash_balance,
    generate_financial_report=generate_financial_report,
    search_quote_history=search_quote_history,
)

# Lazy model/agent getters so importing project_starter does not require an API key.
_llm_model = None
_inventory_agent = None
_quoting_agent = None
_sales_fulfillment_agent = None
_orchestrator_agent = None
_business_advisor_agent = None
_customer_negotiation_agent = None


def get_model():
    """Lazily initialize and cache the pydantic-ai chat model."""
    global _llm_model
    if _llm_model is None:
        _llm_model = build_model()
    return _llm_model


def get_inventory_agent():
    """Lazily initialize and cache the Inventory Agent (S04)."""
    global _inventory_agent
    if _inventory_agent is None:
        _inventory_agent = create_inventory_agent(get_model())
    return _inventory_agent


def get_quoting_agent():
    """Lazily initialize and cache the Quoting Agent (S05)."""
    global _quoting_agent
    if _quoting_agent is None:
        _quoting_agent = create_quoting_agent(get_model())
    return _quoting_agent


def get_sales_fulfillment_agent():
    """Lazily initialize and cache the Sales / Fulfillment Agent (S06)."""
    global _sales_fulfillment_agent
    if _sales_fulfillment_agent is None:
        _sales_fulfillment_agent = create_sales_fulfillment_agent(get_model())
    return _sales_fulfillment_agent


def get_orchestrator_agent():
    """Lazily initialize and cache the Orchestrator Agent (S07)."""
    global _orchestrator_agent
    if _orchestrator_agent is None:
        _orchestrator_agent = create_orchestrator_agent(
            model=get_model(),
            inventory_agent=get_inventory_agent(),
            quoting_agent=get_quoting_agent(),
            sales_fulfillment_agent=get_sales_fulfillment_agent(),
        )
    return _orchestrator_agent


def get_business_advisor_agent():
    """Lazily initialize and cache the Business Advisor Agent (S13, Agent #5 of 5)."""
    global _business_advisor_agent
    if _business_advisor_agent is None:
        _business_advisor_agent = create_business_advisor_agent(get_model())
    return _business_advisor_agent


def get_customer_negotiation_agent():
    """Lazily initialize and cache the optional Customer Negotiation Agent (S11)."""
    global _customer_negotiation_agent
    if _customer_negotiation_agent is None:
        _customer_negotiation_agent = create_customer_negotiation_agent(get_model())
    return _customer_negotiation_agent


def call_multi_agent_system(
    request_text: str,
    request_date: str = None,
    deadline_date: str = None,
    customer_context: str = "",
    animate: bool = False,
    diagnostics_stream=None,
) -> str:
    """Handle a customer quote request end-to-end using the 4-agent team."""
    if not animate:
        return handle_customer_request(
            backend=backend,
            orchestrator_agent=get_orchestrator_agent(),
            request_text=request_text,
            request_date=request_date,
            deadline_date=deadline_date,
            customer_context=customer_context,
            progress_callback=None,
        )
    customer_out = sys.stdout
    diag_out = diagnostics_stream if diagnostics_stream is not None else io.StringIO()
    with TerminalProgressAnimator(enabled=True, stream=customer_out) as animator:
        with contextlib.redirect_stdout(diag_out):
            return handle_customer_request(
                backend=backend,
                orchestrator_agent=get_orchestrator_agent(),
                request_text=request_text,
                request_date=request_date,
                deadline_date=deadline_date,
                customer_context=customer_context,
                progress_callback=animator.emit,
            )


def _init_demo_database_on_engine(engine):
    """Initialize starter seed data onto an isolated engine for S11 demos."""
    global db_engine
    prev_engine = db_engine
    db_engine = engine
    try:
        init_database(engine)
    finally:
        db_engine = prev_engine


def _make_backend_for_engine(engine) -> PaperCompanyBackend:
    """Return a PaperCompanyBackend bound to ``engine`` without touching global DB."""

    def _with_engine(fn):
        def _wrapped(*args, **kwargs):
            global db_engine
            prev = db_engine
            db_engine = engine
            try:
                return fn(*args, **kwargs)
            finally:
                db_engine = prev

        return _wrapped

    return PaperCompanyBackend(
        db_engine=engine,
        paper_supplies=paper_supplies,
        create_transaction=_with_engine(create_transaction),
        get_all_inventory=_with_engine(get_all_inventory),
        get_stock_level=_with_engine(get_stock_level),
        get_supplier_delivery_date=get_supplier_delivery_date,
        get_cash_balance=_with_engine(get_cash_balance),
        generate_financial_report=_with_engine(generate_financial_report),
        search_quote_history=_with_engine(search_quote_history),
    )


def run_advisor_analysis(
    as_of_date: str = "2025-04-17",
    results_csv_path: str = "test_results.csv",
    output_path: str = "advisory_report.md",
):
    """Run read-only Business Advisor Agent (S13) and save Markdown report."""
    report = run_business_advisory(
        backend=backend,
        advisor_agent=get_business_advisor_agent(),
        as_of_date=as_of_date,
        results_csv_path=results_csv_path,
    )
    markdown = format_advisory_report_markdown(report)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(markdown)
    print(markdown)
    return report


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios(
    animate: bool = False,
    force_tty: Optional[bool] = None,
    customer_stream=None,
    diagnostics_stream=None,
    sleep_seconds: float = 1.0,
):
    customer_out = customer_stream if customer_stream is not None else sys.stdout
    diag_out = (
        diagnostics_stream
        if diagnostics_stream is not None
        else (io.StringIO() if animate else customer_out)
    )

    if animate:
        print("Initializing Database...", file=diag_out)
        with contextlib.redirect_stdout(diag_out):
            init_database(db_engine)
    else:
        print("Initializing Database...", file=diag_out)
        init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}", file=diag_out)
        return

    # Get initial state (full 46-SKU catalog valuation for evaluation reporting)
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory, _ = compute_full_inventory_value(backend, initial_date)

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############

    orchestrator = get_orchestrator_agent()

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===", file=customer_out)
        print(f"Context: {row['job']} organizing {row['event']}", file=customer_out)
        print(f"Request Date: {request_date}", file=customer_out)
        if animate:
            print(f"[Request {idx+1}] Cash Balance: ${current_cash:.2f}", file=diag_out)
            print(f"[Request {idx+1}] Inventory Value: ${current_inventory:.2f}", file=diag_out)
        else:
            print(f"Cash Balance: ${current_cash:.2f}", file=diag_out)
            print(f"Inventory Value: ${current_inventory:.2f}", file=diag_out)

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        customer_context = (
            f"{row['job']} organizing {row['event']} (order size: {row['need_size']})"
        )
        if animate:
            with TerminalProgressAnimator(
                enabled=True, stream=customer_out, force_tty=force_tty
            ) as animator:
                with contextlib.redirect_stdout(diag_out):
                    response = handle_customer_request(
                        backend=backend,
                        orchestrator_agent=orchestrator,
                        request_text=request_with_date,
                        request_date=request_date,
                        customer_context=customer_context,
                        progress_callback=animator.emit,
                    )
        else:
            response = handle_customer_request(
                backend=backend,
                orchestrator_agent=orchestrator,
                request_text=request_with_date,
                request_date=request_date,
                customer_context=customer_context,
                progress_callback=None,
            )

        # Update state (full 46-SKU catalog valuation)
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory, _ = compute_full_inventory_value(backend, request_date)

        print(f"Response: {response}", file=customer_out)
        if animate:
            print(f"[Request {idx+1}] Updated Cash: ${current_cash:.2f}", file=diag_out)
            print(f"[Request {idx+1}] Updated Inventory: ${current_inventory:.2f}", file=diag_out)
        else:
            print(f"Updated Cash: ${current_cash:.2f}", file=diag_out)
            print(f"Updated Inventory: ${current_inventory:.2f}", file=diag_out)

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": round(float(current_cash), 2),
                "inventory_value": round(float(current_inventory), 2),
                "response": response,
            }
        )

        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    final_inventory, _ = compute_full_inventory_value(backend, final_date)
    print("\n===== FINAL FINANCIAL REPORT =====", file=diag_out)
    print(f"Final Cash: ${final_report['cash_balance']:.2f}", file=diag_out)
    print(f"Final Inventory: ${final_inventory:.2f}", file=diag_out)

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Beaver's Choice Paper Company Multi-Agent System"
    )
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Show live customer-safe terminal progress animation (S12).",
    )
    parser.add_argument(
        "--negotiate-demo",
        action="store_true",
        help="Run the optional customer negotiation demo on an isolated temp DB (S11).",
    )
    parser.add_argument(
        "--advisor",
        action="store_true",
        help="Run the read-only Business Advisor Agent over existing DB/CSV results (S13).",
    )
    parser.add_argument(
        "--advisor-date",
        default="2025-04-17",
        help="As-of date (YYYY-MM-DD) for --advisor (default: 2025-04-17).",
    )
    parser.add_argument(
        "--advisor-output",
        default="advisory_report.md",
        help="Output Markdown path for --advisor (default: advisory_report.md).",
    )
    parser.add_argument(
        "--diagnostics-log",
        default=None,
        help="Optional file path to write internal diagnostics/helper traces when --animate is set.",
    )
    args = parser.parse_args(argv)

    def _run_with_diag(fn):
        if args.diagnostics_log:
            with open(args.diagnostics_log, "w", encoding="utf-8") as log_f:
                return fn(log_f)
        return fn(None)

    if args.negotiate_demo:
        return _run_with_diag(
            lambda diag_s: run_negotiation_demo(
                model=get_model(),
                orchestrator_agent=get_orchestrator_agent(),
                init_db_fn=_init_demo_database_on_engine,
                paper_supplies=paper_supplies,
                helper_factory=_make_backend_for_engine,
                animate=args.animate,
                diagnostics_stream=diag_s,
            )
        )
    if args.advisor:
        return run_advisor_analysis(
            as_of_date=args.advisor_date,
            results_csv_path="test_results.csv",
            output_path=args.advisor_output,
        )
    return _run_with_diag(
        lambda diag_s: run_test_scenarios(
            animate=args.animate, diagnostics_stream=diag_s
        )
    )


if __name__ == "__main__":
    main()
