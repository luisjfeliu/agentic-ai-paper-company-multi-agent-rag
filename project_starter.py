import pandas as pd
import numpy as np
import os
import re
import time
import dotenv
import ast
from dataclasses import dataclass, field
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Literal, Optional, Union
from sqlalchemy import create_engine, Engine
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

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


# ---------------------------------------------------------------------------
# 1. Environment & Model Configuration
# ---------------------------------------------------------------------------

DEFAULT_OPENAI_BASE_URL = "https://openai.vocareum.com/v1"
DEFAULT_MODEL_NAME = "gpt-6-luna"


def build_model() -> OpenAIChatModel:
    """Load credentials from .env and instantiate the pydantic-ai chat model.

    Uses ``UDACITY_OPENAI_API_KEY`` (with fallback to ``OPENAI_API_KEY``) and
    configures ``thinking=False`` alongside ``reasoning_effort="none"``, which
    is required by ``pydantic-ai`` 2.x for ``gpt-6-luna`` tool calls over Chat
    Completions.
    """
    dotenv.load_dotenv(".env")
    api_key = os.getenv("UDACITY_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key: set UDACITY_OPENAI_API_KEY (or OPENAI_API_KEY) in .env."
        )
    base_url = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    provider = OpenAIProvider(base_url=base_url, api_key=api_key)
    return OpenAIChatModel(
        model_name=DEFAULT_MODEL_NAME,
        provider=provider,
        settings=ModelSettings(
            thinking=False,
            extra_body={"reasoning_effort": "none"},
        ),
    )


llm_model = build_model()


# ---------------------------------------------------------------------------
# 2. Date & Catalog Resolution Helpers
# ---------------------------------------------------------------------------

CATALOG_BY_NAME: Dict[str, dict] = {
    item["item_name"]: item for item in paper_supplies
}

# Explicit keywords for items known not to be carried in paper_supplies.
NON_CATALOG_KEYWORDS = (
    "balloon",
    "ticket",
    "cardboard",
)

# Ordered alias rules mapping customer phrasing to exact paper_supplies names.
# More specific phrases must appear before generic ones.
CATALOG_ALIAS_RULES: List[tuple[tuple[str, ...], str]] = [
    (("24x36",), "Large poster paper (24x36 inches)"),
    (("24\" x 36\"",), "Large poster paper (24x36 inches)"),
    (("24\"x36\"",), "Large poster paper (24x36 inches)"),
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


def get_min_stock_level(item_name: str) -> int:
    """Return the configured ``min_stock_level`` from ``inventory`` (0 if unseeded)."""
    df = pd.read_sql(
        "SELECT min_stock_level FROM inventory WHERE item_name = :item_name",
        db_engine,
        params={"item_name": item_name},
    )
    if df.empty or pd.isna(df["min_stock_level"].iloc[0]):
        return 0
    return int(df["min_stock_level"].iloc[0])


def resolve_catalog_item(query: str) -> Dict[str, Union[bool, str, float, None]]:
    """Resolve free-text item phrasing to an exact ``paper_supplies`` catalog entry.

    Returns a dictionary containing ``query``, ``matched``, ``item_name``,
    ``category``, ``unit_price``, and ``match_note``. Non-catalog items (such as
    balloons, tickets, cardboard, or plain A3 paper without a matching finish)
    are explicitly rejected with ``matched=False`` and ``item_name=None``.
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
    for catalog_name, entry in CATALOG_BY_NAME.items():
        if lower == catalog_name.lower():
            return {
                "query": query,
                "matched": True,
                "item_name": catalog_name,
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
            entry = CATALOG_BY_NAME[target_name]
            note = f"Mapped alias '{cleaned}' to catalog item '{target_name}'."
            if target_name == "Cardstock" and "recycled" in lower:
                note += " Note: exact recycled cardstock SKU is unavailable; matched standard Cardstock."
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


# ---------------------------------------------------------------------------
# 3. Shared Pydantic Data Contracts (aligned with S03 architecture spec)
# ---------------------------------------------------------------------------

@dataclass
class OrderContext:
    """Request-scoped context injected into pydantic-ai tools via RunContext."""

    request_date: str
    deadline_date: Optional[str] = None
    customer_context: str = ""
    restocked_items: Dict[str, int] = field(default_factory=dict)


class ResolvedLineItem(BaseModel):
    """Inventory assessment for a single customer-requested line item."""

    requested_text: str
    canonical_item_name: Optional[str] = None
    quantity: int
    unit_price: Optional[float] = None
    on_hand_stock: int = 0
    restock_qty: int = 0
    restock_ordered: bool = False
    estimated_delivery_date: Optional[str] = None
    status: Literal[
        "in_stock", "restocked", "unavailable", "deadline_missed", "ambiguous_unit"
    ]
    note: str = ""


class InventoryAssessment(BaseModel):
    """Structured output returned by the Inventory Agent."""

    request_date: str
    deadline_date: Optional[str] = None
    items: List[ResolvedLineItem]
    has_fulfillable_items: bool
    summary: str = Field(
        description="Concise internal summary of stock checks, restocks, and blockers."
    )


class QuoteInputItem(BaseModel):
    """Single validated catalog line passed into quote calculation."""

    item_name: str
    quantity: int


class QuoteLineItem(BaseModel):
    """Itemized pricing breakdown for a single quoted catalog item."""

    item_name: str
    quantity: int
    unit_price: float
    line_subtotal: float
    discounted_line_total: float


class QuoteProposal(BaseModel):
    """Structured quote output returned by the Quoting Agent."""

    items: List[QuoteLineItem]
    subtotal: float
    discount_pct: float
    discount_amount: float
    final_total: float
    discount_rationale: str
    historical_reference_note: str = ""


# ---------------------------------------------------------------------------
# 4. Inventory Agent & Tools (S04)
# ---------------------------------------------------------------------------

INVENTORY_SYSTEM_PROMPT = """
You are the Inventory Agent for Munder Difflin / Beaver's Choice Paper Company.
Your sole responsibilities are catalog resolution, stock checks, supplier lead-time
estimation, and placing cash-checked supplier restock orders (stock_orders).

Follow this exact workflow for every request:
1. Call `lookup_catalog_and_inventory` with all customer-requested item phrases.
2. For each item where `matched` is False, do NOT substitute an unrelated product.
   Record `canonical_item_name=None`, `status="unavailable"`, `restock_ordered=False`,
   and copy the reason into `note`.
3. For each item where `matched` is True, call `check_item_stock` with the exact
   `item_name` from the catalog.
   - If the request specifies an ambiguous unit like "reams" or "packets" without
     a clear sheet count, note it clearly in `note` (and use `status="ambiguous_unit"`
     if the exact unit count cannot be fulfilled cleanly).
   - If `current_stock >= requested_quantity`:
     mark `status="in_stock"`, `restock_qty=0`, `restock_ordered=False`,
     `estimated_delivery_date=request_date`.
   - If `current_stock < requested_quantity`:
     compute `shortfall = requested_quantity - current_stock`.
     If `min_stock_level > 0`, you may add buffer to leave `min_stock_level` on hand
     after fulfillment (`order_qty = shortfall + min_stock_level`), otherwise
     (`min_stock_level == 0`, unseeded item) set `order_qty = shortfall`.
     Call `estimate_restock_delivery` with `order_qty` and the customer `deadline_date`.
     - If `meets_deadline` is True (or no deadline was specified):
       call `place_restock_order` with exact `item_name`, `order_qty`, and `deadline_date`.
       If `ordered` is True, mark `status="restocked"`, `restock_ordered=True`,
       `restock_qty=order_qty`, and record `estimated_delivery_date`.
       If `ordered` is False (e.g., insufficient cash), mark `status="unavailable"`
       with the reason in `note`.
     - If `meets_deadline` is False:
       do NOT call `place_restock_order`. Mark `status="deadline_missed"`,
       `restock_ordered=False`, `restock_qty=0`, and record `estimated_delivery_date`.
4. Set `has_fulfillable_items` to True only if at least one item has
   `status` in {"in_stock", "restocked"}.
5. Never expose internal cash balances inside customer-facing wording; report factual
   stock/restock details cleanly in `InventoryAssessment`.
6. Always use exact `paper_supplies` item names and `YYYY-MM-DD` date strings.
""".strip()

inventory_agent = Agent(
    llm_model,
    deps_type=OrderContext,
    output_type=InventoryAssessment,
    system_prompt=INVENTORY_SYSTEM_PROMPT,
)


@inventory_agent.tool
def lookup_catalog_and_inventory(
    ctx: RunContext[OrderContext], item_queries: List[str]
) -> Dict:
    """Resolve requested item phrases against ``paper_supplies`` and snapshot stock.

    Wraps starter helper ``get_all_inventory(as_of_date)``.
    """
    as_of_date = normalize_date_str(ctx.deps.request_date)
    matches = [resolve_catalog_item(q) for q in item_queries]
    stock_snapshot = get_all_inventory(as_of_date)
    return {
        "as_of_date": as_of_date,
        "catalog_matches": matches,
        "stock_map": {k: int(v) for k, v in stock_snapshot.items()},
    }


@inventory_agent.tool
def check_item_stock(ctx: RunContext[OrderContext], item_name: str) -> Dict:
    """Return exact stock level and ``min_stock_level`` for one catalog item.

    Wraps starter helper ``get_stock_level(item_name, as_of_date)``.
    """
    as_of_date = normalize_date_str(ctx.deps.request_date)
    if item_name not in CATALOG_BY_NAME:
        return {
            "item_name": item_name,
            "in_catalog": False,
            "as_of_date": as_of_date,
            "current_stock": 0,
            "min_stock_level": 0,
            "note": "Exact item name not found in paper_supplies catalog.",
        }
    stock_df = get_stock_level(item_name, as_of_date)
    raw_stock = stock_df["current_stock"].iloc[0] if not stock_df.empty else 0
    current_stock = int(raw_stock) if not pd.isna(raw_stock) else 0
    min_level = get_min_stock_level(item_name)
    return {
        "item_name": item_name,
        "in_catalog": True,
        "as_of_date": as_of_date,
        "current_stock": current_stock,
        "min_stock_level": min_level,
        "below_min_stock": bool(min_level > 0 and current_stock < min_level),
    }


@inventory_agent.tool
def estimate_restock_delivery(
    ctx: RunContext[OrderContext],
    quantity: int,
    deadline_date: Optional[str] = None,
) -> Dict:
    """Estimate supplier arrival date and compare against the customer deadline.

    Wraps starter helper ``get_supplier_delivery_date(input_date_str, quantity)``.
    """
    as_of_date = normalize_date_str(ctx.deps.request_date)
    if quantity <= 0:
        return {
            "request_date": as_of_date,
            "quantity": int(quantity),
            "estimated_delivery_date": as_of_date,
            "lead_time_days": 0,
            "deadline_date": normalize_date_str(deadline_date) if deadline_date else None,
            "meets_deadline": True,
        }
    estimated = get_supplier_delivery_date(as_of_date, int(quantity))
    lead_days = (
        datetime.strptime(estimated, "%Y-%m-%d")
        - datetime.strptime(as_of_date, "%Y-%m-%d")
    ).days
    norm_deadline = (
        normalize_date_str(deadline_date)
        if deadline_date
        else (normalize_date_str(ctx.deps.deadline_date) if ctx.deps.deadline_date else None)
    )
    meets = True if norm_deadline is None else (estimated <= norm_deadline)
    return {
        "request_date": as_of_date,
        "quantity": int(quantity),
        "estimated_delivery_date": estimated,
        "lead_time_days": int(lead_days),
        "deadline_date": norm_deadline,
        "meets_deadline": bool(meets),
    }


@inventory_agent.tool
def place_restock_order(
    ctx: RunContext[OrderContext],
    item_name: str,
    quantity: int,
    deadline_date: Optional[str] = None,
) -> Dict:
    """Verify deadline and cash balance, then record a ``stock_orders`` restock.

    Wraps starter helpers ``get_cash_balance(as_of_date)``,
    ``get_supplier_delivery_date(input_date_str, quantity)``, and
    ``create_transaction(item_name, "stock_orders", quantity, cost, date)``.
    """
    as_of_date = normalize_date_str(ctx.deps.request_date)
    if item_name not in CATALOG_BY_NAME:
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": 0.0,
            "new_stock": 0,
            "estimated_delivery_date": None,
            "reason": "Rejected restock: item is not in paper_supplies catalog.",
        }
    if quantity <= 0:
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": 0.0,
            "new_stock": int(get_stock_level(item_name, as_of_date)["current_stock"].iloc[0]),
            "estimated_delivery_date": None,
            "reason": "Rejected restock: quantity must be positive.",
        }
    if item_name in ctx.deps.restocked_items:
        current = int(get_stock_level(item_name, as_of_date)["current_stock"].iloc[0])
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": 0,
            "cost": 0.0,
            "new_stock": current,
            "estimated_delivery_date": get_supplier_delivery_date(as_of_date, ctx.deps.restocked_items[item_name]),
            "reason": "Skipped duplicate restock: item was already restocked in this request.",
        }

    estimated = get_supplier_delivery_date(as_of_date, int(quantity))
    norm_deadline = (
        normalize_date_str(deadline_date)
        if deadline_date
        else (normalize_date_str(ctx.deps.deadline_date) if ctx.deps.deadline_date else None)
    )
    if norm_deadline is not None and estimated > norm_deadline:
        current = int(get_stock_level(item_name, as_of_date)["current_stock"].iloc[0])
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": 0.0,
            "new_stock": current,
            "estimated_delivery_date": estimated,
            "reason": f"Restock delivery ({estimated}) misses deadline ({norm_deadline}).",
        }

    unit_price = float(CATALOG_BY_NAME[item_name]["unit_price"])
    total_cost = round(unit_price * int(quantity), 2)
    available_cash = float(get_cash_balance(as_of_date))
    if available_cash < total_cost:
        current = int(get_stock_level(item_name, as_of_date)["current_stock"].iloc[0])
        return {
            "ordered": False,
            "item_name": item_name,
            "quantity": int(quantity),
            "cost": total_cost,
            "new_stock": current,
            "estimated_delivery_date": estimated,
            "reason": "Insufficient company cash balance to place restock order.",
        }

    create_transaction(item_name, "stock_orders", int(quantity), total_cost, as_of_date)
    ctx.deps.restocked_items[item_name] = int(quantity)
    new_stock_df = get_stock_level(item_name, as_of_date)
    new_stock = int(new_stock_df["current_stock"].iloc[0]) if not new_stock_df.empty else 0
    return {
        "ordered": True,
        "item_name": item_name,
        "quantity": int(quantity),
        "cost": total_cost,
        "new_stock": new_stock,
        "estimated_delivery_date": estimated,
        "reason": f"Restock order placed for {int(quantity)} units arriving {estimated}.",
    }


# ---------------------------------------------------------------------------
# 5. Quoting Agent & Tools (S05)
# ---------------------------------------------------------------------------

def _is_historical_scale_outlier(total_amount: float, explanation: str) -> bool:
    """Flag historical quotes whose ``total_amount`` appears skewed by 100x scaling."""
    if total_amount < 1000:
        return False
    dollar_matches = re.findall(r"\$([0-9,]+(?:\.[0-9]+)?)", explanation or "")
    for raw in dollar_matches:
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if val >= 10 and abs(total_amount - val * 100) < 150:
            return True
    return total_amount > 5000


def _select_discount_tier(total_units: int, subtotal: float) -> tuple[float, str]:
    """Return ``(discount_pct, tier_label)`` from deterministic bulk tiers."""
    if total_units >= 5000 or subtotal >= 1000.0:
        return 15.0, "Large Bulk (15%)"
    if total_units >= 1000 or subtotal >= 250.0:
        return 10.0, "Medium Bulk (10%)"
    if total_units >= 500 or subtotal >= 100.0:
        return 5.0, "Small Bulk (5%)"
    return 0.0, "Standard (0%)"


QUOTING_SYSTEM_PROMPT = """
You are the Quoting Agent for Munder Difflin / Beaver's Choice Paper Company.
Your sole responsibilities are consulting historical quote data and generating
accurate, competitive, catalog-grounded itemized quotes with transparent bulk
discount rationale.

Follow this exact workflow for every request:
1. Call `find_historical_quotes` using 1-2 short single-word keywords (e.g., an
   item type like "cardstock" or "glossy", or an event type like "ceremony").
   Use valid historical matches only for discount/tone context. Ignore any row
   marked `scale_outlier=True` and NEVER copy raw historical totals as prices.
2. Call `calculate_itemized_quote` with the exact canonical `paper_supplies`
   `item_name` values and positive quantities for fulfillable items only.
3. Copy EVERY numeric field (`items`, `subtotal`, `discount_pct`, `discount_amount`,
   `final_total`) verbatim from `calculate_itemized_quote` into your
   `QuoteProposal`. Do NOT recompute, round, or alter any number yourself.
4. Provide a clear, friendly, customer-safe `discount_rationale` explaining why
   the bulk discount tier applied (or why standard pricing applies), plus a brief
   `historical_reference_note` summarizing relevant past quote context (mention
   if historical outliers were ignored or no matches were found).
5. Never reveal internal cash balance, supplier costs, profit margins, raw DB
   errors, or malformed historical records ("Error parsing response.").
""".strip()

quoting_agent = Agent(
    llm_model,
    deps_type=OrderContext,
    output_type=QuoteProposal,
    system_prompt=QUOTING_SYSTEM_PROMPT,
)


@quoting_agent.tool
def find_historical_quotes(
    ctx: RunContext[OrderContext],
    search_terms: List[str],
    limit: int = 5,
) -> Dict:
    """Search historical quotes using concise keywords, filtering malformed rows.

    Wraps starter helper ``search_quote_history(search_terms, limit=...)``.
    Filters out ``total_amount <= 0`` or ``"Error parsing response"`` entries,
    falls back from multi-term SQL ``AND`` queries to individual keywords when
    needed, and flags likely 100x cents-scale outliers.
    """
    cleaned_terms = [t.strip() for t in search_terms if t and t.strip()]
    fetch_limit = max(int(limit) * 3, 15)

    def _collect_valid(terms: List[str]) -> List[Dict]:
        rows = search_quote_history(terms, limit=fetch_limit)
        out: List[Dict] = []
        for row in rows:
            amount = row.get("total_amount")
            explanation = str(row.get("quote_explanation") or "")
            if amount is None:
                continue
            try:
                amount_f = float(amount)
            except (TypeError, ValueError):
                continue
            if amount_f <= 0 or "error parsing response" in explanation.lower():
                continue
            out.append(
                {
                    "total_amount": round(amount_f, 2),
                    "quote_explanation": explanation[:300],
                    "job_type": row.get("job_type", ""),
                    "order_size": row.get("order_size", ""),
                    "event_type": row.get("event_type", ""),
                    "scale_outlier": _is_historical_scale_outlier(amount_f, explanation),
                }
            )
        return out

    used_fallback = False
    matches = _collect_valid(cleaned_terms) if cleaned_terms else _collect_valid([])

    if not matches and len(cleaned_terms) > 1:
        used_fallback = True
        seen_keys = set()
        for term in cleaned_terms:
            for item in _collect_valid([term]):
                dedup_key = (item["total_amount"], item["quote_explanation"][:80])
                if dedup_key not in seen_keys:
                    seen_keys.add(dedup_key)
                    matches.append(item)
                if len(matches) >= limit:
                    break
            if len(matches) >= limit:
                break

    trimmed = matches[: max(1, int(limit))]
    outlier_count = sum(1 for m in trimmed if m["scale_outlier"])
    return {
        "search_terms": cleaned_terms,
        "used_keyword_fallback": used_fallback,
        "match_count": len(trimmed),
        "outlier_count": outlier_count,
        "matches": trimmed,
    }


@quoting_agent.tool
def calculate_itemized_quote(
    ctx: RunContext[OrderContext],
    line_items: List[QuoteInputItem],
) -> Dict:
    """Compute a deterministic catalog-grounded quote with tiered bulk discounts.

    Uses exact ``paper_supplies`` unit prices and allocates discounts across line
    items so that ``sum(discounted_line_total) == final_total == subtotal - discount_amount``
    holds to the exact cent.
    """
    valid_lines: List[Dict] = []
    rejected_items: List[Dict] = []
    total_units = 0
    subtotal = 0.0

    for entry in line_items:
        canonical_name = (
            entry.item_name
            if entry.item_name in CATALOG_BY_NAME
            else next(
                (k for k in CATALOG_BY_NAME if k.lower() == entry.item_name.strip().lower()),
                None,
            )
        )
        if canonical_name is None:
            rejected_items.append(
                {
                    "item_name": entry.item_name,
                    "quantity": int(entry.quantity),
                    "reason": "Item is not in the paper_supplies catalog.",
                }
            )
            continue
        if entry.quantity <= 0:
            rejected_items.append(
                {
                    "item_name": canonical_name,
                    "quantity": int(entry.quantity),
                    "reason": "Quantity must be positive.",
                }
            )
            continue

        unit_price = float(CATALOG_BY_NAME[canonical_name]["unit_price"])
        line_sub = round(unit_price * int(entry.quantity), 2)
        total_units += int(entry.quantity)
        subtotal += line_sub
        valid_lines.append(
            {
                "item_name": canonical_name,
                "quantity": int(entry.quantity),
                "unit_price": unit_price,
                "line_subtotal": line_sub,
            }
        )

    subtotal = round(subtotal, 2)
    discount_pct, tier_label = _select_discount_tier(total_units, subtotal)

    if not valid_lines:
        return {
            "items": [],
            "subtotal": 0.0,
            "discount_pct": 0.0,
            "discount_amount": 0.0,
            "final_total": 0.0,
            "tier_label": "Standard (0%)",
            "discount_rationale": "No valid catalog items were available to quote.",
            "rejected_items": rejected_items,
        }

    raw_discounted = round(subtotal * (1.0 - discount_pct / 100.0), 2)
    if discount_pct > 0.0 and raw_discounted >= 20.0:
        final_total = float(int(raw_discounted))
        rounding_applied = raw_discounted != final_total
    else:
        final_total = raw_discounted
        rounding_applied = False

    discount_amount = round(subtotal - final_total, 2)

    # Allocate discounted totals proportionally and put any 1-cent residual on the largest line.
    allocated_items: List[Dict] = []
    if subtotal > 0:
        factor = final_total / subtotal
        running = 0.0
        for line in valid_lines:
            disc_line = round(line["line_subtotal"] * factor, 2)
            running += disc_line
            allocated_items.append({**line, "discounted_line_total": disc_line})
        residual = round(final_total - running, 2)
        if residual != 0.0:
            largest_idx = max(
                range(len(allocated_items)),
                key=lambda i: allocated_items[i]["line_subtotal"],
            )
            allocated_items[largest_idx]["discounted_line_total"] = round(
                allocated_items[largest_idx]["discounted_line_total"] + residual, 2
            )
    else:
        for line in valid_lines:
            allocated_items.append({**line, "discounted_line_total": 0.0})

    if discount_pct > 0.0:
        rounding_note = (
            " with friendly whole-dollar rounding down" if rounding_applied else ""
        )
        rationale = (
            f"Applied our {tier_label} discount based on your order volume "
            f"({total_units:,} total units, ${subtotal:.2f} subtotal){rounding_note}, "
            f"saving you ${discount_amount:.2f} off standard catalog pricing."
        )
    else:
        rationale = (
            f"Standard catalog pricing applies ({total_units:,} total units, "
            f"${subtotal:.2f} subtotal). Orders of 500+ units or $100.00+ qualify "
            "for bulk discounts starting at 5%."
        )

    return {
        "items": allocated_items,
        "subtotal": subtotal,
        "discount_pct": discount_pct,
        "discount_amount": discount_amount,
        "final_total": final_total,
        "tier_label": tier_label,
        "discount_rationale": rationale,
        "rejected_items": rejected_items,
    }


# ---------------------------------------------------------------------------
# 6. Sales / Fulfillment Agent & Tools (implemented in S06)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 7. Orchestrator Agent (implemented in S07)
# ---------------------------------------------------------------------------


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():
    
    print("Initializing Database...")
    init_database()
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    ############
    ############
    ############
    # INITIALIZE YOUR MULTI AGENT SYSTEM HERE
    ############
    ############
    ############

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        ############
        ############
        ############
        # USE YOUR MULTI AGENT SYSTEM TO HANDLE THE REQUEST
        ############
        ############
        ############

        # response = call_your_multi_agent_system(request_with_date)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
