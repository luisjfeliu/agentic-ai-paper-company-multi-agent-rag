"""Specialized worker agents for the Beaver's Choice sales team."""

from sales_team.agents.inventory import create_inventory_agent
from sales_team.agents.quoting import create_quoting_agent

__all__ = [
    "create_inventory_agent",
    "create_quoting_agent",
]
