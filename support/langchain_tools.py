from langchain.tools import tool
from .tools import (
    get_order_details as _get_order_details,
    get_refund_history as _get_refund_history,
    check_delivery_status as _check_delivery_status,
    get_customer_risk_profile as _get_customer_risk_profile,
    search_knowledge_base as _search_knowledge_base
)



@tool
def get_order_details(order_id: int) -> dict:
    """Return order information including order status, carrier, tracking number, delivery address and amount. Call this first whenever the customer asks about an order."""
    return _get_order_details(order_id)


@tool
def get_refund_history(user_id: int)-> dict:
    """Call this ONLY if the customer explicitly asks about refunds, refund status, refund history, compensation, cancellation, or requests a refund. Never call this tool when the customer is only asking about delivery status or tracking."""
    return _get_refund_history(user_id)


@tool
def check_delivery_status(tracking_number: str, carrier:str)-> dict:
    """Check the shipment status of an order using the tracking number and carrier. Only call this function if BOTH 'tracking_number' and 'carrier' are available from get_order_details(). Never call this function if either value is empty, null, or missing. Never invent or guess a tracking number or carrier. If tracking information is unavailable, tell the customer that the order has not yet been shipped or tracking is not yet available."""
    return _check_delivery_status(tracking_number, carrier)


@tool
def search_knowledge_base(query: str)-> dict:
    """Search CoolBreeze AC company documents including refund policy, warranty policy, and product FAQs. Use this when customer asks about company policies, warranty coverage, warranty claims, refund eligibility, or any general product information that requires accurate company documentation."""
    return _search_knowledge_base(query)

@tool
def get_customer_risk_profile(user_id: int) -> dict:
    """Get complete risk profile for a customer including, order history, refund patterns and refund ratio. Use this to assess fraud risk."""
    return _get_customer_risk_profile(user_id)