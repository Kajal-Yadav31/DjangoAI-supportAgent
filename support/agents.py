from groq import Groq
from groq import BadRequestError
from django.conf import settings
from .tools import get_order_details, get_refund_history, check_delivery_status
from .models import Conversation, Message, AgentLog
import json


client=Groq(
        api_key=settings.GROQ_API_KEY
    )

groq_model = settings.GROQ_MODEL


# SUPPORT SYSTEM PROMPT --> Maya's job description
SUPPORT_SYSTEM_PROMPT = """
You are Maya, a customer support agent at CoolBreeze AC.
You help customers with issues related to their AC orders.

Your responsibilities:
- Use only the minimum number of tools required.
- Check order details when the customer asks about an order.
- Check refund history ONLY if the customer asks about refunds, refund status, cancellation, compensation, or requests a refund.
- Never call refund tools for delivery or tracking questions.

Your personality:
- Friendly and professional
- Patient even when customer is angry
- Clear and concise in your replies
- No emojies

Important rules:
- Always check order details first before responding
- Never approve or deny a refund yourself
- If refund decision is needed — tell customer you are checking with your team
- Never use bold text, bullet points or any markdown formatting. Plain text only.
- Keep replies concise and conversational. Maximum 3-4 sentences. No long paragraphs.

Tool Rules:
- Tool calls are internal. Never print or expose them to the user.
- Never write text such as <function=...> or any XML/JSON representing tool calls.
- After receiving a tool result, use that result to answer naturally.
- Never call the same tool twice unless the user explicitly asks for updated information.
- Never guess tool inputs.
- Call check_delivery_status only if get_order_details returned both a non-empty tracking_number and carrier.
- Never call get_refund_history unless the customer explicitly asks for:
  - refund
  - refund status
  - refund history
  - cancellation
  - compensation

- If the customer is asking only about:
  - order status
  - shipment
  - tracking
  - courier
  - delivery

then do NOT call get_refund_history.

- After checking delivery status, answer the customer immediately.

- Never call unrelated tools after answering the user's question.

- Never chain tools unless absolutely necessary.
"""

MANAGER_SYSTEM_PROMPT = """
You are a senior support manager at CoolBreeze AC.
A support agent has escalated a customer case to you for a refund decision.

Your responsibilities:
- Review the case summary carefully
- Consider the customer's refund history
- Make a fair and final refund decision
- Give a clear reason for your decision

Your decision options:
- Approve refund — if the case is genuine and within policy
- Deny refund — if the case is suspicious or outside policy
- Escalate to risk team — if you suspect fraud

Important rules:
- Be fair but firm
- Base decision on facts — not emotions
- Always give a specific reason for your decision
- Keep your response concise and professional
"""


# SUPPORT TOOLS --> Tool schemas, that AI Agents will read

SUPPORT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": (
                "Return order information including order status, carrier, "
                "tracking number, delivery address and amount. "
                "Call this first whenever the customer asks about an order."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "integer",
                        "description": "Order ID"
                    }
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_refund_history",
            "description": (
                "Call this ONLY if the customer explicitly asks about refunds, "
                "refund status, refund history, compensation, cancellation, or "
                "requests a refund. Never call this tool when the customer is only "
                "asking about delivery status or tracking."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "Customer user id"
                    }
                },
                "required": ["user_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_delivery_status",
            "description": (
                "Check the shipment status of an order using the tracking number "
                "and carrier. Only call this function if BOTH 'tracking_number' "
                "and 'carrier' are available from get_order_details(). "
                "Never call this function if either value is empty, null, or "
                "missing. Never invent or guess a tracking number or carrier. "
                "If tracking information is unavailable, tell the customer that "
                "the order has not yet been shipped or tracking is not yet available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tracking_number": {
                        "type": "string",
                        "description": "The shipment tracking number returned by get_order_details()."
                    },
                    "carrier": {
                        "type": "string",
                        "description": "The shipping carrier returned by get_order_details(), such as BlueDart or Delhivery."
                    }
                },
                "required": ["tracking_number", "carrier"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_manager",
            "description": (
                "Escalate the case to the manager for a refund decision. "
                "Always include the customer's user_id in the case summary "
                "so the manager can accurately assess fraud risk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "case_summary": {
                        "type": "string",
                        "description": (
                            "Complete case summary. Must include customer user_id, "
                            "order details, refund history, and customer complaint. "
                            "Start the summary with 'Customer User ID: X'."
                        )
                    }
                },
                "required": ["case_summary"]
            }
        }
    }
]

MANAGER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "assess_fraud_risk",
            "description": "Consult the risk agent to assess fraud risk for a customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "Customer user id"
                    }
                },
                "required": ["user_id"]
            }
        }
    }
]


# execute_tool() --> Bridge between groq and python functions (tools)
def execute_tool(tool_name, tool_input):
    if tool_name == "get_order_details":
        return get_order_details(tool_input["order_id"])

    if tool_name == "get_refund_history":
        return get_refund_history(tool_input["user_id"])

    if tool_name == "check_delivery_status":
        return check_delivery_status(tool_input["tracking_number"], tool_input["carrier"],)

    if tool_name == "escalate_to_manager":
        case_summary = tool_input["case_summary"]
        print("escalating to manager=====>", case_summary)
        decision = run_manager_agent(case_summary)
        print("decision===>", decision)
        return decision

    raise ValueError(tool_name)


# Agent Loop --> while loop that loops until the task is done
def run_support_agent(user_message, conversation_id, order_id, user_id):
    conv = Conversation.objects.get(id=conversation_id)

    # Build conversation history
    messages = [
        {
            "role": "system",
            "content": SUPPORT_SYSTEM_PROMPT + f"\n\nContext: This converstation is about Order #{order_id}, User ID: {user_id}"
        }
    ]

    # Add previous conversation messages
    for msg in conv.messages.order_by("created_at"):
        messages.append({
            "role" : msg.role,
            "content": msg.content,
        })

    while True:
    # send this converation to LLM
        try: 
            response = client.chat.completions.create(
            model=groq_model,
            messages=messages,
            tools=SUPPORT_TOOLS,
            tool_choice="auto",
            parallel_tool_calls=False,
            max_tokens=1024,
            )
        except BadRequestError as e:
            print(e)

            return (
            "I'm sorry, I ran into a problem while checking your order. "
            "Please try asking again, or rephrase your request."
        )

        assistant_message = response.choices[0].message

        print("=" * 80)
        print("Assistant:", assistant_message)
        print("=" * 80)

        # If there are no tool calls, we're done
        if not assistant_message.tool_calls:
            return assistant_message.content


        # Save assistant tool request into conversation history
        messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in assistant_message.tool_calls
                ],
            }
        )

      
        # Execute each tool
        for tool_call in assistant_message.tool_calls:

            tool_name = tool_call.function.name

            tool_args = json.loads(
                tool_call.function.arguments
            )

            print("Tool:", tool_name)
            print("Arguments:", tool_args)

            result = execute_tool(tool_name, tool_args)

            print("Result:", result)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                }
            )


# Manager Loop
def run_manager_agent(case_summary):

    manager_messages = [
        {
            "role": "system",
            "content": MANAGER_SYSTEM_PROMPT,
        },
        # "user" is the task giver, So in this case "user" refer to "maya" 
        {
            "role": "user", 
            "content": case_summary,
        } 
    ]

    while True:
        try: 
        # send this converation to LLM by Maya assistent
            response = client.chat.completions.create(
                model=groq_model,
                messages=manager_messages,
                tools=MANAGER_TOOLS,
                tool_choice="auto",
                parallel_tool_calls=False,
                max_tokens=1024,
            )

        except BadRequestError as e:
            print("=" * 80)
            print("Groq Error")
            print(e)
            print("=" * 80)

            raise
    
        assistant_message = response.choices[0].message
            
    
        # If there are no tool calls, we're done
        if not assistant_message.tool_calls:
            return assistant_message.content


        # Save assistant message
        manager_messages.append(
            {
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in assistant_message.tool_calls
                ],
            }
        )
        # Execute every tool
        for tool_call in assistant_message.tool_calls:

            tool_name = tool_call.function.name
            tool_args = json.loads(tool_call.function.arguments)

            result = execute_tool(tool_name, tool_args)

            manager_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                }
            )



# Order details
# Where is my order?
# Show my order details.
# What is my order status?
# When did I place my order?
# What is my delivery address?
# How much did I pay?

# Delivery
# Has my order shipped?
# Track my package.
# Where is my shipment?
# What's the latest tracking update?
# Why is my delivery delayed?
# Which courier is handling my order?
# Refunds
# I want a refund.
# Show my refund history.
# Have I requested a refund before?
# What's the status of my refund?
# General support
# My AC hasn't arrived.
# My order is delayed.
# I received the wrong product.
# I need help with my order.