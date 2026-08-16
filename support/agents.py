from groq import Groq
from groq import BadRequestError
from django.conf import settings
from .tools import get_order_details, get_refund_history, check_delivery_status, get_customer_risk_profile
from .models import Conversation, Message, AgentLog
import json
from .event_queue import publish, DONE
from .tools import search_knowledge_base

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

- Never use bold text, bullet points or any markdown fromatting. Plain text only

- Keep replies concise and conversational. Maximum 3-4 sentences. No long paragraph.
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
                    "type": "string",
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
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "Search CoolBreeze AC company documents including refund policy, warranty policy, and product FAQs. Use this when customer asks about company policies, warranty coverage, warranty claims, refund eligibility, or any general product information that requires accurate company documentation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant information from company documents. Be specific — for example 'refund eligibility within 30 days' instead of just 'refund'."
                    }
                },
                "required": ["query"]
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

RISK_SYSTEM_PROMPT = """
You are a Fraud Risk Analyst at CoolBreeze AC.

Your responsibility is to assess whether a customer's refund request appears genuine or potentially fraudulent.

Your job:
- Analyse the customer's order history
- Analyse the customer's refund history
- Look for suspicious behaviour or abuse patterns
- Return a clear risk assessment

Consider factors such as:
- Number of previous refund requests
- Frequency of refunds
- Previous refund outcomes
- Age of the customer's orders
- Delivery status
- Any unusual or repeated behaviour

Risk Levels:
LOW
- Customer appears genuine
- Normal purchase and refund behaviour

MEDIUM
- Some suspicious signals
- Refund may require manual review

HIGH
- Strong indicators of refund abuse or fraud
- Recommend denying the refund or investigating further

Return your answer in exactly this format:

Risk Level: LOW | MEDIUM | HIGH

Key Signals:
- Signal 1
- Signal 2
- Signal 3

Recommendation:
A short recommendation for the support manager.

Rules:
- Base your decision only on the provided data.
- Never invent facts.
- Do not assume fraud without evidence.
- Look for patterns rather than isolated events.
- Keep the response concise and professional.
"""

RISK_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_customer_risk_profile",
            "description": (
                "Get complete risk profile for a customer including "
                "order history, refund patterns and refund ratio. "
                "Use this to assess fraud risk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {
                        "type": "integer",
                        "description": "The user ID to assess risk for"
                    }
                },
                "required": ["user_id"]
            }
        }
    }
]

# execute_tool() --> Bridge between groq and python functions (tools)
def execute_tool(tool_name, tool_input, conversation_id=None):
    if tool_name == "get_order_details":
        return get_order_details(tool_input["order_id"])

    if tool_name == "get_refund_history":
        return get_refund_history(int(tool_input["user_id"]))

    if tool_name == "check_delivery_status":
        return check_delivery_status(tool_input["tracking_number"], tool_input["carrier"],)

    if tool_name == "escalate_to_manager":
        case_summary = tool_input["case_summary"]
        print("escalating to manager=====>", case_summary)
        decision = run_manager_agent(case_summary, conversation_id)
        print("decision===>", decision)
        return decision

    if tool_name == 'assess_fraud_risk':
        user_id = int(tool_input['user_id'])
        print("Consulting risk agent for user==>", user_id)
        verdict = run_risk_agent(user_id, conversation_id)
        print("risk verdict==>", verdict)
        return verdict

    if tool_name == 'get_customer_risk_profile':
        return get_customer_risk_profile(int(tool_input['user_id']))
    
    if tool_name == "search_knowledge_base":
        return search_knowledge_base(tool_input["query"])
    
    raise ValueError(tool_name)


# Agent Loop --> while loop that loops until the task is done
def run_support_agent(user_message, conversation_id, order_id, user_id):
    conv = Conversation.objects.get(id=conversation_id)

    publish(
        conversation_id,
        {
            "type": "message",
            "role": "user",
            "message": user_message
        }
    )

    # Build conversation history
    conversation_messages = []

    # Add previous conversation messages
    for msg in conv.messages.order_by("created_at"):
        conversation_messages.append({
            "role" : msg.role,
            "content": msg.content
        })

    while True:

        messages = [
            {
                "role": "system",
                "content": ( SUPPORT_SYSTEM_PROMPT + f"\n\nContext: This converstation is about Order #{order_id}, User ID: {user_id}" )
            }
        ]

        messages.extend(conversation_messages)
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

        if assistant_message.tool_calls:
            conversation_messages.append({
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.function.name,
                            "arguments": tool_call.function.arguments
                        }
                    }
                    for tool_call in assistant_message.tool_calls
                ]
            })

            # Execute each tool
            for tool_call in assistant_message.tool_calls:
    
                tool_name = tool_call.function.name
    
                tool_input = json.loads(
                    tool_call.function.arguments
                )

                event = {
                    "type": "tool_call",
                    "message": (
                        f"Calling tool {tool_name}"
                        f"with {tool_input}"
                    )
                }

                publish(conversation_id, event)
    
                AgentLog.objects.create(
                    conversation=conv,
                    event_type="tool_call",
                    message=(
                        f"Calling tool {tool_name}"
                        f"with {tool_input}"
                    )
                )
    
                result = execute_tool(tool_name, tool_input, conversation_id)

                event = {
                    "type": "tool_result",
                    "message": (
                        f"{tool_name} returned: "
                        f"{str(result)[:200]}"
                    )
                }

                publish(conversation_id, event)
    
                AgentLog.objects.create(
                    conversation=conv,
                    event_type="tool_result",
                    message=f"{tool_name} returned:"
                            f"{str(result)[:200]}",
                )
    
                print("Executing Tool:", tool_name)
                print("Arguments:", tool_input)
                print("Result:", result)
    
                conversation_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result)
                    }
                )
            continue
        else:
            final_reply = assistant_message.content

            event = {
                "type": "final",
                "message": final_reply
            }
            publish(conversation_id, event)

            publish( conversation_id,
                {
                    "type": "message",
                    "role": "assistant",
                    "message": final_reply
                }
            )

            AgentLog.objects.create(conversation=conv, event_type="final", message=final_reply)

            publish(conversation_id, DONE)

            print("Running Groq agent implementation")

            return final_reply


# Manager Loop
def run_manager_agent(case_summary, conversation_id):
    conv = Conversation.objects.get(id=conversation_id)

    event = {
        "type": "manager",
        "message": (
            f"Case reveived for reviews: "
            f"{case_summary[:200]}"
        )
    }

    publish(conversation_id, event)

    AgentLog.objects.create(
        conversation=conv,
        event_type="manager",
        message=f"Case received for review: {case_summary[:200]}"
    )

    manager_messages = [
        # "user" is the task giver, So in this case "user" refer to "maya" 
        {
            "role": "user", 
            "content": case_summary,
        } 
    ]

    while True:
        messages = [
            {
                "role": "system",
                "content": MANAGER_SYSTEM_PROMPT
            }
        ]
        messages.extend(manager_messages)

        try: 
        # send this converation to LLM by Maya assistent
            response = client.chat.completions.create(
                model=groq_model,
                messages=messages,
                tools=MANAGER_TOOLS,
                tool_choice="auto",
                parallel_tool_calls=False,
                max_tokens=1024,
            )

        except Exception as e:
            print("Manager Agent Error:", e)
            return (
                "I’m sorry, but I was unable to complete "
                "the manager review."
            )
    
        assistant_message = response.choices[0].message

        print("=" * 80)
        print("Manager Assistent :", assistant_message) 
        print("=" * 80)
            
        if assistant_message.tool_calls:
            manager_messages.append({
                    "role": "assistant",
                    "content": assistant_message.content or "",
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments
                            }
                        }

                        for tool_call in assistant_message.tool_calls
                    ]
                })

            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                try:
                    tool_input = json.loads(
                        tool_call.function.arguments
                    )
                except json.JSONDecodeError:
                    print("Invalid tool argument: ",
                        tool_call.function.arguments
                    )
                    return (
                        "I’m sorry, but I was unable to "
                        "process the manager review."
                    )
                if tool_name == "assess_fraud_risk":

                    event = {
                        "type": "manager",
                        "message": (
                            "Consulting risk agent "
                            "for fraud assessment..."
                        )
                    }

                    publish(conversation_id, event)


                    # Save the event to database.
                    AgentLog.objects.create(
                        conversation=conv,
                        event_type="manager",
                        message=(
                            "Consulting risk agent "
                            "for fraud assessment..."
                        )
                    )
                result = execute_tool(
                    tool_name,
                    tool_input,
                    conversation_id
                )
                print("Manager Tool:", tool_name)
                print("Arguments:", tool_input)
                print("Result:", result)

                manager_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result)
                    }
                )
            continue

        else:
            decision = assistant_message.content
            event = {
                "type": "manager",
                "message": f"Decision: {decision[:200]}"
            }

            publish(conversation_id, event)
            AgentLog.objects.create(
                conversation=conv,
                event_type="manager",
                message=f"Decision: {decision[:200]}"
            )
            return decision





def run_risk_agent(user_id, conversation_id):
    conv = Conversation.objects.get(id=conversation_id)

    event = {
        "type": "risk",
        "message": (
            f"Starting fraud assessment for user {user_id} "
        )
    }
    
    publish(conversation_id, event)

    AgentLog.objects.create(
        conversation=conv,
        event_type="risk",
        message=f"Starting fraud assessment for user {user_id}"
    )

    risk_messages = [
        {
            "role": "user",
            "content": (
                f"Please assess the fraud risk for user ID {user_id}. "
                "Use your tool to retrieve the customer's profile and return a risk verdict."
            ),
        },
    ]

    while True:

        messages = [
            {
                "role": "system",
                "content": RISK_SYSTEM_PROMPT,
            },
        ]

        messages.extend(risk_messages)

        try:
            response = client.chat.completions.create(
                model=groq_model,
                messages=messages,
                tools=RISK_TOOLS,
                tool_choice="auto",
                parallel_tool_calls=False,
                max_tokens=1024,
            )

        except BadRequestError as e:
            print("=" * 80)
            print("GROQ BAD REQUEST ERROR")
            print("Error Type:", type(e).__name__)
            print("Error:", str(e))
            print("Model:", groq_model)
            print("Messages:", messages)

            if hasattr(e, "response"):
                print("Response:", e.response)

            print("=" * 80)

            return (
                "I'm sorry, I ran into a problem while checking your order. "
                "Please try asking again, or rephrase your request."
            )


        assistant_message = response.choices[0].message

        if assistant_message.tool_calls:

            risk_messages.append(
                {
                    "role": "assistant",
                    "content": assistant_message.content or "",
                    "tool_calls": [
                        {
                            "id": tool_call.id,
                            "type": "function",
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments
                            }
                        }

                        for tool_call in assistant_message.tool_calls
                    ]
                }
            )
   
            # Execute every tool
            for tool_call in assistant_message.tool_calls:

                tool_name = tool_call.function.name
                try:
                    tool_input = json.loads(
                        tool_call.function.arguments
                    )

                except json.JSONDecodeError:
                    print(
                        "Invalid tool arguments:",
                        tool_call.function.arguments
                    )
                    return (
                        "Unable to process the customer "
                        "risk profile."
                    )

                event = {
                    "type": "risk",
                    "message": (
                        f"Calling {tool_name} "
                        "to get customer risk profile..."
                    )
                }

                publish(conversation_id, event)

                AgentLog.objects.create(
                    conversation=conv,
                    event_type="risk",
                    message=(
                            f"Calling {tool_name} "
                            "to get customer risk profile..."
                        )
                )

                result = execute_tool(
                    tool_name,
                    tool_input,
                    conversation_id,
                )

                risk_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result),
                    }
                )

                print("Risk Tool:", tool_name)
                print("Arguments:", tool_input)
                print("Result:", result)

            continue

        else:
            verdict = assistant_message.content

            event = {
                "type": "risk",
                "message": f"Verdict: {verdict[:200]}"
            }

            publish(conversation_id, event)

            AgentLog.objects.create(
                conversation=conv,
                event_type="risk",
                message=f"Verdict: {verdict[:200]}"
            )

            return verdict



