from langchain_groq import ChatGroq
from langchain.tools import tool
from django.conf import settings
from langchain.agents import create_agent
from .langchain_tools import get_order_details, get_refund_history, check_delivery_status, search_knowledge_base, get_customer_risk_profile
from .agents import SUPPORT_SYSTEM_PROMPT, MANAGER_SYSTEM_PROMPT, RISK_SYSTEM_PROMPT
from langgraph.checkpoint.memory import InMemorySaver
from .models import Conversation, AgentLog
from langchain.agents.middleware import wrap_tool_call
from .event_queue import publish, DONE  

llm = ChatGroq(
    model=settings.GROQ_MODEL ,
    temperature=0,
    api_key=settings.GROQ_API_KEY
)

SUPPORT_TOOLS = [get_order_details, get_refund_history, check_delivery_status, search_knowledge_base]

checkpointer = InMemorySaver()



def run_support_agent_langchain(user_message, conversation_id, order_id, user_id):
    conv = Conversation.objects.get(id=conversation_id)

    @tool
    def esclate_to_manager(case_summary: str) -> dict:
        """Escalate the case to the manager for a refund decision. Always include the customer's user_id in the case summary so the manager can accurately assess fraud risk."""
        return run_manager_agent_langchain(case_summary, conversation_id)

    config = {"configurable": {"thread_id": str(conversation_id)}}

    contextual_message = f"[Context: This converstation is about Order #{order_id}, User ID: {user_id}] {user_message}"

    @wrap_tool_call
    def log_tool_calls_middleware(request, handler):
        # Before tool execution
        print("About to call a tool")
        tool_name = request.tool_call["name"]
        tool_args = request.tool_call["args"]

        event = {"type": "tool_call", "message": ( f"Calling tool {tool_name}" f"with {tool_args}")}
        publish(conversation_id, event)

        # log tool calls to agentLog model 
        AgentLog.objects.create(conversation=conv, event_type="tool_call", message=(f"Calling tool {tool_name}"f"with {tool_args}"))

        result = handler(request)  # this is where the tools are being executed

        # After tool  execution
        print("Tool call finished")

        event = {"type": "tool_result", "message": (f"{tool_name} returned: " f"{str(result.content)[:200]}")}
        
        publish(conversation_id, event)

        # log tool result
        AgentLog.objects.create(conversation=conv, event_type="tool_result", message=f"{tool_name} returned:" f"{str(result.content)[:200]}")

        return result

    support_agent = create_agent(
    model=llm,
    tools=SUPPORT_TOOLS + [esclate_to_manager],
    system_prompt=SUPPORT_SYSTEM_PROMPT,
    checkpointer=checkpointer, 
    middleware=[log_tool_calls_middleware]
    )


    result = support_agent.invoke(
        {"messages": [{"role": "user", "content": contextual_message}]},
        config = config,
    )
    final_reply = result["messages"][-1].content

    event = {"type": "final", "message": final_reply}
    publish(conversation_id, event)
    
    publish(conversation_id, { "type": "message", "role": "assistant",  "message": final_reply})
    
    AgentLog.objects.create(conversation=conv, event_type="final", message=final_reply)

    publish(conversation_id, DONE)

    return final_reply


def run_manager_agent_langchain(case_summary, conversation_id):
    conv = Conversation.objects.get(id=conversation_id)

    @tool
    def access_fraud_risk(user_id: int)-> dict:
        """Consult the risk agent to assess fraud risk for a customer. USe this when refund looks suspicious or customer has multiple refund requests. Pass the user_id to get a risk verdict."""
        return run_risk_agent_langchain(user_id, conversation_id)

    event = {"type": "manager", "message": (f"Case reveived for reviews: " f"{case_summary[:200]}")}
    publish(conversation_id, event)
    
    AgentLog.objects.create(conversation=conv, event_type="manager", message=f"Case received for review: {case_summary[:200]}")

    @wrap_tool_call
    def log_manager_tool_calls_middleware(request, handler):
        event = {"type": "manager", "message": "Consulting risk agent for fraud assessment..."}
        publish(conversation_id, event)

        # Save the event to database.
        AgentLog.objects.create(conversation=conv, event_type="manager", message= "Consulting risk agent for fraud assessment...")

        result = handler(request)
        return result

    manager_agent = create_agent(
        model=llm,
        system_prompt=MANAGER_SYSTEM_PROMPT,
        tools=[access_fraud_risk],
    )

    result = manager_agent.invoke({
        "messages": [{"role": "user", "content": case_summary}]
    })

    decision = result["messages"][-1].content

    event = {"type": "manager", "message": f"Decision: {decision[:200]}"}
    
    publish(conversation_id, event)
    AgentLog.objects.create(conversation=conv, event_type="manager", message=f"Decision: {decision[:200]}")
    
    return decision


def run_risk_agent_langchain(user_id, conversation_id):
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
    risk_agent = create_agent(
        model=llm,
        system_prompt=RISK_SYSTEM_PROMPT,
        tools=[get_customer_risk_profile]
    )
    result = risk_agent.invoke({
        "messages": [{"role": "user", "content": f"Please assess the fraud risk for user ID {user_id}. Use your tool to retrieve the customer's profile and return a risk verdict."}]
    })

    verdict = result["messages"][-1].content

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



