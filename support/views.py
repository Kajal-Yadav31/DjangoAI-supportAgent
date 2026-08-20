from django.shortcuts import render, get_object_or_404
import json
from django.http import JsonResponse, StreamingHttpResponse
from orders.models import Order
from .models import Conversation, Message
from support.agents import run_support_agent
from .event_queue import subscribe , unsubscribe, DONE, publish
from django.contrib.admin.views.decorators import staff_member_required
from .langchain_agents import run_support_agent_langchain



# Create your views here.
def chat(request, order_id):
    if request.method == 'POST':
        data = json.loads(request.body)
        user_message = data.get("message")

        if not user_message:
            return JsonResponse({"error":"Empty message"}, status=400)

        order = get_object_or_404(Order, id=order_id, user=request.user)

        conversation, created = Conversation.objects.get_or_create(user=request.user, order=order)

        Message.objects.create(conversation=conversation, role="user", content=user_message)

        event = {"type": "user_message", "message": user_message, "name": request.user.first_name}

        publish(conversation.id, event)

        # sending user message and converstation to LLM
        # reply = run_support_agent(user_message, conversation.id, order.id, request.user.id)

        reply = run_support_agent_langchain(user_message, conversation.id, order.id, request.user.id)


        # Storing the LLM reply
        Message.objects.create(conversation=conversation, role="assistant", content=reply)


        return JsonResponse({"reply":reply})


@staff_member_required
def dashboard(request):
    conversations = Conversation.objects.all().order_by("-created_at")
    context = {
        'conversations':conversations,
    }
    return render(request, "support/dashboard.html", context)


@staff_member_required
def conversation_detail(request, conversation_id):
    conversation = get_object_or_404(Conversation, id=conversation_id)
    messages = conversation.messages.order_by("created_at")
    agentlogs = conversation.agentlogs.order_by("created_at")
    context = {
        "conversation":conversation,
        "messages": messages,
        "agentlogs": agentlogs
    }
    return render(request, "support/conversation_detail.html", context)


@staff_member_required
def conversation_stream(request, conversation_id):
    q = subscribe(conversation_id)

    def event_stream(conversation_id):
        try:
            while True:
                event = q.get() # this will wait for the next event
                if event == DONE:
                    break
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            unsubscribe(conversation_id, q)

            

    return StreamingHttpResponse(event_stream(conversation_id), content_type="text/event-stream")

