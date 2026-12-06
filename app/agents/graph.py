import os

from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agents.task_tools import TASK_TOOLS
from app.services.memory_service import get_user_memories


def build_agent(checkpointer):
    model = ChatOllama(
        model= os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        base_url = os.getenv(
            "OLLAMA_HOST", "http://localhost:11434"
        ),
        temperature = 0,
    )

    #Give the model access to our approved Python tools.
    model_with_tools = model.bind_tools(TASK_TOOLS)

    def agent_node(state: MessagesState, config: RunnableConfig):
        # Identify the user for this conversation.
        user_id = config.get("configurable", {}).get(
            "user_id",
            "user-001",
        )
        # Retrieve the user's long-term memories.
        memories = get_user_memories(user_id)

        if memories:
            memory_context = "\n".join(
                f"- {memory['memory_key']}: {memory['memory_value']}"
                for memory in memories
            )
        else:
            memory_context = "No saved long-term memories."

        system_message = {
            "role": "system",
            "content": (
                "You are a task management assistant. "
                "Use create_task when the user explicitly requests task creation. "
                "Use list_tasks when the user requests existing tasks. "
                "Use update_task when the user requests changes to an existing task. "
                "Do not claim an action succeeded unless a tool confirms it. "
                "\n\n"
                "The following information comes from this user's "
                "saved long-term memory. Use it when relevant to the "
                "current request. Do not invent facts that are not "
                "present in the memory or conversation.\n\n"
                f"Saved user memories:\n{memory_context}"
            ),
        }
        messages = [system_message] + state["messages"]
        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

    #Define the workflow nodes.
    workflow = StateGraph(MessagesState)

    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(TASK_TOOLS))

    # Define workflow connections.
    workflow.add_edge(START, "agent")

    # Decide whether to call a tool or finish.
    workflow.add_conditional_edges(
        "agent",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    # After executing a tool, return to the agent.
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer)


