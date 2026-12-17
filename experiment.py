from src.conversation import conversation_graph
from langchain_core.messages import HumanMessage

config = {
    "configurable": {
        "thread_id": "conversation_1"
    }
}

questions = [
    "What is Kubernetes?",
    "What is its smallest deployable unit?"
]

for question in questions:
    result = conversation_graph.invoke({
        "messages": [HumanMessage(content=question)]
    }, config=config)

    print("Question:", question)
    print("Rewritten:", result["standalone_question"])
    print("Answer:", result["messages"][-1].content)
    print("Total messages:", len(result["messages"]))
    print()