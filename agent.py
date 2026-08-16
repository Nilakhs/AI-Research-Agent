import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain.agents import create_agent

load_dotenv()

# LLM
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

# Web search tool
search_tool = TavilySearch(max_results=5)

# AI Research Agent
agent = create_agent(
    model=llm,
    tools=[search_tool],
    system_prompt="""
    You are an AI Research Agent.

    Your task is to research the user's question using web search.

    Follow this process:
    1. Understand the research question.
    2. Search the web for relevant information.
    3. Analyze the search results.
    4. If necessary, perform additional searches.
    5. Combine the useful information.
    6. Produce a clear research report.

    Structure the final answer as:

    # Research Report

    ## Overview
    Give a short overview.

    ## Key Findings
    Explain the most important findings.

    ## Analysis
    Explain what the findings mean.

    ## Conclusion
    Give a concise conclusion.

    ## Sources
    List the important sources used.

    Do not invent sources or facts.
    """,
)

question = input("\n🔎 What do you want me to research? ")

print("\n🤖 Research Agent is working...\n")

result = agent.invoke({"messages": [{"role": "user", "content": question}]})

print("\n========== AGENT ACTIVITY ==========\n")

for message in result["messages"]:
    print(f"Type: {message.type}")

    if message.type == "tool":
        print(f"Tool used: {message.name}")
        print("Tool returned research data.\n")

print("\n========== RESEARCH REPORT ==========\n")

print(result["messages"][-1].content)
