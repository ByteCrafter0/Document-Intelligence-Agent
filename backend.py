import os
from functools import lru_cache
from typing import TypedDict, Annotated, Literal
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS  # store for vector embeddings
from dotenv import load_dotenv

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class State(TypedDict):
    Document: str          # path to the PDF (empty / missing = no document)
    messages: Annotated[list, add_messages]  # Store message history
    summary: str
    query_type: str  # User send query


llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.1)

def router(state: State) -> Literal["qa_node", "general_node"]:
    # Route to QA if a document is present, otherwise general chat
    if state.get("Document"):
        return "qa_node"
    return "general_node"


@lru_cache(maxsize=8)  # build the index once per PDF, not on every question
def build_retriver(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(document)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": 4})


def summarizer_node(state: State) -> dict:
    # No document, or already summarized -> nothing to do
    if not state.get("Document") or state.get("summary"):
        return {"summary": state.get("summary", "")}
    pages = PyPDFLoader(state["Document"]).load()
    document = "\n".join(p.page_content for p in pages)
    response = llm.invoke(
        "You are a document intelligence assistant. Summarize the document below "
        "concisely. Cover: document type and purpose, key people/organizations, "
        "important dates, amounts and figures, main decisions or findings, and any "
        "risks or action items. Use only the document; do not invent anything.\n\n"
        f"Document:\n{document}"
    )
    return {"summary": response.content}


def qa_node(state: State) -> dict:
    question = state["messages"][-1].content
    docs = build_retriver(state["Document"]).invoke(question)
    context = "\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}]\n{d.page_content}" for d in docs
    )
    response = llm.invoke(
        "You are a document intelligence assistant. Answer the question using ONLY "
        "the document excerpts below. Copy numbers, dates and names exactly as "
        "written, include important conditions or exceptions, and mention the page "
        "number. If the answer is not in the excerpts, say "
        "'I couldn't find this in the document.' Do not guess.\n\n"
        f"Document excerpts:\n{context}\n\n"
        f"Question: {question}"
    )
    return {"messages": [("ai", response.content)]}


def general_node(state: State) -> dict:
    response = llm.invoke(state["messages"])
    return {"messages": [("ai", response.content)]}


graph = StateGraph(State)

graph.add_node("summarizer_node", summarizer_node)
graph.add_node("qa_node", qa_node)
graph.add_node("general_node", general_node)

graph.add_edge(START, "summarizer_node")

# after summarizing, router picks QA (document present) or general chat
graph.add_conditional_edges("summarizer_node", router)

graph.add_edge("qa_node", END)
graph.add_edge("general_node", END)

app = graph.compile()




if __name__ == "__main__":
    print("Welcome to the Document Intelligence Assistant\n")

    pdf_path = input("Enter PDF path (or press Enter for general chat): ").strip().strip('"')

    if pdf_path and not os.path.isfile(pdf_path):
        print("File not found. Starting general chat instead.")
        pdf_path = ""

    summary = ""
    if pdf_path:
        print("\nReading and summarizing your document...\n")
        summary = summarizer_node({"Document": pdf_path, "summary": ""})["summary"]
        print(f"Summary:\n{summary}\n")

    print("Ask your questions (type 'exit' to quit).")

    history = []  # keeps the conversation across turns

    while True:
        user_query = input("\nYou: ").strip()

        if not user_query:
            continue
        if user_query.lower() in ["exit", "quit"]:
            break

        result = app.invoke({
            "Document": pdf_path,
            "summary": summary,  # already set, so the summarizer is skipped
            "messages": history + [("human", user_query)],
        })

        history = result["messages"]
        print(f"\nAssistant: {result['messages'][-1].content}")