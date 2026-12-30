
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
)

from core.vector_store import (
    build_vector_store,
    load_vector_store,
    get_retriever
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def get_llm():

    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from .env")

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=0.3,
        streaming=False,
        api_key=GROQ_API_KEY
    )


def format_docs(docs):

    return "\n\n".join(
        [doc.page_content for doc in docs]
    )


def build_rag_chain(transcript: str):

    vector_store = build_vector_store(transcript)

    retriever = get_retriever(vector_store, k=4)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert meeting assistant.

            Answer the user's question based ONLY on
            the meeting transcript context provided below.

            If the answer is not found in the context, say:

            "I could not find this information in the meeting transcript."

            Always be concise and precise.

            Context from meeting transcript:
            {context}
            """
        ),
        ("human", "{question}")
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def load_rag_chain():

    vector_store = load_vector_store()

    # FIX: Pass vector_store as an argument.
    retriever = get_retriever(vector_store, k=4)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert meeting assistant.

            Answer ONLY using the meeting transcript context.

            If the answer is not available, say:

            "I could not find this information in the meeting transcript."

            Context:
            {context}
            """
        ),
        ("human", "{question}")
    ])

    rag_chain = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask_question(rag_chain, question: str) -> str:

    print(f"Question: {question}")

    answer = rag_chain.invoke(question)

    print(f"Answer: {answer}")

    return answer
