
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

    if not docs:
        return "No relevant transcript information found."

    return "\n\n".join(
        [doc.page_content for doc in docs]
    )


def create_rag_chain(vector_store, summary):

    # Retrieve more relevant chunks.
    retriever = get_retriever(vector_store, k=8)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are an intelligent AI Story and Video Analyst.

            Your job is not just to search the transcript.
            Your job is to understand, analyze and explain
            the complete story or video.

            You have two sources of information:

            1. GLOBAL SUMMARY:
            This provides an overall understanding of the
            complete story, its events, themes and conclusions.

            2. RETRIEVED TRANSCRIPT:
            This provides specific details, character names,
            conversations and events.

            YOUR INSTRUCTIONS:

            A. For questions about:
            - Story conclusion
            - Moral or lesson
            - Main message
            - Theme
            - Character development
            - Overall meaning

            Analyze the global summary and retrieved transcript.
            Think about the complete story before answering.

            Do not simply say information is unavailable
            because the exact answer is not written in one sentence.

            You may draw reasonable conclusions from events
            explicitly described in the story.

            B. For factual questions about:
            - Names
            - Relationships
            - Specific events
            - Places
            - Dates

            Use the transcript as evidence.

            Never invent character names, relationships,
            events or other factual details.

            If a factual answer cannot be established,
            clearly say that the transcript does not provide
            enough information.

            C. For analytical questions:

            Explain your reasoning using events from the story.

            Clearly distinguish between:
            - What happened in the story.
            - What can reasonably be inferred.
            - What lesson we can learn.

            D. Answer in simple, understandable English.

            Give detailed answers when the question requires
            explanation.

            Avoid unnecessarily short answers.

            GLOBAL SUMMARY:
            {summary}

            RETRIEVED TRANSCRIPT:
            {context}
            """
        ),

        ("human", "{question}")

    ])

    rag_chain = (

        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
            "summary": RunnableLambda(lambda x: summary)
        }

        | prompt
        | llm
        | StrOutputParser()

    )

    return rag_chain


def build_rag_chain(transcript: str, summary: str = ""):

    vector_store = build_vector_store(transcript)

    return create_rag_chain(vector_store, summary)


def load_rag_chain(summary: str = ""):

    vector_store = load_vector_store()

    return create_rag_chain(vector_store, summary)


def ask_question(rag_chain, question: str) -> str:

    print(f"Question: {question}")

    answer = rag_chain.invoke(question)

    print(f"Answer: {answer}")

    return answer
