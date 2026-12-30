
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableLambda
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


def split_transcript(transcript: str) -> list:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=200
    )

    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:

    if not transcript.strip():
        return "No transcript available."

    llm = get_llm()

    # MAP: Summarize individual chunks.

    map_prompt = ChatPromptTemplate.from_messages([
        (
    "system",
    """
    You are an expert story and video analyst.

    Analyze this portion of the transcript.

    Preserve:
    1. Important events.
    2. Character names and relationships.
    3. Character actions and motivations.
    4. Main conflicts and problems.
    5. Important conversations.
    6. Emotional changes.
    7. Important lessons or messages.
    8. Events that contribute to the conclusion.

    Do not invent information.

    Focus on understanding the meaning of the content,
    not just shortening it.
    """
),
        ("human", "{text}")
    ])

    map_chain = map_prompt | llm | StrOutputParser()

    chunks = split_transcript(transcript)

    chunk_summaries = []

    for chunk in chunks:
        summary = map_chain.invoke({"text": chunk})
        chunk_summaries.append(summary)

    combined = "\n\n".join(chunk_summaries)

    # REDUCE: Combine partial summaries.

    combined_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an expert meeting summarizer.

            Combine the partial summaries into one professional
            meeting summary.

            Use clear bullet points.
            Remove repeated information.
            Preserve important decisions and conclusions.
            """
        ),
        ("human", "{text}")
    ])

    combined_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | combined_prompt
        | llm
        | StrOutputParser()
    )

    return combined_chain.invoke(combined)


def generate_title(transcript: str) -> str:

    if not transcript.strip():
        return "Untitled Meeting"

    llm = get_llm()

    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages([
            (
                "system",
                """
                Based on the meeting transcript, generate a short,
                professional meeting title (maximum 8 words).

                Only return the title.
                """
            ),
            ("human", "{text}")
        ])
        | llm
        | StrOutputParser()
    )

    return title_chain.invoke(transcript[:2000])
