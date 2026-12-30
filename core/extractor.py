
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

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


def build_chain(system_prompt: str):
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{text}")
    ])

    return (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | prompt
        | llm
        | StrOutputParser()
    )


def extract_action_items(transcript: str) -> str:

    chain = build_chain(
        """
        You are an expert meeting analyst.

        Extract all action items from the meeting transcript.

        For each action item provide:
        - Task description
        - Owner (if mentioned)
        - Deadline (if mentioned)

        Never invent an owner or deadline.
        If not mentioned, write 'Not specified'.

        Format as a numbered list.
        If none are found, say 'No action items found.'
        """
    )

    return chain.invoke(transcript)


def extract_key_decisions(transcript: str) -> str:

    chain = build_chain(
        """
        You are an expert meeting analyst.

        Extract all important decisions explicitly made
        during the meeting.

        Do not include suggestions that were not accepted.
        Do not invent decisions.

        Format as a numbered list.
        If none are found, say 'No key decisions found.'
        """
    )

    return chain.invoke(transcript)


def extract_questions(transcript: str) -> str:

    chain = build_chain(
        """
        You are an expert meeting analyst.

        Extract all unresolved questions and topics
        requiring further discussion or follow-up.

        Do not invent questions.

        Format as a numbered list.
        If none are found, say 'No open questions found.'
        """
    )

    return chain.invoke(transcript)
