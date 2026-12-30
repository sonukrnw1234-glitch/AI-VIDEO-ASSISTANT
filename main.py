
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title

from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)

from core.rag_engine import build_rag_chain, ask_question

load_dotenv()


def run_pipeline(
    source: str,
    language: str = "english"
) -> dict:

    print("Starting AI Video Assistant...")

    # Step 1: Audio processing
    chunks = process_input(source)

    # Step 2: Transcription
    transcript = transcribe_all(chunks, language)

    print(
        f"Raw transcription (first 300 characters): "
        f"{transcript[:300]}"
    )

    if not transcript.strip():
        raise ValueError("Transcription returned empty text.")

    # Step 3: Generate title
    title = generate_title(transcript)

    # Step 4: Summarization
    summary = summarize(transcript)

    # Step 5: Extract meeting information
    action_items = extract_action_items(transcript)

    decisions = extract_key_decisions(transcript)

    questions = extract_questions(transcript)

    # Step 6: Build RAG chain
    rag_chain = build_rag_chain(transcript, summary)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain
    }


if __name__ == "__main__":

    source = input(
        "Enter YouTube URL or local file path: "
    ).strip()

    language = input(
        "Language (english/hinglish): "
    ).strip() or "english"

    result = run_pipeline(source, language)

    print("\n" + "=" * 60)

    print(f"Title: {result['title']}")

    print(f"\nSummary:\n{result['summary']}")

    print(f"\nAction Items:\n{result['action_items']}")

    print(f"\nKey Decisions:\n{result['key_decisions']}")

    print(f"\nOpen Questions:\n{result['open_questions']}")

    print("=" * 60)

    print("\nChat with your meeting (type 'exit' to quit)\n")

    rag_chain = result["rag_chain"]

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit", "q"]:

            print("Goodbye!")

            break

        if not question:
            continue

        answer = ask_question(rag_chain, question)

        print(f"\nAssistant: {answer}\n")
