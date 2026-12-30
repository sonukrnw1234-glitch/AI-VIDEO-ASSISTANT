# 🎥 AI Video Assistant

An AI-powered video and meeting assistant that converts YouTube videos and local audio/video files into meaningful insights. It uses Speech-to-Text, Large Language Models (LLMs), and Retrieval-Augmented Generation (RAG) to summarize content, extract actionable information, and answer questions from video transcripts.

## 🚀 Overview

**AI Video Assistant** helps users understand long videos and meetings without watching or listening to the entire recording.

Simply provide a YouTube URL or upload a local audio/video file. The application processes the audio, generates a transcript, creates an intelligent summary, extracts important meeting information, and allows users to interact with the transcript through an AI-powered question-answering system.

## ✨ Features

- **YouTube Audio Extraction:** Download and extract audio from YouTube videos using `yt-dlp` and FFmpeg.
- **Local File Processing:** Process local audio and video files.
- **Speech-to-Text:** Convert audio into text using OpenAI Whisper.
- **Hinglish Transcription:** Support for Hinglish transcription using Sarvam AI.
- **Intelligent Summarization:** Generate concise summaries using Map-Reduce summarization.
- **Action Item Extraction:** Identify tasks, responsible persons, and deadlines from transcripts.
- **Key Decision Extraction:** Automatically identify important decisions.
- **Open Questions Detection:** Extract unresolved questions and topics requiring follow-up.
- **RAG-Based Question Answering:** Ask questions about the processed video or meeting using Retrieval-Augmented Generation.
- **Semantic Search:** Retrieve relevant transcript chunks using Hugging Face embeddings and ChromaDB.
- **Interactive Interface:** User-friendly interface built with Streamlit.

## 🛠️ Tech Stack

| Category               | Technologies                              |
| ---------------------- | ----------------------------------------- |
| Programming Language   | Python                                    |
| Frontend               | Streamlit                                 |
| LLM                    | Groq (GPT-OSS-20B)                        |
| LLM Framework          | LangChain                                 |
| Architecture           | LCEL                                      |
| Speech Recognition     | OpenAI Whisper, Sarvam AI                 |
| Audio Processing       | Pydub, FFmpeg                             |
| Video Audio Extraction | yt-dlp                                    |
| Embeddings             | Hugging Face (all-MiniLM-L6-v2)           |
| Vector Database        | ChromaDB                                  |
| RAG                    | LangChain Retrieval-Augmented Generation  |
| Environment Management | Python Virtual Environment, python-dotenv |

## 🏗️ Project Architecture

```text
VIDEOS-AGENT/
│
├── app.py
├── main.py
├── requirements.txt
├── .env
├── .gitignore
│
├── core/
│   ├── extractor.py
│   ├── rag_engine.py
│   ├── summarizer.py
│   ├── transcriber.py
│   └── vector_store.py
│
└── utils/
    └── audio_processor.py
```

### Core Modules

| Module               | Responsibility                                  |
| -------------------- | ----------------------------------------------- |
| `app.py`             | Streamlit application and user interface        |
| `pipeline.py`        | Coordinates the complete processing pipeline    |
| `extractor.py`       | Extracts action items, decisions, and questions |
| `rag_engine.py`      | Builds the RAG chain and answers user questions |
| `summarizer.py`      | Generates summaries and meeting titles          |
| `transcriber.py`     | Handles Whisper and Sarvam transcription        |
| `vector_store.py`    | Creates and manages the ChromaDB vector store   |
| `audio_processor.py` | Downloads, converts, and chunks audio           |

## ⚙️ How It Works

The application follows a multi-stage AI processing pipeline:

1. **Input:** Accepts a YouTube URL or local audio/video file.
2. **Audio Extraction:** Extracts audio using yt-dlp and FFmpeg.
3. **Audio Processing:** Converts audio into WAV format and splits it into manageable chunks.
4. **Transcription:** Generates text using Whisper or Sarvam AI.
5. **Summarization:** Applies Map-Reduce summarization to generate a concise summary.
6. **Information Extraction:** Extracts action items, key decisions, and open questions using Groq LLM.
7. **Vector Storage:** Splits the transcript into chunks, generates embeddings, and stores them in ChromaDB.
8. **RAG-Based Chat:** Retrieves relevant transcript chunks and generates context-aware answers to user questions.

## 📋 Prerequisites

Make sure you have installed:

- Python 3.12
- FFmpeg
- Git
- A Groq API key
- A Sarvam AI API key (required for Hinglish transcription)

## 🔧 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sonukrnw1234-glitch/AI-VIDEO-ASSISTANT.git

cd VIDEOS-AGENT
```

### 2. Create a Virtual Environment

```bash
python3.12 -m venv env
```

Activate it:

**macOS / Linux**

```bash
source env/bin/activate
```

**Windows**

```bash
env\Scripts\activate
```

### 3. Install FFmpeg

**macOS**

```bash
brew install ffmpeg
```

**Ubuntu / Debian**

```bash
sudo apt install ffmpeg
```

### 4. Install Python Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key

SARVAM_API_KEY=your_sarvam_api_key

WHISPER_MODEL=small

SARVAM_STT_MODEL=saaras:v2.5
```

Get your API keys:

- Groq: [https://console.groq.com/](https://console.groq.com/)
- Sarvam AI: [https://dashboard.sarvam.ai/](https://dashboard.sarvam.ai/)

**Important:** Never upload your `.env` file or expose your API keys on GitHub.

### 6. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 💡 Usage

1. Start the Streamlit application.
2. Provide a YouTube video URL or select a local audio/video file.
3. Select the appropriate transcription language.
4. Start processing.
5. View the generated transcript and summary.
6. Explore extracted action items, key decisions, and open questions.
7. Ask questions about the processed video using the RAG-based chat interface.

## 🧠 Key Concepts Implemented

This project demonstrates practical implementation of:

- Large Language Models (LLMs)
- LangChain Expression Language (LCEL)
- Retrieval-Augmented Generation (RAG)
- Map-Reduce Summarization
- Text Embeddings
- Vector Databases
- Semantic Similarity Search
- Speech-to-Text Processing
- Audio Chunking
- Prompt Engineering
- LLM-Based Information Extraction

## 🔮 Future Improvements

- [ ] Speaker identification and diarization
- [ ] Timestamp-based transcript navigation
- [ ] Downloadable PDF meeting reports
- [ ] Support for multiple saved meetings
- [ ] Meeting history and management
- [ ] Improved multilingual transcription
- [ ] Advanced conversational memory
- [ ] Video playback with transcript synchronization

## ⚠️ Current Limitations

- The current ChromaDB implementation supports one active meeting at a time.
- Whisper transcription runs locally and may require significant processing time.
- Hinglish transcription requires a valid Sarvam AI API key.
- The accuracy of generated summaries and extracted information depends on transcript quality.

## 👨‍💻 Author

**Sonu Kumar**

B.Tech Computer Science and Engineering
National Institute of Technology, Silchar

- GitHub: [https://github.com/sonukrnw1234-glitch](https://github.com/sonukrnw1234-glitch)

---

⭐ If you find this project useful, consider giving it a star!

**Built with Python, LangChain, Groq, Whisper, and RAG.**
