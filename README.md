# Data Privacy Bot

A privacy-aware document intelligence system that processes PDF documents and answers questions while respecting document classification (public/private). Built with LangChain, Pinecone, and Groq.

## What is This Project?

The Data Privacy Bot is an AI-powered chatbot application that:

1. Processes PDF documents from your local directory
2. Automatically classifies documents as public or private based on filename patterns
3. Uses vector embeddings to build a searchable knowledge base
4. Answers user questions based on document content using a large language model
5. Maintains data privacy by respecting document classification boundaries

The bot uses advanced NLP techniques including embedding generation, vector search, and retrieval-augmented generation (RAG) to provide accurate, context-aware responses.

## Why Build This?

Organizations often need to manage multiple documents with varying sensitivity levels. This project addresses key challenges:

1. Document Management: Centralize information from multiple PDF sources in one searchable interface
2. Privacy Compliance: Automatically classify and handle documents according to their sensitivity level
3. Knowledge Access: Make organizational knowledge accessible through natural language queries
4. Cost Efficiency: Leverage free/affordable APIs (Groq, Pinecone free tier) for LLM and vector storage
5. User Experience: Provide an intuitive web interface through Streamlit for easy interaction

## How to Build This

### Prerequisites

You need Python 3.9 or higher installed on your system.

### Step 1: Clone or Download the Project

```
git clone <repository-url>
cd Data-privacy-bot
```

### Step 2: Create a Virtual Environment

```
python -m venv venv
venv\Scripts\activate
```

On Linux/Mac:
```
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```
pip install -r requirements.txt
```

### Step 4: Set Up Environment Variables

Create a `.env` file in the project root:

```
GROQ_API_KEY=your_groq_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=my-business-chatbot
GROQ_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=BAAI/bge-m3
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1
DOC_SCOPE=public
```

To get API keys:
1. Groq API: Visit https://console.groq.com and sign up for a free API key
2. Pinecone: Visit https://www.pinecone.io and create a free account

### Step 5: Add Your PDF Documents

Place your PDF files in the project root directory. Files are automatically classified as:

**Public Documents:** Include "public", "customer", or "guide" in the filename

Example: `ALPHA TECH SOLUTIONS - PUBLIC CUSTOMER GUIDE.pdf`

**Private Documents:** Include "internal", "management", or "confidential" in the filename

Example: `ALPHA TECH SOLUTIONS - INTERNAL MANAGEMENT ONLY.pdf`

### Step 6: Run the Application

```
streamlit run main.py
```

The application will open in your browser at `http://localhost:8501`

## Project Structure

```
Data-privacy-bot/
├── main.py                    (Main application code)
├── requirements.txt           (Python dependencies)
├── .env                       (Environment configuration)
├── .gitignore                 (Git ignore rules)
├── README.md                  (This file)
└── *.pdf                      (Your PDF documents)
```

## Features

**Document Processing:** Automatically loads and indexes all PDF files in the project directory

**Smart Classification:** Classifies documents as public, private, or generic based on filename patterns

**Vector Search:** Uses embeddings to find the most relevant document sections for queries

**LLM Integration:** Leverages Groq's Llama model for generating natural language responses

**Web Interface:** User-friendly Streamlit interface for asking questions and viewing results

**Session State:** Maintains conversation history within a session

## Technologies Used

Streamlit: Web application framework

LangChain: Document processing and LLM orchestration

Pinecone: Vector database for semantic search

Groq: Fast LLM inference

HuggingFace: Embedding models and transformers

PyPDF: PDF parsing and extraction

python-dotenv: Environment variable management

## Troubleshooting

**Issue:** Module not found errors

Solution: Ensure you activated the virtual environment and ran `pip install -r requirements.txt`

**Issue:** API key errors

Solution: Verify your `.env` file contains valid Groq and Pinecone API keys

**Issue:** No PDFs found

Solution: Ensure PDF files are in the project root directory, not in subdirectories

**Issue:** Out of memory errors

Solution: Reduce the number of PDFs or use the document classification to limit scope

## License

This project is provided as-is for educational and commercial use.

## Support

For issues or questions, please check:

1. The project documentation
2. LangChain documentation: https://python.langchain.com
3. Pinecone documentation: https://docs.pinecone.io
4. Groq documentation: https://console.groq.com/docs