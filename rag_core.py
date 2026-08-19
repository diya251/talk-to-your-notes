import os
import docx
import PyPDF2
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Document Loading ──────────────────────────────────────────────

def read_text_file(file_path: str):
    """Read content from a text file"""
    with open(file_path, 'r', encoding='utf-8') as file:
        return file.read()

def read_pdf_file(file_path: str):
    """Read content from a PDF file"""
    text = ""
    with open(file_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
    return text

def read_docx_file(file_path: str):
    """Read content from a Word document"""
    doc = docx.Document(file_path)
    return "\n".join([paragraph.text for paragraph in doc.paragraphs])

def read_document(file_path: str):
    """Read document content based on file extension"""
    _, file_extension = os.path.splitext(file_path)
    file_extension = file_extension.lower()
    if file_extension == '.txt':
        return read_text_file(file_path)
    elif file_extension == '.pdf':
        return read_pdf_file(file_path)
    elif file_extension == '.docx':
        return read_docx_file(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}")

# ── Chunking ───────────────────────────────────────────────────────

def split_text(text: str, chunk_size: int = 500):
    """Split text into chunks while preserving sentence boundaries"""
    sentences = text.replace('\n', ' ').split('. ')
    chunks = []
    current_chunk = []
    current_size = 0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if not sentence.endswith('.'):
            sentence += '.'
        sentence_size = len(sentence)
        if current_size + sentence_size > chunk_size and current_chunk:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_size = sentence_size
        else:
            current_chunk.append(sentence)
            current_size += sentence_size
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    return chunks

# ── ChromaDB Setup ─────────────────────────────────────────────────

client = chromadb.PersistentClient(path=os.getenv("CHROMA_DB_PATH", "chroma_db"))

sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
)

collection = client.get_or_create_collection(
    name="documents_collection",
    embedding_function=sentence_transformer_ef
)

# ── Document Processing & Insertion ───────────────────────────────

def process_document(file_path: str):
    """Process a single document and prepare it for ChromaDB"""
    try:
        content = read_document(file_path)
        chunks = split_text(content)
        file_name = os.path.basename(file_path)
        metadatas = [{"source": file_name, "chunk": i} for i in range(len(chunks))]
        ids = [f"{file_name}_chunk_{i}" for i in range(len(chunks))]
        return ids, chunks, metadatas
    except Exception as e:
        print(f"Error processing {file_path}: {str(e)}")
        return [], [], []

def add_to_collection(ids, texts, metadatas):
    """Add documents to collection in batches"""
    if not texts:
        return
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        end_idx = min(i + batch_size, len(texts))
        collection.add(
            documents=texts[i:end_idx],
            metadatas=metadatas[i:end_idx],
            ids=ids[i:end_idx]
        )

def process_and_add_documents(folder_path: str):
    """Process all documents in a folder and add to collection"""
    files = [os.path.join(folder_path, file)
             for file in os.listdir(folder_path)
             if os.path.isfile(os.path.join(folder_path, file))]
    results = []
    for file_path in files:
        ids, texts, metadatas = process_document(file_path)
        add_to_collection(ids, texts, metadatas)
        results.append({"file": os.path.basename(file_path), "chunks_added": len(texts)})
    return results

# ── Semantic Search ────────────────────────────────────────────────

def semantic_search(query: str, n_results: int = 4):
    """Perform semantic search on the collection"""
    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )
    return results

def get_context_with_sources(results):
    """Extract context and source information from search results"""
    if not results['documents'][0]:
        return "", []
    context = "\n\n".join(results['documents'][0])
    sources = [
        f"{meta['source']} (chunk {meta['chunk']})"
        for meta in results['metadatas'][0]
    ]
    return context, sources

# ── LLM Generation (Groq) ──────────────────────────────────────────

groq_client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY")
)

def get_prompt(context: str, query: str):
    """Generate a prompt combining context and query"""
    prompt = f"""Answer the question using only the information in the context below.
    You may paraphrase and summarize freely, but do not invent facts, names, numbers, or acronym
    expansions that are not present in the context. If the context does not contain enough
    information to answer, say "I cannot answer this based on the provided information."

    Context from documents:
    {context}

    Question: {query}

    Answer:"""
    return prompt

def generate_response(query: str, context: str):
    """Generate a response using Groq's LLM"""
    prompt = get_prompt(context, query)
    try:
        response = groq_client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=500
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating response: {str(e)}"

# ── Conversational Memory ──────────────────────────────────────────

def contextualize_query(query: str, chat_history: list):
    """Rewrite a follow-up question into a standalone question using chat history"""
    if not chat_history:
        return query

    history_text = "\n".join(
        [f"{turn['role']}: {turn['content']}" for turn in chat_history[-6:]]  # last 3 exchanges
    )

    prompt = f"""Given the conversation history and a follow-up question, rewrite the follow-up
into a standalone question that includes all necessary context. If the follow-up question
is already standalone, return it unchanged. Only output the rewritten question, nothing else.

Conversation history:
{history_text}

Follow-up question: {query}

Standalone question:"""

    try:
        response = groq_client.chat.completions.create(
            model=os.getenv("LLM_MODEL", "openai/gpt-oss-20b"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=300
        )
        rewritten = response.choices[0].message.content.strip()
        return rewritten if rewritten else query  # fallback if model returns empty
    except Exception:
        return query  # fallback to original if rewrite fails entirely

def rag_query_with_memory(query: str, chat_history: list = None, n_chunks: int = 4):
    """RAG query that accounts for conversation history"""
    if chat_history is None:
        chat_history = []

    standalone_query = contextualize_query(query, chat_history)
    results = semantic_search(standalone_query, n_chunks)
    context, sources = get_context_with_sources(results)

    if not context:
        return "No relevant documents found.", sources, standalone_query

    response = generate_response(standalone_query, context)
    return response, sources, standalone_query

# ── Full RAG Pipeline (no memory) ───────────────────────────────────

def rag_query(query: str, n_chunks: int = 4):
    """Perform RAG query: retrieve relevant chunks and generate answer"""
    results = semantic_search(query, n_chunks)
    context, sources = get_context_with_sources(results)
    if not context:
        return "No relevant documents found.", []
    response = generate_response(query, context)
    return response, sources