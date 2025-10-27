import streamlit as st
from transformers import pipeline
import PyPDF2

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="Document Q&A Bot", layout="centered")
st.title("📄 Document Question Answering Bot")
st.write("Upload text/PDF or paste text, then ask questions. Save or clear your chat anytime!")

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_qa_model():
    qa_pipeline = pipeline("question-answering", model="deepset/minilm-uncased-squad2")
    return qa_pipeline

qa_model = load_qa_model()

# -------------------- FUNCTIONS --------------------
def extract_text_from_file(uploaded_file):
    """Extract text from .txt or .pdf files."""
    if uploaded_file.name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8")
    elif uploaded_file.name.endswith(".pdf"):
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        return " ".join([page.extract_text() for page in pdf_reader.pages])
    return ""

# Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------- USER INPUT --------------------
st.subheader("✍️ Input Text or Upload File:")
user_text = st.text_area("Paste your text here:", height=200)
uploaded_file = st.file_uploader("Or upload a .txt / .pdf file", type=["txt", "pdf"])

if uploaded_file is not None:
    user_text = extract_text_from_file(uploaded_file)

st.subheader("❓ Ask a Question:")
question = st.text_input("Type your question here:")

# -------------------- BUTTONS --------------------
col1, col2, col3 = st.columns([1,1,1])

with col1:
    if st.button("Get Answer"):
        if not user_text.strip() or not question.strip():
            st.warning("Please provide both text and a question!")
        else:
            with st.spinner("Finding the answer..."):
                result = qa_model(question=question, context=user_text)
            answer = result['answer']
            st.success("✅ Answer Found:")
            st.write(answer)

            # Save Q&A to chat history
            st.session_state.chat_history.append({"question": question, "answer": answer})

with col2:
    if st.button("Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

with col3:
    if st.button("Save Chat"):
        if st.session_state.chat_history:
            chat_text = "\n\n".join([f"Q: {c['question']}\nA: {c['answer']}" for c in st.session_state.chat_history])
            st.download_button("📥 Download Chat", chat_text, file_name="chat_history.txt")
        else:
            st.warning("No chat history to save!")

# -------------------- DISPLAY CHAT HISTORY --------------------
if st.session_state.chat_history:
    st.subheader("💬 Chat History")
    
    # Use containers for better layout with improved text alignment
    for i, chat in enumerate(st.session_state.chat_history, 1):
        with st.container():
            # Create a clean card-like appearance with proper text flow
            st.markdown(
                f"""
                <div style="
                    background-color: #f0f2f6;
                    padding: 15px;
                    border-radius: 10px;
                    margin-bottom: 15px;
                    border-left: 5px solid #4CAF50;
                    word-wrap: break-word;
                ">
                    <h4 style="margin: 0 0 10px 0; color: #1f1f1f;">Q{i}: {chat['question']}</h4>
                    <p style="margin: 0; color: #333; line-height: 1.5; white-space: normal;"><strong>Answer:</strong> {chat['answer']}</p>
                </div>
                """, 
                unsafe_allow_html=True
            )