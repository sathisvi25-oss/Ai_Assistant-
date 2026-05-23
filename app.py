import os
import streamlit as st
from PIL import Image

from rag import process_pdf, ask_question

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------
st.set_page_config(
    page_title="AI Powered Book Assistance",
    page_icon="📚",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------
st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

.stButton > button {
    width: 100%;
    background-color: #4CAF50;
    color: white;
    border-radius: 10px;
    height: 3em;
    font-size: 18px;
    border: none;
}

.stTextInput > div > div > input {
    border-radius: 10px;
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# TITLE
# -----------------------------------
st.title("📚 AI Powered Book Assistance System")

st.write("Smart Intelligent Knowledge Assistant")

# -----------------------------------
# DISPLAY ARCHITECTURE IMAGE
# -----------------------------------
if os.path.exists("architecture.png"):

    image = Image.open("architecture.png")

    st.image(
        image,
        caption="High Level Architecture",
        use_container_width=True
    )

# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.title("📂 Upload Knowledge Base")

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF Book / Notes",
    type=["pdf"]
)

# -----------------------------------
# CREATE FOLDER
# -----------------------------------
UPLOAD_FOLDER = "data/uploaded_files"

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)

# -----------------------------------
# AUTOMATIC PDF PROCESSING
# -----------------------------------
if uploaded_file is not None:

    file_path = os.path.join(
        UPLOAD_FOLDER,
        uploaded_file.name
    )

    # Save Uploaded File
    with open(file_path, "wb") as f:

        f.write(uploaded_file.getbuffer())

    st.sidebar.success("✅ PDF Uploaded Successfully")

    # Automatically Create Knowledge Base
    with st.spinner("Creating Knowledge Base..."):

        try:

            process_pdf(file_path)

            st.sidebar.success(
                "✅ Knowledge Base Created Successfully"
            )

        except Exception as e:

            st.sidebar.error(
                f"❌ Error: {str(e)}"
            )

# -----------------------------------
# QUESTION SECTION
# -----------------------------------
st.write("---")

st.header("💬 Ask Questions From Your Book")

query = st.text_input(
    "Enter your question"
)

# -----------------------------------
# GENERATE ANSWER
# -----------------------------------
if st.button("Generate Answer"):

    if query.strip() == "":

        st.warning("⚠ Please enter a question")

    else:

        with st.spinner(
            "Generating Answer using Gemini AI..."
        ):

            try:

                answer = ask_question(query)

                st.success("✅ Answer Generated")

                st.write("## 📖 AI Response")

                st.write(answer)

            except Exception as e:

                st.error(f"❌ Error: {str(e)}")

# -----------------------------------
# FOOTER
# -----------------------------------
st.write("---")

st.markdown("""
<center>

🤖 AI Powered Book Assistance |  Powered by Vi Microsystems pvt. Ltd,| © 2026 

</center>
""", unsafe_allow_html=True)