import streamlit as st

# Set the page configuration
st.set_page_config(
    page_title="Chat With PDF",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
   
)

st.markdown(
    """
    <style>
        body {
            background-color: #f0f0f0; /* Replace this color with your desired background color */
        }
        h1,h3 {
        color:white;
        }
        .st-emotion-cache-16txtl3 ,.eczjsme3{
            background-color: black !important; /* Set the sidebar background color */
            color: white; /* Set the text color in the sidebar */
            opacity:0.9;
            
        }
    </style>
    """,
    unsafe_allow_html=True,
)
import streamlit as st
from dotenv import load_dotenv
import pickle
from PyPDF2 import PdfReader
from streamlit_extras.add_vertical_space import add_vertical_space
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains.question_answering import load_qa_chain
from langchain.callbacks import get_openai_callback
import os
 
import utils.transport
import utils.session
# Sidebar contents
with st.sidebar:
    st.title('🤗💬 Chat With PDF')
    st.markdown('''
    ### About
    This app is an LLM-powered chatbot built using:
    - [Streamlit](https://streamlit.io/)
    - [LangChain](https://python.langchain.com/)
    - [OpenAI](https://platform.openai.com/docs/models) LLM model
 
    ''')
    
    add_vertical_space(5)
    st.write('Made with ❤️ by [harsh parmar,kusum ranava,hani panchal]')
 
load_dotenv()
qa_pairs = []
def main():
    global qa_pairs
    st.header("Chat with PDF 💬")
 
 
    # upload a PDF file
    pdf = st.file_uploader("Upload your PDF", type='pdf')
 
    # st.write(pdf)
    if pdf is not None:
        pdf_reader = PdfReader(pdf)
        
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
 
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
            )
        chunks = text_splitter.split_text(text=text)
 
        # # embeddings
        store_name = pdf.name[:-4]
        st.write(f'{store_name}')
        # st.write(chunks)
 
        if os.path.exists(f"{store_name}.pkl"):
            with open(f"{store_name}.pkl", "rb") as f:
                VectorStore = pickle.load(f)
            # st.write('Embeddings Loaded from the Disk')s
            
        else:
            embeddings = OpenAIEmbeddings()
            #FAISS is a  library for efficient similarity search and clustering of dense vectors
            VectorStore = FAISS.from_texts(chunks, embedding=embeddings)
            with open(f"{store_name}.pkl", "wb") as f:
                pickle.dump(VectorStore, f)
            qa_pairs = []
 
 
        # Accept user questions/query
        query = st.text_input("Ask questions about your PDF file:")
        # st.write(query)
 
        if query:
            docs = VectorStore.similarity_search(query=query, k=3)
 
            llm = OpenAI()
            chain = load_qa_chain(llm=llm, chain_type="stuff")
            with get_openai_callback() as cb:
                response = chain.run(input_documents=docs, question=query)
                print(cb)
            # st.write(response)
            qa_pairs.append((query, response))

            # Display all question and answer pairs in descending order
            st.header("Session History:")
            for i, (q, a) in enumerate(reversed(qa_pairs), start=1):
                print(i)
                print(qa_pairs)
                st.write(f"{i}. Question: {q}")
                st.write(f"   Answer: {a}")

            # st.write("Question:", query)
            # st.write("Answer:", response)
 
if __name__ == '__main__':
    main()