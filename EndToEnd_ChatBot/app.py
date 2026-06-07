import os 
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

groq_api_key = os.getenv("GROQ_API_KEY")
langsmith_api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
project_name = "Simple End to End ChatBot Using Llama-3.3:70b"

os.environ["GROQ_API_KEY"] = groq_api_key
if langsmith_api_key:
    # Set both current and legacy env vars so tracing works across versions.
    os.environ["LANGSMITH_API_KEY"] = langsmith_api_key
    os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key

os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGSMITH_PROJECT"] = project_name
os.environ["LANGCHAIN_PROJECT"] = project_name

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

#prompt template

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","you are a helpful assistant that answers questions about with great quality"),
        ("user","question : {question}")
    ]
)

parser = StrOutputParser()


def generate_response(question,temperature):
    llm = ChatGroq(model="llama-3.3-70b-versatile",temperature=temperature)
    chain = prompt | llm | parser
    answer = chain.invoke({"question": question})
    return answer



st.title("Simple End to End ChatBot Using Llama-3.3:70b ")

if not langsmith_api_key:
    st.warning("LangSmith tracing is not configured. Add LANGSMITH_API_KEY to your .env file to see traces.")

question = st.text_input("Enter your question here")

temperature = st.slider("Select the temperature for response generation", min_value=0.0, max_value=1.0, value=0.7)

if st.button("Generate Response"):
    with st.spinner("Generating response..."):
        response = generate_response(question,temperature)
    st.subheader("Response:")
    st.write(response)
