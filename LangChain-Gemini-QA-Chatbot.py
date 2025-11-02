import streamlit as st
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables (Make sure your .env file contains GOOGLE_API_KEY)
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

# Safety check for missing API key
if not api_key:
    st.error("❌ GOOGLE_API_KEY not found in environment variables. Please add it to your .env file.")
    st.stop()

# Initialize the Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",  # use the latest available model
    temperature=0.7,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)


# Create a simple chat prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a friendly and helpful AI assistant."),
    ("human", "Question: {question}")
])

# Streamlit UI
st.title("💬 LangChain + Gemini Chatbot")
input_text = st.text_input("Ask your question:")

# Output parser
output_parser = StrOutputParser()

# Create the chain
chain = prompt | llm | output_parser

# Process input
if input_text:
    with st.spinner("Thinking... 🤔"):
        try:
            response = chain.invoke({"question": input_text})
            st.success("✅ Answer:")
            st.write(response)
        except Exception as e:
            st.error(f"⚠️ Error: {e}")
