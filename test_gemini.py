import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import time

load_dotenv()

api_key = os.environ.get("GEMINI_API_KEY")
print(f"Key loaded: {'yes' if api_key else 'no'}")

try:
    print("Initializing...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        google_api_key=api_key,
        temperature=0.0
    )
    print("Calling...")
    response = llm.invoke("Hello, say 'Test successful'.")
    print(f"Response: {response.content}")
except Exception as e:
    print(f"Error: {e}")
