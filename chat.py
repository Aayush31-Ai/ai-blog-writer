# from langchain_nvidia import ChatNVIDIA
# from langchain_openrouter import ChatOpenRouter
# from langchain_google_genai import ChatGoogleGenerativeAI
# from dotenv import load_dotenv
# load_dotenv()

# llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash" )
# llm_open=ChatOpenRouter(model="openai/gpt-oss-120b:free")
# response = llm_open.invoke("What is the capital of France?")
# print(response)

from langchain_openai import ChatOpenAI
from os import getenv
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    api_key=getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
    model="arcee-ai/trinity-large-preview:free",
)

# Example usage
response = llm.invoke("What NFL team won the Super Bowl in the year Justin Bieber was born?")
print(response.content)
