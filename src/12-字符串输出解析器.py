from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import AIMessage

BASE_URL="https://hiapi.online/v1"
API_KEY="sk-k7fyyns8nfJxqFLYcQJC41rJdBFSBeHjTZuig7lZrOPmEpi5"

chat = ChatOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    model="gemini-2.5-flash-lite"
)
parser = StrOutputParser()

prompt = PromptTemplate.from_template(
    "我师兄姓{name}，刚生了{gender}，请起一个名字，仅告知我名字即可。"
)

# chain = prompt | chat | parser | chat
# res : AIMessage = chain.invoke({"name":"孟", "gender":"儿子"})
# print(res.content)


chain = prompt | chat | parser | chat | parser
res : str = chain.invoke({"name":"孟", "gender":"儿子"})
print(res)