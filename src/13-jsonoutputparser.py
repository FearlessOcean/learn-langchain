from langchain_core.output_parsers import StrOutputParser,JsonOutputParser
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from zmq.backend import first

# 提示词模板接受字典 invoke dict

BASE_URL="https://hiapi.online/v1"
API_KEY="sk-k7fyyns8nfJxqFLYcQJC41rJdBFSBeHjTZuig7lZrOPmEpi5"

model = ChatOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    model="gemini-2.5-flash-lite"
)
Parser = JsonOutputParser()

first_prompt = PromptTemplate.from_template(
    "我邻居姓：{lastname}，刚生了{gender}，请帮忙起名字，并封装为JSON格式返回给我。要求key是name，value就是你起的名字，请严格遵守格式要求。"
)

second_prompt = PromptTemplate.from_template(
    "姓名：{name}，帮我解析这个名字"
)

chain = first_prompt | model | Parser | second_prompt | model |Parser

res = chain.invoke({"lastname":"巩","gender":"儿子"})

print(res)