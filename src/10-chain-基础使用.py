from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langchain_core.runnables.base import RunnableSerializable

BASE_URL="https://hiapi.online/v1"
API_KEY="sk-k7fyyns8nfJxqFLYcQJC41rJdBFSBeHjTZuig7lZrOPmEpi5"

chat = ChatOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    model="gemini-2.5-flash-lite"
)

chat_prompt_template = ChatPromptTemplate.from_messages(
    #消息列表
    [
        ("system","你是一个中世纪诗人"),
        MessagesPlaceholder("history"),
        ("human","请再作一首诗"),
    ]
)

history_data = [
    ("human", "你是一个中世纪诗人"),
    ("ai","我之韶华不过寒霜眷顾"),
    ("human","不错，再来一首"),
    ("ai","我之欢场尽是苦涩满斛"),
]


chain : RunnableSerializable = chat_prompt_template | chat
print(type(chain))


# res = chain.invoke({"history":history_data})
# print(res.content)
for chunk in chain.stream({"history":history_data}):
    print(chunk.content,end="",flush=True)