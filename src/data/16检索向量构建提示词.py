from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import CSVLoader
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

ollama_base_url = "http://127.0.0.1:11434/v1"
embedding_model_name = "qwen3-embedding:0.6b"
BASE_URL="https://hiapi.online/v1"
API_KEY="sk-k7fyyns8nfJxqFLYcQJC41rJdBFSBeHjTZuig7lZrOPmEpi5"

embedding_model = OllamaEmbeddings(model=embedding_model_name)
chat_model = ChatOpenAI(
    base_url=BASE_URL,
    api_key=API_KEY,
    model="gemini-2.5-flash-lite"
)
parser = StrOutputParser()


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "以我提供的已知参考资料为主，简洁和专业的回答用户问题。参考资料:{context}。"),
        ("user", "用户提问：{input}")
    ]
)

vector_store = InMemoryVectorStore(
    embedding=embedding_model
)

#准备向量库
# 传入一个列表 list[str]
vector_store.add_texts(
    ["减肥就是要少吃多练", "在减脂期间吃东西很重要,清淡少油控制卡路里摄入并运动起来", "跑步是很好的运动哦"]
)

input_text = "怎么减肥？"

#检索向量库
# 相似度搜索   返回doc
result = vector_store.similarity_search(
        query=input_text,
        k=4
)

#传为 str,明确边界
reference_text = "["
for doc in result:
    reference_text += doc.page_content
reference_text += "]"
print(reference_text)

# 调试用函数查看
def print_prompt(prompt):
    print(prompt.to_string())
    print("="*20)
    return prompt

#拿到参考资料，组装链条

chain = prompt | print_prompt |chat_model | parser

res = chain.invoke({
    "input": input_text,
    "context": reference_text
})

print(res)