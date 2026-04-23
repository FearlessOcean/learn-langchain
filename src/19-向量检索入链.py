"""
提示词 ： 用户提问 + 向量库中检索的参考资料
"""
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

import config
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

chat_model = ChatOpenAI(
    base_url=config.BASE_URL,
    api_key=config.API_KEY,
    model="gemini-2.5-flash"
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","以我提供的已知的参考资料为主，简洁和专业的回答用户问题。参考资料：{references}"),
        ("user","用户提问{question}")
    ]
)

embedding_model = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)
parser = StrOutputParser()

vector_stores = InMemoryVectorStore(
        embedding=embedding_model,
)

# 准备参考资料
# 传入列表  传入一个list[str]存为向量
vector_stores.add_texts(
[ "减肥就是要少吃多练",
  "在减脂期间吃东西很重要,清淡少油控制卡路里摄入并运动起来",
  "跑步是很好的运动哦"]
)


input_text = "怎么减肥？"
#检索向量库
result = vector_stores.similarity_search(
    query=input_text,
    k=2)

reference_text = "["
for doc in result:
    reference_text += doc.page_content
reference_text += "]"
print(reference_text)


def print_prompt(prompt):
    print(prompt.to_string())
    print("="*20)
    return prompt


# chain = prompt | print_prompt |chat_model | parser
#
#
# res = chain.invoke({
#     "question": input_text,
#     "references": reference_text,
# })
# print(res)

# langchain中向量存储对象 有一个方法：as_retriever 可以返回一个Runnable接口的子类实例对象

#Runnable接口的子类实例对象  K=2 相似度前2个
retriever = vector_stores.as_retriever(
    search_kwargs={"k=":2}
)



def format_func(docs : list[Document]):
    """
    list[Document] -> str
    :param retriever:
    :return:
    """
    if not docs:
        return "无相关参考资料"
    formated_str = ""
    for doc in docs:
        formated_str += doc.page_content
    formated_str = '[' + formated_str + ']'
    return formated_str
chain = (
    {"question":RunnablePassthrough(),"references":retriever | format_func} | prompt | print_prompt | chat_model | parser
)

"""
retriever:
    -输入：用户提问            str
    -输出：向量库检索的结果    list[Document]
prompt：
    -输入：用户的提问+向量库检索的结果  dict
    -输出：完整的提示词                 PromptValue
"""
res = chain.invoke(input=input_text)
print(type(res))
print(res)