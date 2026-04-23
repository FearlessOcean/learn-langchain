from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import CSVLoader
from langchain_chroma import Chroma
# Chroma 向量数据库 （轻量级
# 确保安装了langchain-chroma chromadb

ollama_base_url = "http://127.0.0.1:11434/v1"
embedding_model_name = "qwen3-embedding:0.6b"
embedding_model = OllamaEmbeddings(model=embedding_model_name)


# 存在内存
# vector_store = InMemoryVectorStore(
#     embedding=embedding_model,
# )

# 存到本地
vector_store = Chroma(
    collection_name ="test",        # 当前向量存储名字，类似于数据库的表名
    embedding_function=embedding_model, #嵌入模型
    persist_directory="./chroma_db"  #指定数据存放的文件夹
)


#
# loader = CSVLoader(
#     file_path="./data/info.csv",
#     encoding="utf-8",
#     source_column="source",  # 指定数据来源
# )
#
# documents = loader.load()
# print(documents[1])
#
#
# # 向量存储的新增 删除 检索
# vector_store.add_documents(
#     documents=documents,        # 被添加的文档   类型[Documents,doc,...]
#     ids = ["id"+str(i) for i in range(1,len(documents)+1)]                      # 给添加的文档提供给 ID    list；str
# )
#
# # 删除   传入[id1,id2,.......]
# vector_store.delete(ids=["id1"])

# 查询
result = vector_store.similarity_search(
    query="Python是不是简单易学",       #要查询的内容
    k=3,             #返回前多少结果
    filter={"source":"黑马程序员"}
)
print(result)