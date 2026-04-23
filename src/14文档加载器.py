#CSVLoader

from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(
    file_path="./data/stu.csv",
    encoding="utf-8"
)

# 批量加载  .load
documents = loader.load()

print(documents)