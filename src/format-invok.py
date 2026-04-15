from langchain_core.prompts import PromptTemplate,FewShotPromptTemplate,ChatPromptTemplate
# 都有format，invoke

PromptTemplate = PromptTemplate.from_template(
    "我的邻居是：{name}"
)

PromptTemplate_format = PromptTemplate.format(name = "张强")
PromptTemplate_invoke = PromptTemplate.invoke({"name":"张强"})
print(PromptTemplate_format)
print(type(PromptTemplate_format))

print(PromptTemplate_invoke.text)
print(type(PromptTemplate_invoke))