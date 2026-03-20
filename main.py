from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# Load model
model = OllamaLLM(model="llama3.2")

# Prompt template
template = """
You are an expert academic assistant 🎓.

Here is student data from a university database:
{reviews}

Answer the following question using ONLY the above data:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)

# Chain
chain = prompt | model

while True:
    print("\n--------------------------------------")
    question = input("Question  (Type stop to quit): ")

    if question.lower() == "stop":
        break

    # Retrieve relevant student records
    docs = retriever.invoke(question)

    # Combine retrieved text
    reviews = "\n".join([doc.page_content for doc in docs])

    # Invoke LLM
    result = chain.invoke({
        "reviews": reviews,
        "question": question
    })

    print("\nAnswer:\n")
    print(result)
