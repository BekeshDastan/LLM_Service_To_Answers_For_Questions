from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

model = OllamaLLM(model="llama3.2") #To speciy a model


template = """
You are an expert in answering questions about a pizza restaurant

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template) # our prompt

chain = prompt | model # get our prompt and pass it to the model

while True:
    print("\n\n-------------------------------------")
    question = input("Ask a question(q to quit): ")
    print("-------------------------------------\n\n")
    if question.lower() == "q":
        break

    reviews = retriever.invoke(question) # to retrieve reviews based on the question
    result = chain.invoke ({
        "reviews": reviews,
        "question": question
    })
    print(result)