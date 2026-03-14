from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd

df = pd.read_csv("realistic_restaurant_reviews.csv") # to read csv

embeddings = OllamaEmbeddings(model="mxbai-embed-large") # to specify a model for embeddings

db_location = "./chrom_langchain_db" # to specify a location for the chroma db
add_docs = not os.path.exists(db_location) # to check if the db already exists

if add_docs:
    documents = []
    ids = []

    for i, row in df.iterrows(): 
        document = Document(
            page_content=row["Title"]+ " "  + row["Review"], # to combine the title and review
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id =str(i)
        )
        ids.append(str(i))
        documents.append(document)


vector_store = Chroma(  # to create a chroma collection
    collection_name="restaurant_reviews", 
    embedding_function=embeddings, 
    persist_directory=db_location
) 


if add_docs:
    vector_store.add_documents(documents=documents, ids=ids) # to add documents and ids to the collection


retriever = vector_store.as_retriever(
    search_kwargs={"k":5}
    ) #the number of results to return
