from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer


class RecipeVectorStore:
    def __init__(
        self,
        collection_name: str = "recipes",
        persist_directory: str = "./chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.embedding_model = SentenceTransformer(
            embedding_model
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name
        )

    def create_recipe_document(self, recipe: dict[str, Any]) -> str:
        ingredients = ", ".join(recipe["ingredients"])

        return (
            f"Recipe: {recipe['name']}\n"
            f"Ingredients: {ingredients}\n"
            f"Description: {recipe['description']}"
        )

    def add_recipe(self, recipe: dict[str, Any]) -> None:
        document = self.create_recipe_document(recipe)

        embedding = self.embedding_model.encode(
            document
        ).tolist()

        self.collection.upsert(
            ids=[recipe["id"]],
            documents=[document],
            embeddings=[embedding],
            metadatas=[
                {
                    "name": recipe["name"],
                    "ingredients": ", ".join(recipe["ingredients"]),
                }
            ],
        )

    def add_recipes(self, recipes: list[dict[str, Any]]) -> None:
        ids = []
        documents = []
        embeddings = []
        metadatas = []

        for recipe in recipes:
            document = self.create_recipe_document(recipe)

            embedding = self.embedding_model.encode(
                document
            ).tolist()

            ids.append(recipe["id"])
            documents.append(document)
            embeddings.append(embedding)

            metadatas.append(
                {
                    "name": recipe["name"],
                    "ingredients": ", ".join(
                        recipe["ingredients"]
                    ),
                }
            )

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> dict[str, Any]:

        query_embedding = self.embedding_model.encode(
            query
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        return results