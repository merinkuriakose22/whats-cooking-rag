import json
import re

from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

class RecipeBM25:
    def __init__(self, recipes_file: str):
        self.recipes_file = Path(recipes_file)

        self.recipes = self._load_recipes()

        self.documents = [
            self._create_document(recipe)
            for recipe in self.recipes
        ]

        self.tokenized_documents = [
            self._tokenize(document)
            for document in self.documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

    def _load_recipes(self) -> list[dict[str, Any]]:
        with open(
            self.recipes_file,
            "r",
            encoding="utf-8"
        ) as file:
            return json.load(file)

    def _create_document(
        self,
        recipe: dict[str, Any]
    ) -> str:

        return " ".join(
            [
                recipe["name"],
                *recipe["ingredients"],
                recipe["description"],
            ]
        )

    def _tokenize(self, text: str) -> list[str]:

        text = text.lower()

        return re.findall(
            r"\b\w+\b",
            text
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:

        query_tokens = self._tokenize(query)

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )

        results = []

        for index in ranked_indexes[:top_k]:

            recipe = self.recipes[index]

            results.append(
                {
                    "recipe": recipe,
                    "score": float(scores[index]),
                }
            )

        return results