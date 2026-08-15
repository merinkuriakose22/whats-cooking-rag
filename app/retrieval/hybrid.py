from typing import Any


class HybridRetriever:

    def __init__(
        self,
        vector_store,
        bm25,
        ingredient_matcher,
    ):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.ingredient_matcher = ingredient_matcher

    def search(
        self,
        query: str,
        available_ingredients: list[str],
        top_k: int = 5,
        candidate_k: int = 10,
        rrf_k: int = 60,
    ) -> list[dict[str, Any]]:

        # --------------------------------------------
        # 1. Dense retrieval
        # --------------------------------------------

        dense_results = self.vector_store.search(
            query=query,
            top_k=candidate_k,
        )

        dense_ids = dense_results["ids"][0]
        dense_documents = dense_results["documents"][0]

        # --------------------------------------------
        # 2. BM25 retrieval
        # --------------------------------------------

        bm25_results = self.bm25.search(
            query=query,
            top_k=candidate_k,
        )

        # --------------------------------------------
        # 3. RRF
        # --------------------------------------------

        rrf_scores = {}
        recipe_data = {}

        # Dense ranking
        for rank, (
            recipe_id,
            document,
        ) in enumerate(
            zip(
                dense_ids,
                dense_documents,
            ),
            start=1,
        ):

            rrf_scores.setdefault(
                recipe_id,
                0.0,
            )

            rrf_scores[recipe_id] += (
                1.0 / (rrf_k + rank)
            )

            recipe_data.setdefault(
                recipe_id,
                {
                    "id": recipe_id,
                    "document": document,
                },
            )

        # BM25 ranking
        for rank, result in enumerate(
            bm25_results,
            start=1,
        ):

            recipe = result["recipe"]

            recipe_id = recipe["id"]

            rrf_scores.setdefault(
                recipe_id,
                0.0,
            )

            rrf_scores[recipe_id] += (
                1.0 / (rrf_k + rank)
            )

            recipe_data[recipe_id] = recipe

        # --------------------------------------------
        # 4. Ingredient matching
        # --------------------------------------------

        results = []

        for recipe_id, rrf_score in rrf_scores.items():

            recipe = recipe_data[recipe_id]

            # Some dense-only results may only have
            # a Chroma document.
            if "ingredients" not in recipe:
                continue

            ingredient_result = (
                self.ingredient_matcher.match(
                    available_ingredients,
                    recipe["ingredients"],
                )
            )

            results.append(
                {
                    "recipe_id": recipe_id,
                    "recipe": recipe,
                    "rrf_score": rrf_score,
                    "matched_ingredients": (
                        ingredient_result["matched"]
                    ),
                    "missing_ingredients": (
                        ingredient_result["missing"]
                    ),
                    "ingredient_coverage": (
                        ingredient_result["coverage"]
                    ),
                }
            )

        # --------------------------------------------
        # 5. Sort by hybrid retrieval score
        #
        # IMPORTANT:
        # We are NOT using ingredient coverage
        # to reorder results yet.
        # --------------------------------------------

        results.sort(
            key=lambda result: result["rrf_score"],
            reverse=True,
        )

        return results[:top_k]