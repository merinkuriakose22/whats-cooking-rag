from sentence_transformers import CrossEncoder


class RecipeReranker:

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        print(
            f"Loading reranker: {model_name}"
        )

        self.model = CrossEncoder(
            model_name
        )

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5,
    ) -> list[dict]:

        if not candidates:
            return []

        pairs = []

        for candidate in candidates:

            recipe = candidate["recipe"]

            recipe_text = self._recipe_to_text(
                recipe
            )

            pairs.append(
                (
                    query,
                    recipe_text,
                )
            )

        scores = self.model.predict(
            pairs
        )

        for candidate, score in zip(
            candidates,
            scores,
        ):
            candidate["reranker_score"] = float(
                score
            )

        candidates.sort(
            key=lambda x: x["reranker_score"],
            reverse=True,
        )

        return candidates[:top_k]

    def _recipe_to_text(
        self,
        recipe: dict,
    ) -> str:

        ingredients = ", ".join(
            recipe.get(
                "ingredients",
                [],
            )
        )

        return (
            f"Recipe: {recipe.get('name', '')}. "
            f"Ingredients: {ingredients}. "
            f"Description: "
            f"{recipe.get('description', '')}"
        )