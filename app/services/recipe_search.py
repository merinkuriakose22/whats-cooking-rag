from __future__ import annotations

from typing import Any

from app.retrieval.bm25 import RecipeBM25
from app.retrieval.ingredient_matcher import IngredientMatcher
from app.retrieval.vector_store import RecipeVectorStore


class RecipeSearchService:
    """
    Recipe retrieval and ranking service.

    Pipeline:

        ingredients
            ↓
        BM25 + Vector Search
            ↓
        Reciprocal Rank Fusion
            ↓
        Ingredient Matching
            ↓
        Ingredient-aware scoring
            ↓
        Confidence / match classification
    """

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    DEFAULT_TOP_K = 5

    # Number of candidates retrieved from each search engine
    RETRIEVAL_K = 10

    # Final score weights
    RRF_WEIGHT = 0.30
    INGREDIENT_WEIGHT = 0.70

    # Minimum requirements for a confident recommendation
    GOOD_MATCH_SCORE = 0.50
    GOOD_MATCH_REQUIRED_COVERAGE = 0.50

    # A recipe with this score is still useful as a candidate,
    # but should not become the primary recommendation.
    POSSIBLE_MATCH_SCORE = 0.30

    def __init__(
        self,
        recipes_file: str = "data/recipes.json",
        vector_store_directory: str = "./chroma_db",
    ):
        print("Loading recipe search service...")

        self.recipes_file = recipes_file

        print("Loading vector store...")
        self.vector_store = RecipeVectorStore(
            persist_directory=vector_store_directory
        )

        print("Loading BM25...")
        self.bm25 = RecipeBM25(
            recipes_file=recipes_file
        )

        print("Loading ingredient matcher...")
        self.ingredient_matcher = IngredientMatcher()

        print("Recipe search service ready.")

    # =========================================================
    # NORMALIZATION
    # =========================================================

    def _normalize_ingredients(
        self,
        ingredients: list[str],
    ) -> list[str]:
        """
        Normalize user-provided ingredients.

        Keeps the matcher responsible for detailed normalization,
        while removing empty values and duplicate user inputs.
        """

        normalized = []

        for ingredient in ingredients:
            if not isinstance(ingredient, str):
                continue

            ingredient = ingredient.strip().lower()

            if not ingredient:
                continue

            if ingredient not in normalized:
                normalized.append(ingredient)

        return normalized

    # =========================================================
    # RRF
    # =========================================================

    def _calculate_rrf(
        self,
        bm25_results: list[dict[str, Any]],
        vector_results: dict[str, Any],
    ) -> dict[str, float]:
        """
        Combine BM25 and vector rankings using
        Reciprocal Rank Fusion.

        RRF score:

            1 / (k + rank)

        where k = 60.
        """

        rrf_scores: dict[str, float] = {}

        rrf_k = 60

        # -----------------------------------------------------
        # BM25 results
        # -----------------------------------------------------

        for rank, result in enumerate(
            bm25_results,
            start=1,
        ):
            recipe = result["recipe"]
            recipe_id = recipe["id"]

            score = 1.0 / (rrf_k + rank)

            rrf_scores[recipe_id] = (
                rrf_scores.get(recipe_id, 0.0)
                + score
            )

        # -----------------------------------------------------
        # Vector results
        # -----------------------------------------------------

        ids = vector_results.get("ids", [])

        if ids:
            # Chroma normally returns:
            #
            # ids = [
            #     ["recipe_001", "recipe_003", ...]
            # ]

            vector_ids = ids[0]

            for rank, recipe_id in enumerate(
                vector_ids,
                start=1,
            ):
                score = 1.0 / (rrf_k + rank)

                rrf_scores[recipe_id] = (
                    rrf_scores.get(recipe_id, 0.0)
                    + score
                )

        return rrf_scores

    # =========================================================
    # INGREDIENT SCORE
    # =========================================================

    def _calculate_ingredient_score(
        self,
        coverage: float,
        required_coverage: float,
    ) -> float:
        """
        Calculate ingredient compatibility.

        Required ingredients have more influence than pantry
        ingredients.

        coverage:
            matched ingredients / all recipe ingredients

        required_coverage:
            matched non-pantry ingredients /
            all non-pantry ingredients
        """

        score = (
            0.35 * coverage
            + 0.65 * required_coverage
        )

        return round(
            max(0.0, min(1.0, score)),
            4,
        )

    # =========================================================
    # FINAL SCORE
    # =========================================================

    def _calculate_final_score(
        self,
        rrf_score: float,
        ingredient_score: float,
    ) -> float:
        """
        Combine retrieval relevance with ingredient compatibility.

        Ingredient compatibility intentionally has the larger
        weight because this is a "cook with what I have" system.
        """

        # RRF scores are normally around 0.03, so normalize them
        # to approximately a 0-1 range.

        normalized_rrf = min(
            rrf_score * 30.0,
            1.0,
        )

        final_score = (
            self.RRF_WEIGHT * normalized_rrf
            + self.INGREDIENT_WEIGHT * ingredient_score
        )

        return round(
            max(0.0, min(1.0, final_score)),
            4,
        )

    # =========================================================
    # MATCH CLASSIFICATION
    # =========================================================

    def _classify_match(
        self,
        final_score: float,
        required_coverage: float,
    ) -> str:
        """
        Classify how useful a recipe is.

        good_match:
            Strong overall score and at least half of the
            required ingredients are available.

        possible_match:
            Some useful overlap but not strong enough to be
            the primary recommendation.

        low_match:
            Weak compatibility.
        """

        if (
            final_score >= self.GOOD_MATCH_SCORE
            and required_coverage
            >= self.GOOD_MATCH_REQUIRED_COVERAGE
        ):
            return "good_match"

        if final_score >= self.POSSIBLE_MATCH_SCORE:
            return "possible_match"

        return "low_match"

    # =========================================================
    # SEARCH
    # =========================================================

    def search(
        self,
        ingredients: list[str],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """
        Search recipes using hybrid retrieval and ingredient
        compatibility scoring.
        """

        # -----------------------------------------------------
        # Validate top_k
        # -----------------------------------------------------

        if top_k < 1:
            top_k = self.DEFAULT_TOP_K

        top_k = min(top_k, 20)

        # -----------------------------------------------------
        # Normalize user ingredients
        # -----------------------------------------------------

        ingredients = self._normalize_ingredients(
            ingredients
        )

        if not ingredients:
            return []

        # -----------------------------------------------------
        # Create query
        # -----------------------------------------------------

        query = " ".join(ingredients)

        # -----------------------------------------------------
        # BM25 retrieval
        # -----------------------------------------------------

        bm25_results = self.bm25.search(
            query=query,
            top_k=self.RETRIEVAL_K,
        )

        # -----------------------------------------------------
        # Vector retrieval
        # -----------------------------------------------------

        vector_results = self.vector_store.search(
            query=query,
            top_k=self.RETRIEVAL_K,
        )

        # -----------------------------------------------------
        # RRF
        # -----------------------------------------------------

        rrf_scores = self._calculate_rrf(
            bm25_results=bm25_results,
            vector_results=vector_results,
        )

        # -----------------------------------------------------
        # Build recipe lookup
        # -----------------------------------------------------

        recipes_by_id: dict[str, dict[str, Any]] = {}

        for result in bm25_results:
            recipe = result["recipe"]
            recipes_by_id[recipe["id"]] = recipe

        # -----------------------------------------------------
        # Add recipes from vector store
        # -----------------------------------------------------

        vector_ids = vector_results.get("ids", [])

        if vector_ids:
            for recipe_id in vector_ids[0]:

                if recipe_id in recipes_by_id:
                    continue

                recipe = self._find_recipe_by_id(
                    recipe_id
                )

                if recipe is not None:
                    recipes_by_id[recipe_id] = recipe

        # -----------------------------------------------------
        # Rank candidates by RRF
        # -----------------------------------------------------

        ranked_recipe_ids = sorted(
            rrf_scores.keys(),
            key=lambda recipe_id: rrf_scores[recipe_id],
            reverse=True,
        )

        # -----------------------------------------------------
        # Ingredient scoring
        # -----------------------------------------------------

        results: list[dict[str, Any]] = []

        for recipe_id in ranked_recipe_ids:

            recipe = recipes_by_id.get(recipe_id)

            if recipe is None:
                continue

            recipe_ingredients = recipe.get(
                "ingredients",
                [],
            )

            pantry_ingredients = recipe.get(
                "pantry_ingredients",
                [],
            )

            # -------------------------------------------------
            # Match ingredients
            # -------------------------------------------------

            match = self.ingredient_matcher.match(
                available_ingredients=ingredients,
                recipe_ingredients=recipe_ingredients,
            )

            # -------------------------------------------------
            # Match pantry ingredients separately
            # -------------------------------------------------

            normalized_available = {
                self.ingredient_matcher.normalize(item)
                for item in ingredients
            }

            missing_required = []
            missing_pantry = []

            normalized_pantry = {
                self.ingredient_matcher.normalize(item)
                for item in pantry_ingredients
            }

            for ingredient in recipe_ingredients:

                normalized = (
                    self.ingredient_matcher.normalize(
                        ingredient
                    )
                )

                if normalized in normalized_available:
                    continue

                if normalized in normalized_pantry:
                    missing_pantry.append(
                        ingredient
                    )
                else:
                    missing_required.append(
                        ingredient
                    )

            # -------------------------------------------------
            # Coverage
            # -------------------------------------------------

            total_ingredients = len(
                recipe_ingredients
            )

            matched_count = len(
                match["matched"]
            )

            coverage = (
                matched_count / total_ingredients
                if total_ingredients
                else 0.0
            )

            required_ingredients = [
                ingredient
                for ingredient in recipe_ingredients
                if self.ingredient_matcher.normalize(
                    ingredient
                ) not in normalized_pantry
            ]

            required_matched = [
                ingredient
                for ingredient in required_ingredients
                if self.ingredient_matcher.normalize(
                    ingredient
                ) in normalized_available
            ]

            required_coverage = (
                len(required_matched)
                / len(required_ingredients)
                if required_ingredients
                else 1.0
            )

            # -------------------------------------------------
            # Ingredient score
            # -------------------------------------------------

            ingredient_score = (
                self._calculate_ingredient_score(
                    coverage=coverage,
                    required_coverage=required_coverage,
                )
            )

            # -------------------------------------------------
            # Final score
            # -------------------------------------------------

            rrf_score = rrf_scores[recipe_id]

            final_score = (
                self._calculate_final_score(
                    rrf_score=rrf_score,
                    ingredient_score=ingredient_score,
                )
            )

            # -------------------------------------------------
            # Match type
            # -------------------------------------------------

            match_type = self._classify_match(
                final_score=final_score,
                required_coverage=required_coverage,
            )

            # -------------------------------------------------
            # Build result
            # -------------------------------------------------

            result = {
                "id": recipe["id"],
                "name": recipe["name"],
                "ingredients": recipe_ingredients,
                "pantry_ingredients": pantry_ingredients,
                "description": recipe.get(
                    "description",
                    "",
                ),
                "rrf_score": round(
                    rrf_score,
                    6,
                ),
                "ingredient_score": ingredient_score,
                "final_score": final_score,
                "matched": sorted(
                    match["matched"]
                ),
                "missing": sorted(
                    set(
                        self.ingredient_matcher.normalize(
                            item
                        )
                        for item in missing_required
                    )
                ),
                "missing_pantry": sorted(
                    set(
                        self.ingredient_matcher.normalize(
                            item
                        )
                        for item in missing_pantry
                    )
                ),
                "coverage": round(
                    coverage,
                    4,
                ),
                "required_coverage": round(
                    required_coverage,
                    4,
                ),
                "match_type": match_type,
            }

            results.append(result)

        # -----------------------------------------------------
        # IMPORTANT:
        # Sort by final score, not RRF score.
        # -----------------------------------------------------

        results.sort(
            key=lambda result: result["final_score"],
            reverse=True,
        )

        return results[:top_k]

    # =========================================================
    # FIND RECIPE
    # =========================================================

    def _find_recipe_by_id(
        self,
        recipe_id: str,
    ) -> dict[str, Any] | None:
        """
        Find a recipe by ID.

        BM25 already has the loaded recipe dataset, so use that
        instead of reading recipes.json repeatedly.
        """

        for recipe in self.bm25.recipes:
            if recipe.get("id") == recipe_id:
                return recipe

        return None

    # =========================================================
    # RECOMMENDATION CONFIDENCE
    # =========================================================

    def get_recommendation(
        self,
        results: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """
        Return the best recipe only when the result passes the
        confidence threshold.

        This prevents arbitrary weak retrieval results from
        being presented as recommendations.
        """

        if not results:
            return None

        best = results[0]

        if best["match_type"] == "good_match":
            return best

        return None