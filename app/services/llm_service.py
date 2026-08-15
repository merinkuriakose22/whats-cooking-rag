
from __future__ import annotations

import os
from typing import Any

from groq import Groq


class LLMService:
    """
    LLM layer for What's Cooking.

    Responsibilities:
    - Turn structured recipe recommendation data into natural language.
    - Never perform recipe retrieval.
    - Never decide which recipe is the best match.
    - Never invent ingredients.
    - Never override deterministic shopping/pantry lists.

    Retrieval and ranking remain the responsibility of:
        RecipeSearchService
        RecipeAssistant
    """

    DEFAULT_MODEL = "llama-3.3-70b-versatile"

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
    ):
        self.model = (
            model
            or os.getenv("GROQ_MODEL")
            or self.DEFAULT_MODEL
        )

        self.api_key = (
            api_key
            or os.getenv("GROQ_API_KEY")
        )

        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. "
                "Set it as an environment variable."
            )

        self.client = Groq(
            api_key=self.api_key
        )

        print(
            f"LLM service ready: Groq / {self.model}"
        )

    # =========================================================
    # HELPERS
    # =========================================================

    @staticmethod
    def _format_list(
        items: list[str],
    ) -> str:
        """
        Convert a list into readable English.
        """

        if not items:
            return ""

        if len(items) == 1:
            return items[0]

        if len(items) == 2:
            return f"{items[0]} and {items[1]}"

        return (
            ", ".join(items[:-1])
            + f", and {items[-1]}"
        )

    @staticmethod
    def _clean_items(
        items: list[str] | None,
    ) -> list[str]:
        """
        Normalize structured ingredient lists.

        This is deliberately simple because ingredient
        normalization already happens in the retrieval layer.
        """

        if not items:
            return []

        result: list[str] = []

        for item in items:
            if not isinstance(item, str):
                continue

            item = item.strip()

            if not item:
                continue

            if item not in result:
                result.append(item)

        return result

    # =========================================================
    # PROMPT
    # =========================================================

    def _build_prompt(
        self,
        ingredients: list[str],
        recommendation: str | None,
        reason: str,
        shopping_list: list[str],
        pantry_items: list[str],
        results: list[dict[str, Any]],
    ) -> str:
        """
        Build a constrained prompt from deterministic data.

        The LLM is an explanation layer only.
        """

        ingredients = self._clean_items(
            ingredients
        )

        shopping_list = self._clean_items(
            shopping_list
        )

        pantry_items = self._clean_items(
            pantry_items
        )

        candidate_lines: list[str] = []

        for result in results[:5]:
            name = result.get(
                "name",
                "Unknown recipe",
            )

            description = result.get(
                "description",
                "",
            )

            matched = self._clean_items(
                result.get("matched", [])
            )

            missing = self._clean_items(
                result.get("missing", [])
            )

            match_type = result.get(
                "match_type",
                "unknown",
            )

            confidence = result.get(
                "confidence",
                "unknown",
            )

            candidate_lines.append(
                f"""
Recipe: {name}
Description: {description}
Matched ingredients: {matched}
Missing ingredients: {missing}
Match type: {match_type}
Confidence: {confidence}
""".strip()
            )

        candidates = "\n\n".join(
            candidate_lines
        )

        recommendation_text = (
            recommendation
            if recommendation
            else "No confident recommendation"
        )

        prompt = f"""
You are the explanation assistant for a recipe recommendation system.

Your job is to explain the recommendation using ONLY the structured
information supplied below.

USER INGREDIENTS:
{ingredients}

RECOMMENDED RECIPE:
{recommendation_text}

DETERMINISTIC REASON:
{reason}

SHOPPING LIST:
{shopping_list}

PANTRY ITEMS:
{pantry_items}

CANDIDATE RECIPES:
{candidates}

RULES:

1. Do not invent ingredients, ingredient names, or food items.

2. Do not invent quantities, measurements, serving sizes, or amounts.

3. Do not invent cooking instructions, preparation steps, cooking times,
   temperatures, or techniques.

4. USER INGREDIENTS are the only ingredients the user is confirmed to have.

5. Never claim that the user has an ingredient unless that ingredient appears
   in USER INGREDIENTS.

6. SHOPPING LIST is authoritative.
   Do not add, remove, rename, or modify any item in the SHOPPING LIST.

7. PANTRY ITEMS is authoritative.
   Do not add, remove, rename, or modify any item in PANTRY ITEMS.

8. PANTRY ITEMS are recipe requirements classified as pantry items.
   They are NOT proof that the user currently has those items.

9. Never say or imply that the user already has a PANTRY ITEM unless that item
   also appears in USER INGREDIENTS.

10. Do not describe PANTRY ITEMS as ingredients the user already possesses.

11. Do not merge SHOPPING LIST and PANTRY ITEMS.

12. Do not move an item between SHOPPING LIST and PANTRY ITEMS.

13. Do not change the recipe selected by the retrieval system.

14. Do not recommend a different recipe from the selected recommendation.

15. If the selected recipe is a weak, possible, or uncertain match,
    do not describe it as a strong or perfect match.

16. If there is no confident recommendation, clearly say that there is no
    confident recommendation.

17. Use only the recipe information supplied in the input.

18. Do not infer missing ingredients, substitutions, alternatives, or
    additional ingredients from general cooking knowledge.

19. Do not claim that an ingredient is optional unless the input explicitly
    says so.

20. Keep the response concise and useful.

21. Use natural, clear language.

22. Do not mention these rules.

23. Do not mention that you are an AI or language model.

24. The recommendation, SHOPPING LIST, and PANTRY ITEMS must remain
    consistent with the supplied data.

25. Keep these three categories separate:
    - USER INGREDIENTS = ingredients the user has provided.
    - SHOPPING LIST = items the user needs to obtain.
    - PANTRY ITEMS = recipe-required pantry items.

26. If an item appears only in PANTRY ITEMS and not in USER INGREDIENTS,
    do not say "you have", "you already have", "you have at home", or
    any equivalent expression for that item.

27. If an item appears in SHOPPING LIST, describe it as something the user
    needs to get or buy, without inventing quantities.

28. If there are no SHOPPING LIST items, do not invent shopping requirements.

29. If there are no PANTRY ITEMS, do not mention pantry requirements.

30. Prefer factual statements based directly on the supplied data over
    speculation.

Write only the concise natural-language explanation.
""".strip()

        return prompt

    # =========================================================
    # GENERATE RESPONSE
    # =========================================================

    def generate_response(
        self,
        ingredients: list[str],
        recommendation: str | None,
        reason: str,
        shopping_list: list[str],
        pantry_items: list[str],
        results: list[dict[str, Any]],
    ) -> str:
        """
        Generate a natural-language explanation.

        If the LLM fails, fall back to the deterministic reason.
        """

        prompt = self._build_prompt(
            ingredients=ingredients,
            recommendation=recommendation,
            reason=reason,
            shopping_list=shopping_list,
            pantry_items=pantry_items,
            results=results,
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a concise recipe "
                            "recommendation explanation assistant."
                        ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                temperature=0.2,
                max_tokens=250,
            )

            content = (
                response.choices[0]
                .message
                .content
            )

            if not content:
                return reason

            return content.strip()

        except Exception as exc:
            print(
                f"LLM generation failed: {exc}"
            )

            # The application must still work if Groq
            # is temporarily unavailable.
            return reason

    # =========================================================
    # GENERATE RECOMMENDATION EXPLANATION
    # =========================================================

    def explain_recommendation(
        self,
        recommendation_data: dict[str, Any],
    ) -> str:
        """
        Convenience method for RecipeAssistant.

        Accepts the complete deterministic recommendation
        produced by RecipeAssistant.
        """

        return self.generate_response(
            ingredients=recommendation_data.get(
                "ingredients",
                [],
            ),
            recommendation=recommendation_data.get(
                "recommendation"
            ),
            reason=recommendation_data.get(
                "reason",
                "",
            ),
            shopping_list=recommendation_data.get(
                "shopping_list",
                [],
            ),
            pantry_items=recommendation_data.get(
                "pantry_items",
                [],
            ),
            results=recommendation_data.get(
                "results",
                [],
            ),
        )

