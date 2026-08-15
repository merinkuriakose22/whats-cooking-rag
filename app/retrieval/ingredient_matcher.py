import re


class IngredientMatcher:

    def normalize(self, ingredient: str) -> str:
        ingredient = ingredient.lower().strip()

        # Remove punctuation
        ingredient = re.sub(
            r"[^a-z0-9\s]",
            "",
            ingredient,
        )

        # Normalize whitespace
        ingredient = re.sub(
            r"\s+",
            " ",
            ingredient,
        )

        # Handle common English plural forms
        if ingredient.endswith("ies"):
            ingredient = ingredient[:-3] + "y"

        elif ingredient.endswith("oes"):
            ingredient = ingredient[:-2]

        elif ingredient.endswith("ses"):
            ingredient = ingredient[:-2]

        elif ingredient.endswith("xes"):
            ingredient = ingredient[:-2]

        elif ingredient.endswith("zes"):
            ingredient = ingredient[:-2]

        elif ingredient.endswith("ches"):
            ingredient = ingredient[:-2]

        elif ingredient.endswith("shes"):
            ingredient = ingredient[:-2]

        elif ingredient.endswith("s") and not ingredient.endswith("ss"):
            ingredient = ingredient[:-1]

        return ingredient

    def match(
        self,
        available_ingredients: list[str],
        recipe_ingredients: list[str],
        pantry_ingredients: list[str] | None = None,
    ):
        pantry_ingredients = pantry_ingredients or []

        available = {
            self.normalize(item)
            for item in available_ingredients
        }

        recipe = {
            self.normalize(item)
            for item in recipe_ingredients
        }

        pantry = {
            self.normalize(item)
            for item in pantry_ingredients
        }

        matched = recipe.intersection(available)

        # Required ingredients = recipe ingredients that are NOT pantry items
        required = recipe - pantry

        # Required ingredients the user does not have
        missing = required - available

        # Pantry ingredients the user does not have
        missing_pantry = pantry - available

        # All recipe ingredients the user has
        all_matched = recipe.intersection(available)

        required_matched = required.intersection(available)

        required_coverage = (
            len(required_matched) / len(required)
            if required
            else 1.0
        )

        overall_coverage = (
            len(all_matched) / len(recipe)
            if recipe
            else 0.0
        )

        # Pantry-aware score:
        # Required ingredients matter much more than pantry ingredients.
        if recipe:
            ingredient_score = (
                (len(required_matched) / len(required)) * 0.8
                if required
                else 0.8
            )

            pantry_score = (
                len(pantry.intersection(available)) / len(pantry)
                if pantry
                else 1.0
            )

            ingredient_score += 0.2 * pantry_score
        else:
            ingredient_score = 0.0

        return {
            "matched": sorted(matched),
            "missing": sorted(missing),
            "missing_pantry": sorted(missing_pantry),
            "coverage": overall_coverage,
            "required_coverage": required_coverage,
            "ingredient_score": ingredient_score,
        }