
import { useState } from "react";
import "./App.css";

type RecipeResult = {
  id: string;
  name: string;
  ingredients: string[];
  pantry_ingredients: string[];
  description: string;
  rrf_score: number;
  ingredient_score: number;
  final_score: number;
  matched: string[];
  missing: string[];
  missing_pantry: string[];
  coverage: number;
  required_coverage: number;
  match_type: string;
  confidence?: string;
};

type SearchResponse = {
  ingredients: string[];
  recommendation: string | null;
  reason: string;
  shopping_list: string[];
  pantry_items: string[];
  results: RecipeResult[];
};

function App() {
  const [input, setInput] = useState("");
  const [data, setData] = useState<SearchResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const searchRecipes = async () => {
    const ingredients = input
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);

    if (ingredients.length === 0) {
      setError("Please enter at least one ingredient.");
      return;
    }

    setLoading(true);
    setError("");
    setData(null);

    try {
      const response = await fetch("http://127.0.0.1:8000/search", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          ingredients,
          top_k: 3,
        }),
      });

      if (!response.ok) {
        throw new Error(`API request failed: ${response.status}`);
      }

      const result: SearchResponse = await response.json();
      setData(result);
    } catch (err) {
      console.error(err);
      setError(
        "Could not connect to the recipe API. Make sure FastAPI is running on port 8000."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (
    event: React.KeyboardEvent<HTMLInputElement>
  ) => {
    if (event.key === "Enter") {
      searchRecipes();
    }
  };

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>What's Cooking?</h1>
          <p>
            Find recipes based on the ingredients you have.
          </p>
        </div>
      </header>

      <main className="container">
        <section className="search-section">
          <label htmlFor="ingredients">
            What ingredients do you have?
          </label>

          <div className="search-row">
            <input
              id="ingredients"
              type="text"
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="chicken, tomatoes, rice"
              disabled={loading}
            />

            <button
              onClick={searchRecipes}
              disabled={loading}
            >
              {loading ? "Finding..." : "Find Recipes"}
            </button>
          </div>

          <p className="hint">
            Separate ingredients with commas.
          </p>
        </section>

        {error && (
          <div className="error">
            {error}
          </div>
        )}

        {data && (
          <>
            {data.recommendation ? (
              <section className="recommended">
                <div className="section-label">
                  RECOMMENDED
                </div>

                <h2>{data.recommendation}</h2>

                <p className="reason">
                  {data.reason}
                </p>

                <div className="columns">
                  <div className="info-box">
                    <h3>You have</h3>

                    {data.ingredients.length > 0 ? (
                      <ul>
                        {data.ingredients.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    ) : (
                      <p>None</p>
                    )}
                  </div>

                  <div className="info-box">
                    <h3>Need to buy</h3>

                    {data.shopping_list.length > 0 ? (
                      <ul>
                        {data.shopping_list.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    ) : (
                      <p>Nothing</p>
                    )}
                  </div>

                  <div className="info-box">
                    <h3>Pantry items</h3>

                    {data.pantry_items.length > 0 ? (
                      <ul>
                        {data.pantry_items.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    ) : (
                      <p>None</p>
                    )}
                  </div>
                </div>
              </section>
            ) : (
              <section className="no-recommendation">
                <h2>No confident recommendation</h2>
                <p>{data.reason}</p>
              </section>
            )}

            {data.results.length > 0 && (
              <section className="results-section">
                <div className="section-label">
                  OTHER MATCHES
                </div>

                <div className="recipe-grid">
                  {data.results
                    .filter(
                      (recipe) =>
                        recipe.name !== data.recommendation
                    )
                    .map((recipe) => (
                      <article
                        className="recipe-card"
                        key={recipe.id}
                      >
                        <h3>{recipe.name}</h3>

                        <p>
                          {recipe.description}
                        </p>

                        <div className="match">
                          <span>
                            {recipe.match_type.replace(
                              "_",
                              " "
                            )}
                          </span>

                          {recipe.confidence && (
                            <span>
                              {recipe.confidence}
                            </span>
                          )}
                        </div>

                        {recipe.matched.length > 0 && (
                          <div>
                            <strong>Matched:</strong>
                            <p className="small-list">
                              {recipe.matched.join(", ")}
                            </p>
                          </div>
                        )}

                        {recipe.missing.length > 0 && (
                          <div>
                            <strong>Missing:</strong>
                            <p className="small-list">
                              {recipe.missing.join(", ")}
                            </p>
                          </div>
                        )}
                      </article>
                    ))}
                </div>
              </section>
            )}
          </>
        )}
      </main>
    </div>
  );
}

export default App;

