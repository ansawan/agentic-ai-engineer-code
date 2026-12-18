"""Chapter 6: call an API, check the response, load JSON into pandas, find the top repositories.
Run: python ch06_data_apis/github_repos.py ollama          (needs internet)
     python ch06_data_apis/github_repos.py --offline       (uses a clearly labelled sample, no internet)"""
import sys
import pandas as pd
import requests

SAMPLE = [{"name": "sample-repo-a", "stargazers_count": 1500}, {"name": "sample-repo-b", "stargazers_count": 80},
          {"name": "sample-repo-c", "stargazers_count": 30}]    # made-up rows for offline practice
COLUMNS = ["name", "stargazers_count"]


def fetch_repos(user: str, max_pages: int = 3, session=requests) -> list[dict]:
    """All public repos of a user, page by page (GitHub returns at most 100 per page)."""
    repos = []
    for page in range(1, max_pages + 1):
        r = session.get(f"https://api.github.com/users/{user}/repos",
                        params={"per_page": 100, "page": page}, timeout=10)
        r.raise_for_status()                    # check BEFORE reading the body: 4xx/5xx become an exception
        batch = r.json()
        repos += batch
        if len(batch) < 100:
            break
    return repos


def top_repos(data: list[dict], n: int = 5) -> pd.DataFrame:
    if not data:                                # an empty list has no columns to select
        return pd.DataFrame(columns=COLUMNS)
    return pd.DataFrame(data)[COLUMNS].sort_values("stargazers_count", ascending=False).head(n)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "ollama"
    if arg == "--offline":
        print("OFFLINE SAMPLE DATA (not real GitHub numbers)")
        print(top_repos(SAMPLE))
    else:
        try:
            print(top_repos(fetch_repos(arg)))
        except requests.RequestException as e:
            print("Request failed:", e, "\nTry again later, or run with --offline to practise with sample data.")
