"""Chapter 6: call an API, load JSON into pandas, find the top repositories.
Run: python ch06_data_apis/github_repos.py ollama
Needs internet. Without it, the script uses a small built-in sample."""
import sys
import pandas as pd
import requests

SAMPLE = [{"name": "ollama", "stargazers_count": 150000}, {"name": "ollama-python", "stargazers_count": 8000},
          {"name": "ollama-js", "stargazers_count": 3000}]


def top_repos(user: str, n: int = 5) -> pd.DataFrame:
    try:
        r = requests.get(f"https://api.github.com/users/{user}/repos?per_page=100", timeout=10)
        r.raise_for_status()                    # turns 4xx/5xx into an exception
        data = r.json()
    except requests.RequestException as e:
        print("API not reachable, using sample data:", e.__class__.__name__)
        data = SAMPLE
    df = pd.DataFrame(data)[["name", "stargazers_count"]]
    return df.sort_values("stargazers_count", ascending=False).head(n)


if __name__ == "__main__":
    print(top_repos(sys.argv[1] if len(sys.argv) > 1 else "ollama"))
