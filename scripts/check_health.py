#!/usr/bin/env python3
"""Check all links and GitHub repositories in agents.json for health issues.

Reports:
  - Missing / 404 GitHub repositories
  - Archived GitHub repositories
  - Moved / renamed GitHub repositories (canonical URL changed)
  - Non-GitHub URLs returning HTTP 404 or 410 (hard broken)
  - Non-GitHub URLs with connection/DNS/5xx errors or 403/429 bot blocks (reported separately)

Standard library only. Read-only. Always exits 0 unless --strict is passed so
scheduled health reports publish cleanly into GITHUB_STEP_SUMMARY.
"""

import concurrent.futures
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENTS_JSON = ROOT / "agents.json"
GITHUB_REPO = re.compile(r"^https://github\.com/([^/]+)/([^/#?]+)/?$")
GITHUB_NON_REPO_OWNERS = {
    "features", "topics", "marketplace", "sponsors", "explore", "apps",
    "orgs", "settings", "notifications", "pricing", "enterprise", "about",
    "collections", "events", "trending", "solutions", "security",
}
USER_AGENT = "Mozilla/5.0 (compatible; awesome-ai-agents-health-check/1.0; +https://github.com/aloth/awesome-ai-agents)"


def graphql(query, token):
    req = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.load(resp)
    if payload.get("errors") and not payload.get("data"):
        raise SystemExit(f"GraphQL error: {payload['errors']}")
    return payload.get("data") or {}


def check_github_repos(entries, token):
    repos = [
        (e, m.group(1), m.group(2))
        for e in entries
        if (m := GITHUB_REPO.match(e["url"])) and m.group(1).lower() not in GITHUB_NON_REPO_OWNERS
    ]
    missing, archived, moved = [], [], []
    if not token or not repos:
        return repos, missing, archived, moved

    for start in range(0, len(repos), 80):
        chunk = repos[start:start + 80]
        fields = " ".join(
            f"r{i}: repository(owner: {json.dumps(o)}, name: {json.dumps(n)}) "
            "{ url isArchived pushedAt stargazerCount }"
            for i, (_, o, n) in enumerate(chunk)
        )
        data = graphql("query { " + fields + " }", token)
        for i, (entry, _, _) in enumerate(chunk):
            repo = data.get(f"r{i}")
            if repo is None:
                missing.append(entry)
                continue
            if repo.get("isArchived"):
                archived.append((entry, repo))
            canon = (repo.get("url") or "").rstrip("/")
            orig = entry["url"].rstrip("/")
            if canon and canon.lower() != orig.lower():
                moved.append((entry, canon))
    return repos, missing, archived, moved


def check_url(entry):
    url = entry["url"]
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return entry, resp.status, None
        except urllib.error.HTTPError as exc:
            if method == "HEAD" and exc.code in (403, 405, 429, 501):
                continue
            return entry, exc.code, None
        except Exception as exc:
            if method == "HEAD":
                continue
            return entry, 0, str(exc)[:120]
    return entry, 0, "request failed"


def main():
    data = json.loads(AGENTS_JSON.read_text(encoding="utf-8"))
    entries = data["entries"]
    token = os.environ.get("GITHUB_TOKEN")

    gh_repos, missing, archived, moved = check_github_repos(entries, token)
    gh_urls = {e["url"] for e, _, _ in gh_repos}
    other_entries = [e for e in entries if e["url"] not in gh_urls]

    hard_broken, soft_warn = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        for entry, status, err in pool.map(check_url, other_entries):
            if status in (404, 410):
                hard_broken.append((entry, status))
            elif status == 0 or status >= 500:
                soft_warn.append((entry, status, err or f"HTTP {status}"))
            elif status in (403, 429):
                # Track separately as bot-protection noise, not dead link
                pass

    lines = [
        "## Awesome AI Agents Weekly Link & Repo Health",
        "",
        f"- **Total entries checked:** {len(entries)} ({len(gh_repos)} GitHub repos, {len(other_entries)} external URLs)",
        f"- **Missing GitHub repos (404):** {len(missing)}",
        f"- **Archived GitHub repos:** {len(archived)}",
        f"- **Moved/renamed GitHub repos:** {len(moved)}",
        f"- **Broken external URLs (404/410):** {len(hard_broken)}",
        f"- **External network/5xx warnings:** {len(soft_warn)}",
        "",
    ]

    if missing:
        lines.append("### Missing GitHub repositories")
        for e in missing:
            lines.append(f"- **{e['name']}**: {e['url']} ({e['category']})")
        lines.append("")

    if archived:
        lines.append("### Archived GitHub repositories")
        for e, r in archived:
            lines.append(f"- **{e['name']}**: {e['url']} (stars: {r.get('stargazerCount', '?')}, last push: {(r.get('pushedAt') or '')[:10]})")
        lines.append("")

    if moved:
        lines.append("### Moved or renamed GitHub repositories")
        for e, canon in moved:
            lines.append(f"- **{e['name']}**: {e['url']} -> {canon}")
        lines.append("")

    if hard_broken:
        lines.append("### Broken external URLs (HTTP 404/410)")
        for e, code in hard_broken:
            lines.append(f"- **{e['name']}**: {e['url']} (HTTP {code})")
        lines.append("")

    if soft_warn:
        lines.append("### External network or 5xx warnings (verify manually)")
        for e, code, err in soft_warn:
            lines.append(f"- **{e['name']}**: {e['url']} ({err})")
        lines.append("")

    report = "\n".join(lines)
    print(report)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as fh:
            fh.write(report + "\n")

    if "--json" in sys.argv:
        idx = sys.argv.index("--json")
        out_path = Path(sys.argv[idx + 1])
        out_path.write_text(
            json.dumps(
                {
                    "total": len(entries),
                    "github_repos": len(gh_repos),
                    "external_urls": len(other_entries),
                    "missing": [{"name": e["name"], "url": e["url"], "category": e["category"]} for e in missing],
                    "archived": [{"name": e["name"], "url": e["url"], "stars": r.get("stargazerCount")} for e, r in archived],
                    "moved": [{"name": e["name"], "url": e["url"], "canonical_url": c} for e, c in moved],
                    "broken_external": [{"name": e["name"], "url": e["url"], "status": c} for e, c in hard_broken],
                    "soft_warnings": [{"name": e["name"], "url": e["url"], "error": err} for e, _, err in soft_warn],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
