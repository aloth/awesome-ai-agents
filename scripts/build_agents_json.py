#!/usr/bin/env python3
"""Build agents.json from README.md, or check README.md for format errors.

README.md is the only file contributors edit. agents.json is generated from it
on every push to main and must never be edited by hand.

Usage:
    python3 scripts/build_agents_json.py           # write agents.json
    python3 scripts/build_agents_json.py --check   # validate README.md only

Writing agents.json reads the git history of README.md to date every entry
("added") and to list entries that were removed ("removed_entries"). This
needs a full clone (actions/checkout with fetch-depth: 0). --check does not.

Standard library only.
"""

import datetime
import ipaddress
import json
import posixpath
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
OUTPUT = ROOT / "agents.json"

REPOSITORY = "https://github.com/aloth/awesome-ai-agents"
HOMEPAGE = "https://aloth.github.io/awesome-ai-agents/"

# Sections that are not part of the list itself.
SKIPPED_SECTIONS = {"Contents", "License"}
# Sections whose items are plain text examples rather than linked entries.
TEXT_ONLY_SECTIONS = {"Use Cases & Case Studies"}
# Categories that keep their own ordering instead of alphabetical order.
UNSORTED_CATEGORIES = {"Research Papers", "Community"}
# Trailing words that indicate an entry description was cut off mid-sentence.
DANGLING_END_WORDS = re.compile(
    r"\b(?:and|or|the|a|an|with|for|of|to|in|on|by|from|that|which|as|at|into|via)$",
    re.IGNORECASE,
)

SEPARATOR = " \u2014 "  # the list format: "- [Name](URL) <em dash> Description"
ENTRY = re.compile(
    r"^- \[(?P<name>[^\]]+)\]\((?P<url>[^)\s]+)\)"
    r"(?: \((?P<year>\d{4})\))?"
    r"(?P<sep> \u2014 |: | - )(?P<desc>\S.*)$"
)
INLINE_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
# Lenient form used for old README versions, which did not all follow the format.
LOOSE_ENTRY = re.compile(r"^- \[(?P<name>[^\]]+)\]\((?P<url>https?://[^)\s]+)\)(?P<rest>.*)$")


def slugify(text):
    """GitHub-style heading anchor."""
    text = text.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def plain(markdown):
    """Description without Markdown markup."""
    text = INLINE_LINK.sub(r"\1", markdown)
    text = text.replace("**", "").replace("`", "")
    return text.strip()


def link_identity(url):
    """Compare current listings only. Keep the historical url_key unchanged."""
    parts = urlsplit(url)
    host = parts.hostname
    if not url.startswith('https://') or not host or parts.username is not None:
        raise ValueError('expected an https:// link with a host and no credentials')
    if parts.netloc.endswith(':') or re.search(r'[\\<>"()\x00-\x20\x7f]|%(?![0-9a-fA-F]{2})', url):
        raise ValueError('invalid URL, encode reserved characters in the link')
    port = parts.port  # urlsplit validates the port on access.
    host = host.removesuffix('.').encode('idna').decode().lower()
    if ':' in host or re.fullmatch(r'[0-9.]+', host):
        host = str(ipaddress.ip_address(host))
    elif not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label)
                 for label in host.split('.')):
        raise ValueError('invalid host')

    def unreserved(match):
        char = chr(int(match[1], 16))
        return char if char.isascii() and (char.isalnum() or char in '-._~') else match[0].upper()

    path = re.sub(r'%([0-9a-fA-F]{2})', unreserved, parts.path).rstrip('/')
    if host in {'github.com', 'www.github.com'}:
        host, path = 'github.com', posixpath.normpath(path or '/')
    query = tuple((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                  if not k.lower().startswith('utm_') and k.lower() not in {'gclid', 'fbclid'})
    if host == 'github.com' and re.fullmatch(r'/[^/]+/[^/]+', path):
        path, query = path.lower().removesuffix('.git'), ()
    return host, None if port == 443 else port, path, query


def parse(readme_text):
    entries, categories, errors = [], [], []
    category = subcategory = None

    after_entry = False
    for number, line in enumerate(readme_text.splitlines(), 1):
        line = line.rstrip()
        continuation = after_entry
        after_entry = after_entry and not line
        if line.startswith("## "):
            category = line[3:].strip()
            subcategory = None
            if category not in SKIPPED_SECTIONS:
                categories.append({"name": category, "slug": slugify(category), "subcategories": []})
            continue
        if line.startswith("### "):
            subcategory = line[4:].strip()
            if categories and category not in SKIPPED_SECTIONS:
                categories[-1]["subcategories"].append({"name": subcategory, "slug": slugify(subcategory)})
            continue
        if not category or category in SKIPPED_SECTIONS or not line or line == '---':
            continue
        if line.startswith('<!--') and line.endswith('-->'):
            continue
        if not line.startswith('- '):
            if continuation or re.match(r'^\s*(?:[-*+](?:\s|$)|\d+[.)]\s|[-*+]?\[)', line):
                errors.append(f"README.md:{number}: use one unindented '- [Name](URL)' line per entry")
            continue
        if category in TEXT_ONLY_SECTIONS and not line[2:].lstrip().startswith('['):
            continue

        match = ENTRY.match(line)
        if not match:
            errors.append(f"README.md:{number}: entry does not match '- [Name](https://...){SEPARATOR}Description': {line[:100]}")
            continue
        if match.group("sep") != SEPARATOR:
            errors.append(f"README.md:{number}: use '{SEPARATOR.strip()}' (em dash with a space on each side) between the link and the description")
        url = match.group("url")
        after_entry = True
        if not match.group("name").strip() or "[" in match.group("name"):
            errors.append(f"README.md:{number}: the entry needs a name")

        description_md = match.group("desc").strip()
        description_plain = plain(description_md)
        if not description_plain.strip():
            errors.append(f"README.md:{number}: missing description")
        if description_md.count("[") != description_md.count("]") or description_md.count("(") != description_md.count(")"):
            errors.append(f"README.md:{number}: unbalanced brackets or parentheses in description")
        if DANGLING_END_WORDS.search(description_plain):
            errors.append(f"README.md:{number}: description appears truncated (ends with '{description_plain.split()[-1]}')")
        entry = {
            "name": match.group("name").strip(),
            "url": url,
            "description": description_plain,
            "description_markdown": description_md,
            "category": category,
            "subcategory": subcategory,
            "_line": number,
        }
        if match.group("year"):
            entry["year"] = int(match.group("year"))
        entries.append(entry)

    seen_links, seen_names, historical_keys = {}, {}, {}
    for entry in entries:
        location = f"README.md:{entry['_line']}"
        # A project and its research paper may legitimately share a name.
        name = " ".join(entry["name"].casefold().split())
        kind = (name, entry["category"] == "Research Papers")
        if kind in seen_names:
            errors.append(f"{location}: duplicate name, first listed on line {seen_names[kind]}")
        seen_names.setdefault(kind, entry["_line"])
        try:
            key = link_identity(entry["url"])
        except ValueError as exc:
            errors.append(f"{location}: invalid link ({exc})")
            continue
        legacy = url_key(entry["url"])
        first = seen_links.get(key) or historical_keys.get(legacy)
        if first:
            errors.append(f"{location}: duplicate link, first listed on line {first}")
        seen_links.setdefault(key, entry["_line"])
        historical_keys.setdefault(legacy, entry["_line"])

    last_in_section = {}
    for entry in entries:
        if entry["category"] in UNSORTED_CATEGORIES:
            continue
        sec = (entry["category"], entry["subcategory"])
        prev = last_in_section.get(sec)
        if prev and entry["name"].lower() < prev["name"].lower():
            errors.append(
                f"README.md:{entry['_line']}: '{entry['name']}' is out of alphabetical order (should come before '{prev['name']}')"
            )
        last_in_section[sec] = entry

    for entry in entries:
        entry.pop("_line", None)

    categories = [c for c in categories if any(e["category"] == c["name"] for e in entries)]
    return entries, categories, errors


def url_key(url):
    return url.rstrip("/").lower()


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def loose_entries(readme_text):
    """Entries of any README version: {url_key: (name, url, description, category, subcategory)}."""
    found, category, subcategory = {}, None, None
    for line in readme_text.splitlines():
        if line.startswith("## "):
            category, subcategory = line[3:].strip(), None
        elif line.startswith("### "):
            subcategory = line[4:].strip()
        elif category not in SKIPPED_SECTIONS:
            match = LOOSE_ENTRY.match(line.rstrip())
            if match:
                rest = re.sub(r"^(?: \(\d{4}\))?\s*(?:\u2014|-|:)\s*", "", match.group("rest")).strip()
                found[url_key(match.group("url"))] = (match.group("name").strip(), match.group("url"), rest, category, subcategory)
    return found


def same_project(old, new):
    """Whether a removed and an added line in one commit are the same project under a new link."""
    old_name, new_name = old[0].lower(), new[0].lower()
    if old_name == new_name or old_name in new_name or new_name in old_name:
        return True
    return f"formerly {old_name}" in new[2].lower()


def history():
    """Replay the git history of README.md.

    Returns (added, previous_urls, removed). A link that changes in a commit
    that also removes the old link of the same project (same name, or the new
    description says "formerly <old name>", or the only change in that section)
    counts as a move: the entry keeps its original date.
    """
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        raise SystemExit("agents.json needs the full git history; use actions/checkout with fetch-depth: 0")
    commits = git("log", "--first-parent", "--reverse", "--format=%H %ct", "--", "README.md").split()
    added, previous, removed, alive = {}, {}, {}, {}
    for sha, stamp in zip(commits[0::2], commits[1::2]):
        day = datetime.datetime.fromtimestamp(int(stamp), datetime.timezone.utc).date().isoformat()
        now = loose_entries(git("show", f"{sha}:README.md"))
        gone = [k for k in alive if k not in now]
        new = [k for k in now if k not in alive]
        pairs = {}
        for k in new:
            match = [g for g in gone if g not in pairs.values() and same_project(alive[g], now[k])]
            if len(match) == 1:
                pairs[k] = match[0]
        for k in new:
            if k in pairs:
                continue
            section = (now[k][3], now[k][4])
            left_new = [n for n in new if n not in pairs and (now[n][3], now[n][4]) == section]
            left_gone = [g for g in gone if g not in pairs.values() and (alive[g][3], alive[g][4]) == section]
            if len(left_new) == 1 and len(left_gone) == 1:
                pairs[k] = left_gone[0]
        for k in new:
            if k in pairs:
                old = pairs[k]
                added[k] = added.pop(old)
                previous[k] = previous.pop(old, []) + [alive[old][1]]
            elif k in removed:
                added[k] = removed.pop(k)["added"]
            else:
                added.setdefault(k, day)
        for g in gone:
            if g in pairs.values():
                continue
            name, url, description, category, subcategory = alive[g]
            removed[g] = {
                "name": name, "url": url, "description": plain(description),
                "category": category, "subcategory": subcategory,
                "added": added.pop(g), "removed": day,
            }
            if g in previous:
                removed[g]["previous_urls"] = previous.pop(g)
        alive = now
    first_day = None
    if commits:
        first_day = datetime.datetime.fromtimestamp(int(commits[1]), datetime.timezone.utc).date().isoformat()
    return added, previous, sorted(removed.values(), key=lambda r: (r["removed"], r["name"].lower())), first_day


def build(entries, categories):
    added, previous, removed, first_day = history()
    today = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
    for entry in entries:
        key = url_key(entry["url"])
        entry["added"] = added.get(key, today)
        if previous.get(key):
            entry["previous_urls"] = previous[key]
    return {
        "name": "Awesome AI Agents",
        "description": "A curated list of AI agent frameworks, tools, platforms, research papers and resources.",
        "do_not_edit": True,
        "generated_from": "README.md",
        "note": "Generated from README.md by scripts/build_agents_json.py on every push to main. Edit README.md instead.",
        "license": "CC0-1.0",
        "repository": REPOSITORY,
        "homepage": HOMEPAGE,
        "fields": {
            "added": f"UTC date of the commit that first put the entry on the list. {first_day} is the date the list was created; entries with that date were part of the initial list.",
            "previous_urls": "Earlier links of the same entry, for projects that moved or were renamed.",
            "removed_entries": "Entries that were on the list and were taken off, with the dates they were added and removed.",
        },
        "entry_count": len(entries),
        "removed_count": len(removed),
        "categories": categories,
        "entries": entries,
        "removed_entries": removed,
    }


def main():
    entries, categories, errors = parse(README.read_text(encoding="utf-8"))
    for error in errors:
        print(f"::error::{error}" if "--github" in sys.argv else error, file=sys.stderr)
    if errors:
        print(f"{len(errors)} problem(s) in README.md", file=sys.stderr)
        return 1
    if "--check" in sys.argv:
        print(f"README.md OK: {len(entries)} entries in {len(categories)} categories")
        return 0
    data = json.dumps(build(entries, categories), ensure_ascii=False, indent=2) + "\n"
    OUTPUT.write_text(data, encoding="utf-8")
    print(f"wrote {OUTPUT.name}: {len(entries)} entries in {len(categories)} categories")
    return 0


if __name__ == "__main__":
    sys.exit(main())
