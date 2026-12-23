"""Regression tests for README entry parsing and validation."""

import unittest

from build_agents_json import parse


def entry(name, url):
    return f"- [{name}]({url}) \u2014 Runs tasks."


def errors_for(text):
    _, _, errors = parse(text)
    return errors


class ParseTests(unittest.TestCase):
    def test_entry_and_category_fields(self):
        text = (
            "## Contents\n- [Tools](#tools)\n"
            "## Tools\n### Code Review\n"
            "- [Alpha](https://example.org/a) \u2014 Checks **code** with `rules`.\n"
            "## Use Cases & Case Studies\n### Testing\n- Run checks on each change.\n"
            "## License\n- [Terms](LICENSE)\n"
        )
        entries = [{
            "name": "Alpha",
            "url": "https://example.org/a",
            "description": "Checks code with rules.",
            "description_markdown": "Checks **code** with `rules`.",
            "category": "Tools",
            "subcategory": "Code Review",
        }]
        categories = [{
            "name": "Tools",
            "slug": "tools",
            "subcategories": [{"name": "Code Review", "slug": "code-review"}],
        }]
        self.assertEqual(parse(text), (entries, categories, []))

    def test_malformed_entries_are_not_silently_skipped(self):
        link = "[Beta](https://example.org/b)"
        body = f"{link} \u2014 Runs tasks."
        for line in (f"* {body}", f"+ {body}", f"  - {body}", body, link):
            with self.subTest(line=line):
                self.assertTrue(errors_for(f"## Tools\n{line}"))

    def test_entry_must_fit_on_one_line(self):
        line = entry("Alpha", "https://example.org/a")
        for extra in ("More details.", "  More details."):
            with self.subTest(extra=extra):
                self.assertTrue(errors_for(f"## Tools\n{line}\n{extra}"))

    def test_invalid_entry_fields(self):
        for line in (
            entry("", "https://example.org"),
            entry("  ", "https://example.org"),
            entry("Alpha", "http://example.org"),
            entry("Alpha", "https:///path"),
            entry("Alpha", "https://:443/path"),
            entry("Alpha", "https://example.org:bad"),
            entry("Alpha", "https://example.org:65536"),
            "- [Alpha](https://example.org)",
            "- [Alpha](https://example.org): Runs tasks.",
            "- [Alpha](https://example.org) - Runs tasks.",
            "- [Alpha](https://example.org) \u2014 Runs [tasks.",
            "- [Alpha](https://example.org) \u2014 Runs (tasks.",
            "- [Alpha](https://example.org) \u2014 Runs tasks with",
        ):
            with self.subTest(line=line):
                self.assertTrue(errors_for(f"## Tools\n{line}"))

    def test_duplicate_links_across_sections(self):
        for url, suffix in (
            ("https://example.org/tool", "/"),
            ("https://example.org/tool", "?utm_source=list"),
            ("https://github.com/example/tool", "?tab=readme-ov-file"),
        ):
            with self.subTest(url=url, suffix=suffix):
                first = entry("Alpha", url)
                second = entry("Beta", url + suffix)
                errors = errors_for(f"## Tools\n{first}\n## Libraries\n{second}")
                self.assertIn("duplicate", " ".join(errors).lower())

    def test_duplicate_names_across_sections(self):
        first = entry("Alpha Tool", "https://example.org/a")
        second = entry("ALPHA  tool", "https://example.org/b")
        errors = errors_for(f"## Tools\n{first}\n## Libraries\n{second}")
        self.assertIn("duplicate", " ".join(errors).lower())

    def test_distinct_resources_keep_their_urls(self):
        urls = [
            "https://example.org/view?id=1",
            "https://example.org/view?id=2",
            "https://github.com/example/tool/blob/main/guide.md",
            "https://github.com/example/tool/blob/main/tutorial.md",
        ]
        lines = [entry(f"Guide {i}", url) for i, url in enumerate(urls)]
        entries, _, errors = parse("## Guides\n" + "\n".join(lines))
        self.assertEqual(errors, [])
        self.assertEqual([item["url"] for item in entries], urls)

    def test_alphabetical_order_is_local_to_each_group(self):
        alpha = entry("alpha", "https://example.org/a")
        beta = entry("Beta", "https://example.org/b")
        for heading in ("## Tools", "## Tools\n### Review"):
            with self.subTest(heading=heading):
                self.assertEqual(errors_for(f"{heading}\n{alpha}\n{beta}"), [])
                errors = errors_for(f"{heading}\n{beta}\n{alpha}")
                self.assertIn("order", " ".join(errors).lower())
        text = f"## Tools\n### Review\n{beta}\n### Testing\n{alpha}"
        self.assertEqual(errors_for(text), [])

    def test_community_and_papers_keep_source_order_and_year_is_optional(self):
        text = (
            "## Community\n"
            "- [Zeta](https://example.org/z) \u2014 Forum.\n"
            "- [Alpha](https://example.org/a) \u2014 Chat.\n"
            "## Research Papers\n### Surveys\n"
            "- [Gamma](https://example.org/g) (2025) \u2014 Survey.\n"
            "- [Beta](https://example.org/b) \u2014 Review.\n"
        )
        entries, _, errors = parse(text)
        self.assertEqual(errors, [])
        self.assertEqual([e["name"] for e in entries], ["Zeta", "Alpha", "Gamma", "Beta"])
        self.assertIsNone(entries[0]["subcategory"])
        self.assertEqual(entries[2]["year"], 2025)
        self.assertNotIn("year", entries[3])

    def test_description_length_is_advisory(self):
        for count in (25, 26):
            with self.subTest(count=count):
                description = "Checks " + "sample " * (count - 2) + "tasks."
                text = f"## Tools\n- [Alpha](https://example.org) \u2014 {description}"
                entries, _, errors = parse(text)
                self.assertEqual(errors, [])
                self.assertEqual(entries[0]["description"], description)

    def test_bad_list_markers_and_empty_fields(self):
        for line in ("-", "* **[Name](https://example.org)**", "  - Name", "1. Name", "-\tName",
                     "- [[Alpha](https://example.org) \u2014 Checks code.",
                     "- [Alpha](https://example.org) \u2014 ****"):
            with self.subTest(line=line):
                self.assertTrue(errors_for("## Tools\n" + line))

    def test_bad_hosts_and_escapes(self):
        for target in ("foo..", "example.org/path%2", "example.org/%ZZ", "https://", "999.999.999.999",
                       "example.org/<bad>", "example.org/a(b", "user@example.org"):
            with self.subTest(target=target):
                self.assertTrue(errors_for("## Tools\n" + entry("Alpha", "https://" + target)))

    def test_repository_aliases(self):
        first = entry("Alpha", "https://github.com/sample/tool")
        for alias in ("github.com/sample/%74ool", "www.github.com/SAMPLE/Tool.git#readme",
                      "github.com/sample/./tool", "github.com:443/sample/tool"):
            with self.subTest(alias=alias):
                second = entry("Beta", "https://" + alias)
                self.assertIn("duplicate link", " ".join(errors_for(f"## Tools\n{first}\n{second}")))

    def test_paper_and_implementation_can_share_a_name(self):
        project = entry("Example", "https://github.com/example/tool")
        paper = entry("Example", "https://example.org/paper")
        self.assertEqual(errors_for(f"## Tools\n{project}\n\n## Research Papers\n{paper}"), [])

    def test_historical_keys_and_idna(self):
        for left, right in (("example.org/Foo", "example.org/foo"),
                            ("bücher.de", "xn--bcher-kva.de")):
            first = entry("Alpha", "https://" + left)
            second = entry("Beta", "https://" + right)
            self.assertIn("duplicate link", " ".join(errors_for(f"## Tools\n{first}\n{second}")))
