# Contributing to Awesome AI Agents

## Guidelines

### Adding an entry

- One line per entry: `- [Name](https://...) — Description`, one sentence, preferably 25 words or fewer
- Sort alphabetically within each section or subsection, except Research Papers and Community, which keep editorial order.
- No promotional content or paid placements

What qualifies depends on the kind of entry:

| Kind | Requirement |
|---|---|
| Open-source project | Commits within the last 6 months, and 100+ GitHub stars or from an established organization |
| Product or platform without a public repository | Generally available from an established vendor |
| Research paper | Peer-reviewed, or widely cited (50+ citations) |
| Course, tutorial or community | Freely accessible and maintained |

### Staying on the list

These requirements apply when an entry is added. Existing entries stay unless the project is archived, replaced by a successor, or its link no longer works. Moved repositories are updated to their new URL. A monthly maintenance check lists such cases, and removals go through a regular pull request.

## How to Contribute

**Not sure if your project fits?** [Open a suggestion issue](https://github.com/aloth/awesome-ai-agents/issues/new?template=add-project.yml) first - we'll let you know.

**Ready to submit?** Open a PR:

1. Fork this repository
2. Add your entry in the appropriate section of `README.md`, as one line in the form `- [Name](https://...) — Description`
3. Submit a PR with a brief explanation of why it belongs here

**Edit `README.md` only.** `agents.json` and the [landing page](https://aloth.github.io/awesome-ai-agents/) are generated from `README.md` after your PR is merged. A PR that changes `agents.json` fails the format check. The check also reports entries that do not follow the line format above.

## What CI checks

Every PR reports the required `check` status. Documentation-only changes outside the list still report a result. Changes to the list, scripts or check workflow run the validator and regression tests. Keep entry submissions separate from maintenance changes.

- Start at column one with a hyphen and a space. Keep the name, HTTPS link, optional publication year and description on the same line. Use the separator shown above, with one space on each side.
- Do not repeat names or links across sections. A paper may share its project's name if the links differ. For duplicate checks, fragments, common tracking parameters and trailing slashes do not distinguish links. GitHub repository roots also ignore query parameters and a final `.git`.
- Descriptions over 25 words trigger a warning, not a rejection. Eligibility and editorial quality are reviewed separately from formatting.

Run `python3 scripts/build_agents_json.py --check` locally. To run the regression suite, use `python3 -m unittest discover -s scripts`.

## Quality Checks

Before submitting, verify:
- [ ] Link works and is not behind a paywall (for tools/frameworks)
- [ ] Entry meets the requirement for its kind (see the table above)
- [ ] Description is one sentence, preferably 25 words or fewer
- [ ] Correct placement for the section
