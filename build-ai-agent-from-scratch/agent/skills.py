"""Agent skills (Ch 8, Listings 8.27-8.30).

A skill is a folder with a SKILL.md: YAML frontmatter (name, description) plus instructions,
and optionally scripts. Progressive disclosure: only the one-line descriptions go in the system
prompt. The agent reads a full SKILL.md (with bash or Python in the sandbox) only when a task
needs it, so many skills cost little context until they are used.

Same as the book's `scratch_agents/skills.py`. The frontmatter parser is deliberately minimal:
one `key: value` per line, no nested YAML or multi-line values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SANDBOX_SKILLS_PATH = "/home/user/skills"


@dataclass
class SkillInfo:
    """Information about a discovered skill."""
    name: str
    description: str
    path: Path


def parse_frontmatter(content: str) -> dict:
    """Extract YAML frontmatter from markdown file."""
    pattern = r'^---\s*\n(.*?)\n---'
    match = re.match(pattern, content, re.DOTALL)
    if not match:
        return {}
    result = {}
    for line in match.group(1).split('\n'):
        if ':' in line:
            key, value = line.split(':', 1)
            result[key.strip()] = value.strip().strip('"\'')
    return result


def load_skill(skill_dir: Path) -> SkillInfo | None:
    """Read SKILL.md from a skill directory. None if missing, or if name/description are missing."""
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        return None

    frontmatter = parse_frontmatter(skill_md.read_text(encoding='utf-8'))
    name = frontmatter.get('name')
    description = frontmatter.get('description')
    if not name or not description:
        return None

    return SkillInfo(name=name, description=description, path=skill_dir)


def discover_skills(skills_path: str | Path) -> list[SkillInfo]:
    """Each non-hidden subdirectory with a valid SKILL.md is a skill. Sorted for a stable prompt."""
    skills_dir = Path(skills_path)
    if not skills_dir.exists():
        return []

    skills = []
    for item in sorted(skills_dir.iterdir()):
        if item.is_dir() and not item.name.startswith("."):
            skill = load_skill(item)
            if skill:
                skills.append(skill)
    return skills


def generate_skills_prompt(skills: list[SkillInfo], sandbox_path: str = SANDBOX_SKILLS_PATH) -> str:
    """The system-prompt section: name, description and SKILL.md location per skill. Nothing else."""
    if not skills:
        return ""

    lines = [
        "## Available Skills",
        "The following skills are available in the sandbox environment:",
        "",
    ]
    for skill in skills:
        lines.append(f"### {skill.name}")
        lines.append(f"- Description: {skill.description}")
        lines.append(f"- Path: {sandbox_path}/{skill.name}/")
        lines.append(f"- Read the SKILL.md for usage instructions: {sandbox_path}/{skill.name}/SKILL.md")
        lines.append("")
    lines.append(
        "You can import and use these skills in your Python code. "
        "Read the SKILL.md file first to understand how to use each skill."
    )
    return "\n".join(lines)
