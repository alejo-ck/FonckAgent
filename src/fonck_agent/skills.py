import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

_SKILL_FILE = "SKILL.md"
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


class SkillError(RuntimeError):
    pass


class SkillNotFoundError(SkillError):
    pass


class Skill(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    path: Path
    directory: Path
    body: str


class SkillRegistry:
    def __init__(self, roots: Sequence[Path]) -> None:
        self.roots = tuple(Path(root).expanduser().resolve() for root in roots)

    def list_skills(self) -> list[Skill]:
        discovered: dict[str, Skill] = {}
        for root in self.roots:
            for skill_dir in _skill_directories(root):
                try:
                    skill = _load_skill(skill_dir)
                except SkillError:
                    continue
                if skill is not None:
                    discovered[skill.name] = skill
        return [discovered[name] for name in sorted(discovered)]

    def get(self, name: str) -> Skill:
        if not _valid_name(name):
            raise SkillError(f"Invalid skill name: {name}")
        for root in reversed(self.roots):
            skill_dir = root / name
            if not skill_dir.is_dir():
                continue
            skill = _load_skill(skill_dir)
            if skill is not None:
                return skill
            raise SkillNotFoundError(f"Skill file not found: {skill_dir / _SKILL_FILE}")
        raise SkillNotFoundError(f"Skill not found: {name}")


def _skill_directories(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return []
    return [
        entry
        for entry in entries
        if entry.is_dir() and _valid_name(entry.name)
    ]


def _valid_name(name: str) -> bool:
    return name not in {".", ".."} and bool(_NAME_PATTERN.match(name))


def _load_skill(skill_dir: Path) -> Skill | None:
    skill_file = skill_dir / _SKILL_FILE
    if not skill_file.is_file():
        return None
    try:
        text = skill_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SkillError(f"Cannot read skill file: {skill_file}") from exc
    front_matter, body = _parse_front_matter(text)
    name = front_matter.get("name") or skill_dir.name
    if not _valid_name(name):
        raise SkillError(f"Invalid skill name: {name}")
    description = front_matter.get("description") or next(
        (line.strip() for line in body.splitlines() if line.strip()), ""
    )
    return Skill(
        name=name,
        description=description,
        path=skill_file.resolve(),
        directory=skill_dir.resolve(),
        body=body,
    )


def _parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            header = _parse_header_lines(lines[1:index])
            body = "\n".join(lines[index + 1 :]).lstrip("\n")
            return header, body
    return {}, text


def _parse_header_lines(lines: list[str]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in lines:
        if not line.strip() or line[0].isspace() or line.lstrip().startswith("#"):
            continue
        key, separator, raw_value = line.partition(":")
        key = key.strip()
        if not separator or key not in {"name", "description"}:
            continue
        raw = raw_value.strip()
        quoted = len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {'"', "'"}
        values[key] = raw[1:-1] if quoted else raw
    return values
