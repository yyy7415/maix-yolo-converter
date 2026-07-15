from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from jinja2 import Template


_VAR_PATTERN = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class RenderedCommand:
    text: str
    argv: list[str] | None = None


def render_template(template: str, variables: Mapping[str, object]) -> str:
    """Render both `{var}` style and simple Jinja `{{ var }}` templates."""
    def repl(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(variables.get(key, match.group(0)))

    rendered = _VAR_PATTERN.sub(repl, template)
    if "{{" in rendered or "{%" in rendered:
        rendered = Template(rendered).render(**variables)
    return rendered


def command_to_argv(command: str) -> list[str]:
    # Windows-friendly shell=False splitting for simple commands. Complex templates
    # with &&, pipes, redirects are intentionally run through the shell by worker.
    return shlex.split(command, posix=False)


def has_shell_operators(command: str) -> bool:
    return any(op in command for op in ["&&", "||", "|", ">", "<", ";"])


def quote_path(path: str | Path) -> str:
    text = str(path)
    if " " in text and not (text.startswith('"') and text.endswith('"')):
        return f'"{text}"'
    return text
