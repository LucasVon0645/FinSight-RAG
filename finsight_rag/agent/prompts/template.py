"""Load reusable prompts from YAML files."""

from pathlib import Path

import yaml


class PromptTemplate:
    """Load ``SYSTEM`` and optional ``EXAMPLES`` from a prompt YAML file."""

    def __init__(self, file_name: str) -> None:
        self.file_name = file_name

        prompts_dir = Path(__file__).resolve().parent
        prompt_path = prompts_dir / file_name
        if prompt_path.suffix.lower() not in {".yaml", ".yml"}:
            prompt_path = prompt_path.with_suffix(".yaml")

        try:
            with prompt_path.open(encoding="utf-8") as file:
                data = yaml.safe_load(file) or {}
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Prompt file not found: {prompt_path}") from exc

        if not isinstance(data, dict):
            raise ValueError(f"Prompt YAML must contain a mapping: {prompt_path}")

        self.system = data.get("SYSTEM", "")
        self.examples = data.get("EXAMPLES", [])

        if not isinstance(self.system, str):
            raise ValueError("SYSTEM must be a string")
        if not isinstance(self.examples, list):
            raise ValueError("EXAMPLES must be a list")

    def __str__(self) -> str:
        """Return the system prompt and examples as text."""
        if not self.examples:
            return self.system

        example_blocks = []
        for example in self.examples:
            if not isinstance(example, dict):
                raise ValueError("Each example must be a mapping with user and assistant fields")
            user = example.get("user", "")
            assistant = example.get("assistant", "")
            example_blocks.append(
                f"<example>\n<user>{user}</user>\n<assistant>{assistant}</assistant>\n</example>"
            )

        return f"{self.system}\n\nEXAMPLES:\n" + "\n\n".join(example_blocks)
