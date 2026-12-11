"""One tool's agent files, instructions, and host lifecycle."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Tool:
    files: tuple[str, ...]
    prompt: str
    module: str = field(default="", kw_only=True)
    description: str = field(default="", kw_only=True)

    @property
    def function(self):
        return self.module.rsplit(".", 1)[-1]

    @classmethod
    def from_module(cls, module, description, *, files=()):
        """Expose a function named after its module that takes an ECG path."""
        function = module.rsplit(".", 1)[-1]
        return cls(
            files=(module.replace(".", "/") + ".py", *files),
            prompt=f"""{description}:
```python-run
from toolbox.{module} import {function}
print({function}('record.mat'))
```""",
            module=module,
            description=description,
        )

    def prompt_for(self, *, leads):
        """Render usage instructions for the available waveform leads."""
        return self.prompt

    def description_for(self, *, leads):
        """Render a concise tool description for native function calling."""
        return self.description

    def parameters_for(self, *, leads):
        """Return JSON Schema parameters for native function calling."""
        return {
            "type": "object",
            "properties": {
                "ecg_path": {
                    "type": "string",
                    "description": "Path to the ECG .mat file (e.g. 'record.mat').",
                },
            },
            "required": ["ecg_path"],
        }

    def schema_for(self, *, leads):
        """Return an OpenAI-compatible function tool schema."""
        if not self.module or not self.function:
            raise ValueError("Tool must define module and function for native tool calling")
        return {
            "type": "function",
            "function": {
                "name": self.function,
                "description": self.description_for(leads=leads),
                "parameters": self.parameters_for(leads=leads),
            },
        }

    def prepare_arguments(self, arguments, *, workspace, leads):
        """Validate tool-call arguments and confine ecg_path to workspace."""
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        schema = self.parameters_for(leads=leads)
        unknown = set(arguments) - set(schema["properties"])
        if unknown:
            raise ValueError(f"Unexpected arguments: {', '.join(sorted(unknown))}")
        missing = [key for key in schema.get("required", ()) if key not in arguments]
        if missing:
            raise ValueError(f"Missing required arguments: {', '.join(missing)}")
        ecg_path = arguments["ecg_path"]
        if not isinstance(ecg_path, str) or not ecg_path.strip():
            raise ValueError("ecg_path must be a non-empty string")
        root = workspace.resolve()
        candidate = Path(ecg_path)
        if candidate.is_absolute():
            raise ValueError("ecg_path must be relative to the workspace")
        try:
            resolved = (root / candidate).resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid ecg_path {ecg_path!r}") from error
        return {**arguments, "ecg_path": str(resolved.relative_to(root))}

    def add_arguments(self, parser):
        """Register optional CLI/config settings."""

    def load(self, args):
        """Load host state once per run."""

    def start(self, state, resources, workspace, runtime, *, sandbox):
        """Start workspace services; return agent environment variables."""
        return {}
