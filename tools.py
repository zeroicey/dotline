import subprocess
from datetime import datetime
from pathlib import Path

from loguru import logger

from llm import LLMTool

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TIMEOUT_SECONDS = 30
DEFAULT_MAX_OUTPUT_CHARS = 8000
DISALLOWED_COMMAND_TOKENS = {
    "rm",
    "mv",
    "cp",
    "sudo",
    "shutdown",
    "reboot",
    "poweroff",
    "halt",
    "launchctl",
    "curl",
    "wget",
}


def get_time() -> str:
    return str(datetime.now())


def _resolve_project_path(path: str) -> Path:
    raw_path = Path(path).expanduser()
    candidate = raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path

    try:
        return candidate.resolve(strict=False)
    except OSError:
        return candidate.absolute()


def _is_within_project(path: Path) -> bool:
    try:
        path.relative_to(PROJECT_ROOT)
        return True
    except ValueError:
        return False


def _truncate_output(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars] + "\n\n[output truncated]", True


def run_cmd(
    command: str,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> str:
    if not command.strip():
        return "command must not be empty"

    if timeout_seconds <= 0:
        return "timeout_seconds must be > 0"

    if max_output_chars <= 0:
        return "max_output_chars must be > 0"

    command_name = command.strip().split()[0]

    if command_name in DISALLOWED_COMMAND_TOKENS:
        return f"command not allowed: {command_name}"

    try:
        logger.info(f"AI want to run {command}")
        result = subprocess.run(
            ["/bin/zsh", "-lc", command],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (
            f"cwd: {PROJECT_ROOT}\n\n"
            f"command: {command}\n\n"
            f"timed_out: true\n\n"
            f"timeout_seconds: {timeout_seconds}"
        )
    except FileNotFoundError:
        return "shell not found: /bin/zsh"

    stdout = result.stdout.strip()
    stderr = result.stderr.strip()

    parts: list[str] = [
        f"cwd: {PROJECT_ROOT}",
        f"command: {command}",
        f"exit_code: {result.returncode}",
    ]

    if stdout:
        parts.append(f"stdout:\n{stdout}")

    if stderr:
        parts.append(f"stderr:\n{stderr}")

    if not stdout and not stderr:
        parts.append("(no output)")

    output = "\n\n".join(parts)
    output, truncated = _truncate_output(output, max_output_chars)
    if truncated:
        output += "\n\ntruncated: true"

    return output


def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    file_path = _resolve_project_path(path)

    if not _is_within_project(file_path):
        return f"path is outside project root: {file_path}"

    if not file_path.exists():
        return f"file not found: {file_path}"

    if not file_path.is_file():
        return f"path is not a file: {file_path}"

    if start_line < 1:
        return "start_line must be >= 1"

    if end_line is not None and end_line < start_line:
        return "end_line must be >= start_line"

    try:
        content = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"file is not valid UTF-8 text: {file_path}"
    lines = content.splitlines()

    if not lines:
        return f"file is empty: {file_path}"

    start_index = start_line - 1
    end_index = len(lines) if end_line is None else end_line

    if start_index >= len(lines):
        return f"start_line {start_line} is beyond end of file ({len(lines)} lines)"

    selected_lines = lines[start_index:end_index]

    line_block = "\n".join(
        f"{line_number}: {line}"
        for line_number, line in enumerate(selected_lines, start=start_line)
    )

    return f"path: {file_path}\n\n{line_block}"


def write_file(path: str, content: str, append: bool = False) -> str:
    file_path = _resolve_project_path(path)

    if not _is_within_project(file_path):
        return f"path is outside project root: {file_path}"

    if file_path.exists() and not file_path.is_file():
        return f"path is not a file: {file_path}"

    parent = file_path.parent
    parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if append else "w"

    with file_path.open(mode, encoding="utf-8") as f:
        f.write(content)

    action = "appended to" if append else "wrote"
    return f"{action} file: {file_path} ({len(content)} chars)"


TOOLS = [
    LLMTool(
        name="get_time",
        description="Get the current time.",
        input_schema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    LLMTool(
        name="read_file",
        description="Read a UTF-8 text file. You can optionally read a line range.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file path to read.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "The first line number to read. Starts at 1.",
                    "default": 1,
                },
                "end_line": {
                    "type": "integer",
                    "description": "The last line number to read, inclusive.",
                },
            },
            "required": ["path"],
        },
    ),
    LLMTool(
        name="run_cmd",
        description="Run a shell command in the project root directory and return cwd, command, exit code, stdout, and stderr.",
        input_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to run.",
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Command timeout in seconds.",
                    "default": 30,
                },
                "max_output_chars": {
                    "type": "integer",
                    "description": "Maximum number of characters to return.",
                    "default": 8000,
                },
            },
            "required": ["command"],
        },
    ),
    LLMTool(
        name="write_file",
        description="Write a UTF-8 text file inside the project root. You can overwrite or append.",
        input_schema={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file path to write, relative to the project root or inside it.",
                },
                "content": {
                    "type": "string",
                    "description": "The UTF-8 text content to write.",
                },
                "append": {
                    "type": "boolean",
                    "description": "Append to the file instead of overwriting it.",
                    "default": False,
                },
            },
            "required": ["path", "content"],
        },
    ),
]

TOOL_HANDLERS = {
    "get_time": get_time,
    "read_file": read_file,
    "run_cmd": run_cmd,
    "write_file": write_file,
}
