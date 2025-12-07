from dataclasses import dataclass
from typing import Optional

@dataclass
class ParsedCommand:
    task: str
    image_path: Optional[str] = None

class NLPAAgent:
    def parse(self, user_input: str) -> ParsedCommand:
        text = user_input.strip().lower()

        if text in ["exit", "quit", "q"]:
            return ParsedCommand(task="exit")

        if "help" in text:
            return ParsedCommand(task="help")

        task = "classify"

        possible_tokens = user_input.strip().split()
        image_path = None
        for token in reversed(possible_tokens):
            if any(token.lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".bmp"]):
                image_path = token
                break

        return ParsedCommand(task=task, image_path=image_path)

    @staticmethod
    def help_text() -> str:
        return (
            "Commands:\n"
            "  - classify data/input/my_image.jpg\n"
            "  - help\n"
            "  - exit\n"
        )
