import json
from datetime import datetime
from pathlib import Path

class AutomationManager:
    """
    Logs classification results to ../data/output/results.jsonl
    """

    def __init__(self, output_dir: str = "../data/output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.output_dir / "results.jsonl"

    def log_result(self, image_path: str, label: str, confidence: float):
        record = {
            "timestamp": datetime.utcnow().isoformat(),
            "image_path": image_path,
            "label": label,
            "confidence": confidence,
        }
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(f"[LOG] Saved result to {self.log_file}")
