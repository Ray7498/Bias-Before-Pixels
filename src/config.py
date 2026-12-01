import os
import yaml


class Config:
    def __init__(self, config_path: str = "config.yaml"):
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path!r}")
        with open(config_path, "r") as f:
            self._raw = yaml.safe_load(f)
        self.data = self._raw.get("data", {})
        self.model = self._raw.get("model", {})
        self.lora = self._raw.get("lora", {})
        self.training = self._raw.get("training", {})
