"""Regression checks for repository paths and configuration entry points."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from reflective_mas_rec.paths import (
    DATASETS,
    REPO_ROOT,
    get_dataset_paths,
    render_configs,
    resolve_dataset_path,
)


class PathTests(unittest.TestCase):
    def test_dataset_paths_resolve_from_repository_root(self):
        self.assertEqual(REPO_ROOT, Path(__file__).resolve().parents[1])
        for key, (data_dir, recbole_name, memory_mode) in DATASETS.items():
            with self.subTest(dataset=key):
                paths = get_dataset_paths(key)
                self.assertEqual(paths["RECBOLE_NAME"], recbole_name)
                self.assertEqual(paths["RECALL_MEMORY"], memory_mode)
                self.assertEqual(
                    resolve_dataset_path(key, "ITEMS_PARQUET"),
                    REPO_ROOT / data_dir / "items.parquet",
                )
                self.assertTrue(
                    resolve_dataset_path(key, "ITEMS_PARQUET").is_absolute()
                )
        with self.assertRaises(KeyError):
            get_dataset_paths("unknown")

    def test_configs_render_into_relocated_output_directory(self):
        with tempfile.TemporaryDirectory(prefix="agentcr configs ") as tmp:
            with patch.dict(os.environ, {"AGENTR_OUT_ROOT": tmp}):
                for key in DATASETS:
                    written = render_configs(key, "/models/Qwen3-8B", "mock")
                    self.assertEqual(len(written), 3)
                    for filename in written:
                        path = Path(filename)
                        self.assertEqual(path.parent, Path(tmp) / key / "configs")
                        text = path.read_text()
                        self.assertNotIn("{{", text)
                        config = yaml.safe_load(text)
                        self.assertEqual(config["llm"]["provider"], "mock")
                        self.assertEqual(
                            config["llm"]["model_path"], "/models/Qwen3-8B"
                        )

    def test_shell_exports_preserve_output_paths_with_spaces(self):
        with tempfile.TemporaryDirectory(prefix="agentcr shell ") as tmp:
            env = {**os.environ, "AGENTR_OUT_ROOT": tmp}
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "reflective_mas_rec.scripts.prepare_config",
                    "cd",
                    "--shell",
                ],
                cwd=REPO_ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            # Evaluate the actual CLI exports in Bash, as the pipeline drivers do.
            script = (
                result.stdout
                + '\n"$1" -c \'import json, os; print(json.dumps({k: os.environ[k] for k in ("DS", "OUT", "CFG_DIR")}))\''
            )
            shell = subprocess.run(
                ["bash", "-c", script, "bash", sys.executable],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(
                json.loads(shell.stdout),
                {"DS": "cd", "OUT": f"{tmp}/cd", "CFG_DIR": f"{tmp}/cd/configs"},
            )


if __name__ == "__main__":
    unittest.main()
