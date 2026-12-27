import asyncio
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from pydantic import BaseModel

from finsight_rag.utils import resolve_project_path
from finsight_rag.artifacts.artifacts_service import ArtifactsService, ArtifactRef


class SandboxResult(BaseModel):
    ok: bool
    stdout: str = ""
    stderr: str = ""
    output_artifacts: list[ArtifactRef] = []


class LocalSandboxExecutor:
    def __init__(self, artifacts: ArtifactsService, runs_dir: Path | None = None) -> None:
        self.artifacts = artifacts
        self.runs_dir = (runs_dir or Path(resolve_project_path("sandbox_runs"))).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def _run_sync(
        self,
        artifact_id: str,
        code: str,
        input_filename: str = "data.csv",
        timeout_s: int = 15,
        max_output_chars: int = 4000,
    ) -> SandboxResult:
        input_path = self.artifacts.resolve_file(artifact_id, input_filename)
        if not input_path.is_file():
            raise FileNotFoundError(f"Artifact file not found: {artifact_id}/{input_filename}")

        run_dir = (self.runs_dir / str(uuid.uuid4())).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(input_path, run_dir / input_filename)
        script_path = run_dir / "script.py"
        script_path.write_text(code, encoding="utf-8")

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"
        env["PYTHONUTF8"] = "1"

        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=str(run_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(ok=False, stderr=f"Execution timed out after {timeout_s}s.")

        output_artifacts: list[ArtifactRef] = []
        ignored = {input_filename, "script.py"}
        for file_path in run_dir.iterdir():
            if file_path.is_file() and file_path.name not in ignored:
                out_id, out_dir = self.artifacts.create_run_dir()
                shutil.copy2(file_path, out_dir / file_path.name)
                output_artifacts.append(self.artifacts.build_ref(out_id, file_path.name))

        return SandboxResult(
            ok=proc.returncode == 0,
            stdout=(proc.stdout or "")[:max_output_chars],
            stderr=(proc.stderr or "")[:max_output_chars],
            output_artifacts=output_artifacts,
        )

    async def run(self, artifact_id: str, code: str, input_filename: str = "data.csv") -> SandboxResult:
        return await asyncio.to_thread(self._run_sync, artifact_id, code, input_filename)