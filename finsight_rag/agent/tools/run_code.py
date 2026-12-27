import json
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from finsight_rag.sandbox.local_sandbox import LocalSandboxExecutor


class RunCodeInput(BaseModel):
    artifact_id: str = Field(
        description="UUID of the CSV artifact returned by the MCP export tool."
    )
    code: str = Field(
        description=(
            "Python code using pandas/seaborn. Read input from 'data.csv'. "
            "Print final metrics to stdout. Save charts/tables as files in the "
            "current directory (e.g., 'chart.png', 'summary.csv')."
        )
    )
    input_filename: str = Field(
        default="data.csv",
        description="Input filename inside the artifact directory (default: 'data.csv').",
    )


def build_run_code_tool(sandbox: LocalSandboxExecutor) -> BaseTool:
    """
    Wrapper for running Python code in a sandboxed environment against a CSV artifact.
    Returns a StructuredTool that can be used in the agent's toolset.
    """
    async def _arun(
        artifact_id: str,
        code: str,
        input_filename: str = "data.csv",
    ) -> str:
        try:
            result = await sandbox.run(
                artifact_id=artifact_id,
                code=code,
                input_filename=input_filename,
            )
            payload = result.model_dump()
        except Exception as exc:
            payload = {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "output_artifacts": [],
            }
        return json.dumps(payload, ensure_ascii=False)

    return StructuredTool.from_function(
        coroutine=_arun,
        name="run_code",
        description=(
            "Run Python analysis code (pandas/seaborn) in an isolated sandbox "
            "against a CSV artifact produced by MCP export tools."
        ),
        args_schema=RunCodeInput,
    )