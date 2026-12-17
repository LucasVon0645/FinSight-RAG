import os
import aiosqlite
from pathlib import Path
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from finsight_rag.utils import resolve_project_path

# Default path outside source code (under data/), overridable via environment variable.
# This makes it easy to run locally, in tests, or inside a container with a mounted volume.
DEFAULT_CHECKPOINT_DB_PATH = Path(resolve_project_path("data/agent/checkpoints/finsight_checkpoints.sqlite"))
CHECKPOINT_DB_ENV_VAR = "FINSIGHT_CHECKPOINT_DB"


def resolve_checkpoint_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the final SQLite file path used to persist graph checkpoints."""
    if db_path is not None:
        return Path(db_path)

    env_path = os.getenv(CHECKPOINT_DB_ENV_VAR)
    if env_path and env_path.strip():
        return Path(env_path.strip())

    return DEFAULT_CHECKPOINT_DB_PATH



async def create_sqlite_checkpointer(db_path: str | Path | None = None) -> AsyncSqliteSaver:
    """
    Create and return a SQLite checkpointer ready to compile a StateGraph.

    How it works:
    1. Ensures the parent directory for the .sqlite file exists.
    2. Opens a SQLite connection asynchronously using aiosqlite.
    3. Returns a SqliteSaver that persists state snapshots per `thread_id`.
    """
    resolved_path = resolve_checkpoint_db_path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    conn = await aiosqlite.connect(str(resolved_path))
    return AsyncSqliteSaver(conn)


async def close_checkpointer(checkpointer: AsyncSqliteSaver | None) -> None:
    """Safely close the underlying SQLite connection on application shutdown."""
    if checkpointer is None:
        return

    conn = getattr(checkpointer, "conn", None)
    if conn is not None:
        await conn.close()