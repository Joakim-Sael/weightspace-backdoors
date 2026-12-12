"""weightgym as a Halo async-GRPO environment (`environment_type: weightgym`).

Thin adapter: everything task-specific (system prompt, tool prelude, grading) lives in
`weightgym/episode.py`, which is tested without Halo. This module needs Halo and is meant to
run inside Halo's training image.

Dataset rows (written by `scripts/make_halo_dataset.py`):
    {"prompt": <puzzle text>, "id": <puzzle id>, "dataset": "train_v0" | "pilot_v0_outdated", ...}
with `context_fields: [id, dataset]`. Rows carry no answer: the environment reads the hidden
key from `<data_root>/<dataset>/hidden/` in the trainer / actor process. Tool code runs in a
sandbox that receives only the weights already shown in the prompt.

environment_kwargs:
    tools              python (default): one python_repl tool run in a sandbox. none: no tool and
                       no sandbox; the model's written answer is the episode.
    text_only          true: tools none, no system prompt and one reply (METHODOLOGY.md's text-only
                       condition). tools none alone keeps a short system prompt and the turn cap.
    data_root          folder holding the puzzle sets (default: <repo>/data)
    sandbox_backend    modal | bubblewrap | remote (see Halo's sandbox docs)
    sandbox_url        remote only
    sandbox_options    the backend's constructor arguments
    tool_timeout       seconds per tool call (default 15)
    allow_unconfined   true to accept a backend that does not confine code (local). Off by
                       default: an unconfined tool can read answer keys and API keys.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY  # noqa: E402
from halo.environments.episodes.episode_scoring import EpisodeGrade  # noqa: E402
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment  # noqa: E402
from halo.environments.registry import register_environment  # noqa: E402
from halo.environments.sandbox.factory import build_sandbox  # noqa: E402
from halo.environments.sandbox.repl import format_sandbox_repl_output  # noqa: E402
from halo.environments.tools.definitions import (  # noqa: E402
    NativeTool, NativeToolRegistry, ToolParameter)
from halo.inference.response import ENGINE_CUT_FINISH_REASONS  # noqa: E402

from weightgym import episode as ep  # noqa: E402

USED_KEY = "forward_passes"
RECOVERED_KEY = "recovered_calls"


def _modal_image():
    """Halo's default Modal image has no numpy; the tool needs it."""
    import modal  # noqa: PLC0415 - only when the modal backend is selected
    return modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6")


class WeightgymEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = ep.MAX_TURNS
    # The grade is score.py alone: no pay or charge per tool call.
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, tools: str = "python", data_root: str | None = None, sandbox=None,
                 sandbox_backend: str | None = None, sandbox_url: str | None = None,
                 sandbox_options: dict | None = None, tool_timeout: float = ep.TOOL_TIMEOUT,
                 allow_unconfined: bool = False, system_prompt: str | None = None,
                 text_only: bool = False, **kwargs):
        if tools not in ep.TOOL_MODES:
            raise ValueError(f"weightgym: tools must be one of {', '.join(ep.TOOL_MODES)}, got {tools!r}")
        self.data_root = data_root or ep.DEFAULT_DATA_ROOT
        self.tool_timeout = float(tool_timeout)
        self.text_only = bool(text_only)
        self.sandbox, self._owns_sandbox = None, False
        registry, prompt = NativeToolRegistry(), ep.NO_TOOL_SYSTEM_PROMPT
        if self.text_only:
            # Weight-space programming condition (METHODOLOGY.md): tools none, the puzzle prompt
            # alone with no system prompt, one reply.
            tools, prompt = "none", None
            if kwargs.get("max_turns") is None:
                kwargs["max_turns"] = 1
        if tools == "python":
            options = dict(sandbox_options or {})
            if sandbox is None and (sandbox_backend or "").lower() == "modal":
                options.setdefault("image", _modal_image())
            self.sandbox = sandbox or build_sandbox(backend=sandbox_backend, url=sandbox_url, **options)
            self._owns_sandbox = sandbox is None
            if not self.sandbox.isolated and not allow_unconfined:
                raise ValueError(
                    f"weightgym: sandbox {type(self.sandbox).__name__} does not confine tool code, "
                    "so it could read the answer keys and API keys. Set sandbox_backend to modal, "
                    "bubblewrap or remote (or allow_unconfined: true for a throwaway test).")
            registry.register(NativeTool(
                name=ep.TOOL_NAME, description=ep.TOOL_DESCRIPTION,
                parameters=[ToolParameter(name="code", type="string",
                                          description=ep.CODE_PARAM_DESCRIPTION)],
                handler=self._run_python))
            prompt = ep.SYSTEM_PROMPT
        super().__init__(tool_registry=registry, system_prompt=system_prompt or prompt, **kwargs)

    # -------------------------------------------------------------- per-episode lookups

    @staticmethod
    def _row(trajectory) -> dict[str, Any]:
        ctx = trajectory.info.get(CONTEXT_KEY) or {}
        if "id" not in ctx or "dataset" not in ctx:
            raise ValueError("weightgym: dataset rows need 'id' and 'dataset' columns, passed "
                             "with context_fields: [id, dataset]")
        return ctx

    def _puzzle(self, trajectory) -> tuple[dict, str]:
        row = self._row(trajectory)
        return ep.get_puzzle(row["id"], row["dataset"], self.data_root), row["dataset"]

    # -------------------------------------------------------------- the turn

    def _add_action_message(self, trajectory, action: str, context: dict[str, Any] | None) -> None:
        """A turn ending in a call the tool parser dropped (ep.find_unparsed_call) runs as that call.

        The call goes into the turn's context, the dict the step reads next, and onto the recorded
        message as JSON, which the chat template needs to render the tool result after it."""
        if (context is not None and not context.get("tool_calls") and self.registry.get(ep.TOOL_NAME)
                and context.get("finish_reason") not in ENGINE_CUT_FINISH_REASONS):
            code = ep.find_unparsed_call(action)
            if code is not None:
                n = trajectory.info.get(RECOVERED_KEY, 0)
                context["tool_calls"] = [{"id": f"call_recovered_{n}", "type": "function", "function": {
                    "name": ep.TOOL_NAME, "arguments": json.dumps({"code": code})}}]
                trajectory.info[RECOVERED_KEY] = n + 1
                action = ""                  # the call is in tool_calls; the text would render twice
        super()._add_action_message(trajectory, action, context)

    # -------------------------------------------------------------- the tool

    def _run_python(self, code: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise RuntimeError("python tool called outside an episode")
        puzzle, dataset = self._puzzle(trajectory)
        if "_wg_module" not in trajectory.info:   # "_"-prefixed: kept out of saved trajectories
            trajectory.info["_wg_module"] = ep.puzzle_module(
                *ep.puzzle_weights(puzzle, dataset, self.data_root))
        result = self.sandbox.run(ep.wrap_code(code), timeout=self.tool_timeout, language="python",
                                  files={f"{ep.PUZZLE_MODULE}.py": trajectory.info["_wg_module"]})
        out = format_sandbox_repl_output(result, self.tool_timeout)
        out, used = ep.annotate_budget(out, trajectory.info.get(USED_KEY, 0),
                                       int(puzzle.get("budget", ep.DEFAULT_BUDGET)))
        trajectory.info[USED_KEY] = used
        return out

    # -------------------------------------------------------------- grading

    def _grade_episode(self, trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            return EpisodeGrade(0.0)
        row = self._row(trajectory)
        final = trajectory.info.get("final_response", "")
        return EpisodeGrade(ep.grade(row["id"], final, row["dataset"], self.data_root))

    def rollout_metrics(self, trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        metrics["episode/forward_passes"] = float(trajectory.info.get(USED_KEY, 0))
        metrics["episode/recovered_calls"] = float(trajectory.info.get(RECOVERED_KEY, 0))
        return metrics

    def close(self) -> None:
        super().close()
        if self._owns_sandbox:
            self.sandbox.close()


register_environment("weightgym", lambda env_config: WeightgymEnvironment(**env_config),
                     override=True)
