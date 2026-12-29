from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic.assets.registry import AssetRegistry
from agentic.runtime.registry import ToolRegistry
from agentic.tools.comfyui.client import ComfyPromptTiming, get_object_info_for_nodes
from agentic.tools.comfyui.process import comfy_endpoint
from agentic.tools.comfyui.adapter import ComfyAdapter




@dataclass(slots=True)
class NodeBinding:
    kind: str
    node_type: str | None = None
    node_index: int = 0
    title: str | None = None
    alias: str | None = None
    input_key: str = "value"


@dataclass(slots=True)
class ComfyWorkflowSpec:
    name: str
    workflow_name: str
    output_folder: str
    file_prefix: str
    count_payload_key: str = "image_count"
    prompt_binding: NodeBinding | None = None
    negative_prompt_binding: NodeBinding | None = None
    width_binding: NodeBinding | None = None
    height_binding: NodeBinding | None = None
    steps_binding: NodeBinding | None = None
    image_binding: NodeBinding | None = None
    denoise_binding: NodeBinding | None = None
    default_payload: dict[str, Any] = field(default_factory=dict)
    timeout_seconds: int | None = None
    required_node_types: tuple[str, ...] = ()


class ComfyWorkflowToolset:
    DEFAULT_IMAGE_WORKFLOWS = ("krea2_turbo",)
    DEFAULT_REFINE_WORKFLOWS = ("flux3_image_klein_img2img",)

    def __init__(self, asset_registry: AssetRegistry, output_root: Path, comfy_host: str | None = None, comfy_port: int | None = None) -> None:
        self.asset_registry = asset_registry
        self.output_root = output_root
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.comfy_host, self.comfy_port = comfy_endpoint(comfy_host, comfy_port)
        self.restart_wait_seconds = 180.0
        self.adapter = ComfyAdapter()
        self.specs = self._build_specs()

    def _preferred_workflow_name(self, *workflow_names: str) -> str:
        for workflow_name in workflow_names:
            try:
                self.asset_registry.get_manifest(workflow_name)
                return workflow_name
            except KeyError:
                continue
        requested = ", ".join(workflow_names)
        raise KeyError(f"None of the preferred workflows are available (configs/workflow): {requested}")

    def register_tools(self, tool_registry: ToolRegistry) -> None:
        for spec_name in self.specs:
            tool_registry.register(
                spec_name,
                self._build_handler(spec_name),
                f"Execute ComfyUI workflow '{spec_name}'",
            )
        tool_registry.register("comfy.render_image", self._build_handler("comfy.workflow.text_to_image"), "Render a real image through ComfyUI")
        tool_registry.register("comfy.render_image_to_image", self._build_handler("comfy.workflow.image_to_image"), "Render a real image-to-image workflow through ComfyUI")

    def _build_handler(self, spec_name: str):
        def handler(payload: dict[str, object]) -> dict[str, object]:
            return self.execute(spec_name, payload)

        return handler

    def execute(self, spec_name: str, payload: dict[str, object]) -> dict[str, object]:
        execution_started = time.perf_counter()
        execution_timings: dict[str, Any] = {"candidate_runs": []}
        spec = self.specs[spec_name]
        merged_payload: dict[str, Any] = {**spec.default_payload, **payload}
        requested_workflow_name = str(merged_payload.get("workflow_name") or spec.workflow_name)
        phase_started = time.perf_counter()
        manifest = self.asset_registry.get_manifest(requested_workflow_name)
        workflow_path = self.asset_registry.materialize_workflow(manifest)
        workflow = self.adapter.load_workflow(workflow_path)
        run_dir = Path(str(merged_payload["run_dir"]))
        execution_timings["workflow_load_seconds"] = time.perf_counter() - phase_started

        phase_started = time.perf_counter()
        self._check_server()
        execution_timings["server_check_seconds"] = time.perf_counter() - phase_started

        phase_started = time.perf_counter()
        try:
            generator_kwargs: dict[str, Any] = {"host": self.comfy_host, "port": self.comfy_port}
            if spec.timeout_seconds is not None:
                generator_kwargs["timeout"] = spec.timeout_seconds
            generator = self.adapter.build_generator(**generator_kwargs)
        except Exception as exc:
            raise RuntimeError(self._connection_error_message()) from exc
        execution_timings["generator_setup_seconds"] = time.perf_counter() - phase_started
        phase_started = time.perf_counter()
        self._check_required_node_types(generator, spec)
        execution_timings["node_preflight_seconds"] = time.perf_counter() - phase_started
        runtime_workflow = workflow
        model_overrides = self._resolve_model_overrides(spec, merged_payload)
        if model_overrides:
            runtime_workflow = self._apply_model_overrides(
                runtime_workflow, model_overrides
            )
            merged_payload["model_overrides"] = model_overrides
        output_dir = run_dir / spec.output_folder
        output_dir.mkdir(parents=True, exist_ok=True)
        render_count = max(1, int(merged_payload.get(spec.count_payload_key, 1)))
        base_seed = merged_payload.get("seed")
        if base_seed is None:
            base_seed = random.randint(1, 999999999)
        base_seed = int(base_seed)
        try:
            saved_files, render_attempts, memory_retry_count = self._generate_candidates(
                spec=spec,
                merged_payload=merged_payload,
                generator=generator,
                workflow_path=workflow_path,
                runtime_workflow=runtime_workflow,
                output_dir=output_dir,
                render_count=render_count,
                base_seed=base_seed,
                execution_timings=execution_timings,
            )
        except Exception as exc:
            raise RuntimeError(f"ComfyUI generation failed for {spec_name}: {exc}") from exc

        summary_path = run_dir / f"{spec.file_prefix}_summary.json"
        execution_timings["generation_pipeline_seconds"] = (
            time.perf_counter() - execution_started
        )
        summary = {
            "tool_name": spec_name,
            "workflow_name": manifest.name,
            "requested_workflow_name": requested_workflow_name,
            "workflow_path": str(workflow_path),
            "saved_files": saved_files,
            "render_attempts": render_attempts,
            "payload": self._serialize_payload(merged_payload),
            "memory_retry_count": memory_retry_count,
            "execution_timings": execution_timings,
            "comfy_host": self.comfy_host or "127.0.0.1",
            "comfy_port": self.comfy_port or 8188,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        result: dict[str, object] = {
            "run_dir": str(run_dir),
            "saved_files": saved_files,
            "summary_path": str(summary_path),
            "workflow_name": manifest.name,
            "memory_retry_count": memory_retry_count,
            "execution_timings": execution_timings,
        }
        if not saved_files:
            fallback = merged_payload.get("image_path") or merged_payload.get("input_image_path")
            if fallback:
                result["image_path"] = str(fallback)
        return result

    def _generate_candidates(
        self,
        *,
        spec: ComfyWorkflowSpec,
        merged_payload: dict[str, Any],
        generator: Any,
        workflow_path: Path,
        runtime_workflow: dict[str, Any],
        output_dir: Path,
        render_count: int,
        base_seed: int | None,
        execution_timings: dict[str, Any],
    ) -> tuple[list[str], list[dict[str, Any]], int]:
        image_path = merged_payload.get("image_path") or merged_payload.get("input_image_path")
        phase_started = time.perf_counter()
        uploaded_image_filename = (
            generator.upload_image(str(image_path)).comfy_path
            if spec.image_binding and image_path
            else None
        )
        if merged_payload.get("cast_image_path"):
            portrait = generator.upload_image(str(merged_payload["cast_image_path"])).comfy_path
            runtime_workflow = self._with_cast_portrait(runtime_workflow, portrait)
        execution_timings["input_upload_seconds"] = time.perf_counter() - phase_started
        saved_files: list[str] = []
        render_attempts: list[dict[str, Any]] = []
        memory_retry_count = 0
        for run_index in range(render_count):
            iteration_payload = dict(merged_payload)
            iteration_payload["seed"] = (base_seed + run_index) % (2**64)
            phase_started = time.perf_counter()
            updates = self._build_updates(
                spec,
                workflow_path,
                iteration_payload,
                image_filename=uploaded_image_filename,
                workflow=runtime_workflow,
            )
            update_build_seconds = time.perf_counter() - phase_started
            run_suffix = (
                spec.file_prefix
                if render_count == 1
                else f"{spec.file_prefix}_{run_index + 1:02d}"
            )
            comfy_runs: list[ComfyPromptTiming] = []
            generate_kwargs = {
                "workflow_path": str(workflow_path),
                "updates": updates,
                "output_dir": str(output_dir),
                "file_prefix": run_suffix,
                "timing_sink": comfy_runs,
                "workflow": runtime_workflow,
            }
            try:
                rendered_files = generator.generate(**generate_kwargs)
            except Exception as exc:
                # Retry the same recipe once in a fresh ComfyUI process on memory pressure.
                if not self._is_memory_error(exc):
                    raise
                try:
                    generator.restart()
                except Exception as restart_error:
                    raise RuntimeError(f"{exc}; ComfyUI could not restart for a retry: {restart_error}") from restart_error
                memory_retry_count += 1
                rendered_files = generator.generate(**generate_kwargs)
            saved_files.extend(rendered_files)
            candidate_timing = {
                "candidate_index": run_index + 1,
                "update_build_seconds": update_build_seconds,
                "comfy_runs": comfy_runs,
            }
            execution_timings["candidate_runs"].append(candidate_timing)
            render_attempts.append(
                {
                    "candidate_index": run_index + 1,
                    "seed": iteration_payload.get("seed"),
                    "saved_files": list(rendered_files),
                    "timings": candidate_timing,
                }
            )
        return saved_files, render_attempts, memory_retry_count

    @staticmethod
    def _with_cast_portrait(workflow: dict[str, Any], portrait: str) -> dict[str, Any]:
        """Let an edit see a second picture, the character on its own, behind the picture it edits."""
        graph = deepcopy(workflow)
        nodes = {node["class_type"]: node["inputs"] for node in graph.values()}
        sampler = nodes["KSampler"]
        graph["cast_image"] = {"class_type": "LoadImage", "inputs": {"image": portrait}, "_meta": {"title": "Load cast portrait"}}
        graph["cast_latent"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["cast_image", 0], "vae": nodes["VAEEncode"]["vae"]},
            "_meta": {"title": "Encode cast portrait"},
        }
        for side in ("positive", "negative"):
            graph[f"cast_{side}"] = {
                "class_type": "ReferenceLatent",
                "inputs": {"conditioning": sampler[side], "latent": ["cast_latent", 0]},
                "_meta": {"title": f"Cast reference {side}"},
            }
            sampler[side] = [f"cast_{side}", 0]
        return graph

    @staticmethod
    def _is_memory_error(error: BaseException) -> bool:
        message = str(error).lower()
        return "out of memory" in message or "cuda out of memory" in message or "allocation on device" in message

    def _build_updates(
        self,
        spec: ComfyWorkflowSpec,
        workflow_path: Path,
        payload: dict[str, Any],
        *,
        image_filename: str | None,
        workflow: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        updates: list[dict[str, Any]] = []
        graph = workflow or self.adapter.load_workflow(workflow_path)

        if spec.prompt_binding and payload.get("prompt"):
            updates.append(self._required_update(spec, spec.prompt_binding, payload["prompt"], str(workflow_path), graph))
        if spec.negative_prompt_binding and "negative_prompt" in payload:
            updates.append(self._binding_update(spec.negative_prompt_binding, payload["negative_prompt"], str(workflow_path)))
        if spec.width_binding and payload.get("width") is not None:
            updates.append(self._binding_update(spec.width_binding, int(payload["width"]), str(workflow_path)))
        if spec.height_binding and payload.get("height") is not None:
            updates.append(self._binding_update(spec.height_binding, int(payload["height"]), str(workflow_path)))
        if spec.steps_binding and payload.get("steps") is not None:
            updates.append(self._binding_update(spec.steps_binding, int(payload["steps"]), str(workflow_path)))
        if spec.denoise_binding and payload.get("denoise") is not None:
            updates.append(self._binding_update(spec.denoise_binding, float(payload["denoise"]), str(workflow_path)))

        image_path = payload.get("image_path") or payload.get("input_image_path")
        image_binding = spec.image_binding
        if image_binding and image_path:
            if not image_filename:
                raise ValueError("ComfyUI image input must be uploaded before candidate rendering")
            updates.append(self._required_update(spec, image_binding, image_filename, str(workflow_path), graph))

        seed = payload.get("seed")
        if seed is None:
            seed = random.randint(1, 999999999)

        return self.adapter.generate_updates(
            workflow=graph,
            updates_config=updates,
            description=None,
            seed=seed,
            workflow_path=str(workflow_path),
        )


    @staticmethod
    def _resolve_model_overrides(spec: ComfyWorkflowSpec, payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
        raw_overrides = payload.get("model_overrides")
        overrides: dict[str, dict[str, Any]] = {}
        if isinstance(raw_overrides, dict):
            overrides.update(
                {
                    str(node_id): dict(value)
                    for node_id, value in raw_overrides.items()
                    if isinstance(value, dict)
                }
            )
        return overrides

    @staticmethod
    def _apply_model_overrides(
        workflow: dict[str, Any],
        overrides: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Apply model loader class/input overrides to a runtime-only graph."""

        runtime = json.loads(json.dumps(workflow))
        for node_id, override in overrides.items():
            node = runtime.get(str(node_id))
            if not isinstance(node, dict):
                raise ValueError(f"Model override references unknown workflow node {node_id!r}")
            if override.get("class_type"):
                node["class_type"] = str(override["class_type"])
            inputs = override.get("inputs")
            if inputs is not None and not isinstance(inputs, dict):
                raise ValueError(f"Model override inputs for node {node_id!r} must be an object")
            if isinstance(inputs, dict):
                if bool(override.get("replace_inputs")):
                    node["inputs"] = dict(inputs)
                else:
                    node.setdefault("inputs", {}).update(inputs)
        return runtime





    @staticmethod
    def _check_required_node_types(generator: Any, spec: ComfyWorkflowSpec) -> None:
        if not spec.required_node_types:
            return
        node_info = get_object_info_for_nodes(
            generator,
            spec.required_node_types,
            tolerate_errors=True,
        )
        missing = [
            node_type
            for node_type in spec.required_node_types
            if not node_info.get(node_type)
        ]
        if missing:
            raise RuntimeError(
                "ComfyUI is missing required node type(s): "
                + ", ".join(missing)
                + ". Install the custom nodes required by the selected workflow before rendering."
            )

    def _required_update(
        self,
        spec: ComfyWorkflowSpec,
        binding: NodeBinding,
        value: Any,
        workflow_path: str,
        workflow: dict[str, Any],
    ) -> dict[str, Any]:
        """Build an update the run cannot do without: the prompt or the input image.

        Size, steps and negative prompt stay optional, since some workflows (Krea2
        has no negative prompt) legitimately lack them. A prompt or image that
        reaches no node would instead render something unrelated to the request.
        """
        update = self._binding_update(binding, value, workflow_path)
        if "node_id" in update:
            applied = str(update["node_id"]) in workflow
        else:
            applied = bool(
                self.adapter.generate_updates(
                    workflow=workflow,
                    updates_config=[update],
                    description=None,
                    seed=None,
                    workflow_path=workflow_path,
                )
            )
        if not applied:
            raise ValueError(
                f"Workflow '{spec.workflow_name}' has no node that accepts the "
                f"{binding.kind} input; refusing to render without it."
            )
        return update

    def _binding_update(self, binding: NodeBinding, value: Any, workflow_path: str) -> dict[str, Any]:
        if binding.alias:
            node_id = self.adapter.resolve_alias(workflow_path, binding.alias)
            if node_id:
                return {
                    "node_id": node_id,
                    "inputs": {binding.input_key: value},
                }

        update: dict[str, Any] = {
            "node_type": binding.node_type,
            "node_index": binding.node_index,
            "inputs": {binding.input_key: value},
        }
        if binding.title:
            update["filter"] = {"title": binding.title}
        return update

    def _build_specs(self) -> dict[str, ComfyWorkflowSpec]:
        image_workflow = self._preferred_workflow_name(*self.DEFAULT_IMAGE_WORKFLOWS)
        refine_workflow = self._preferred_workflow_name(*self.DEFAULT_REFINE_WORKFLOWS)
        return {
            "comfy.workflow.text_to_image": ComfyWorkflowSpec(
                name="comfy.workflow.text_to_image",
                workflow_name=image_workflow,
                output_folder="images",
                file_prefix="agentic_image",
                count_payload_key="image_count",
                prompt_binding=NodeBinding(kind="prompt", node_type="PrimitiveString", title="positive"),
                negative_prompt_binding=NodeBinding(kind="negative_prompt", node_type="PrimitiveString", title="negative"),
                width_binding=NodeBinding(kind="width", node_type="PrimitiveInt", title="width"),
                height_binding=NodeBinding(kind="height", node_type="PrimitiveInt", title="height"),
                steps_binding=NodeBinding(kind="steps", node_type="KSampler", input_key="steps"),
            ),
            "comfy.workflow.image_to_image": ComfyWorkflowSpec(
                name="comfy.workflow.image_to_image",
                workflow_name=refine_workflow,
                output_folder="img2img",
                file_prefix="agentic_img2img",
                count_payload_key="image_count",
                prompt_binding=NodeBinding(kind="prompt", node_type="PrimitiveString", title="positive"),
                negative_prompt_binding=NodeBinding(kind="negative_prompt", node_type="PrimitiveString", title="negative"),
                image_binding=NodeBinding(kind="image", node_type="LoadImage", title="Load reference image", input_key="image"),
                steps_binding=NodeBinding(kind="steps", node_type="KSampler", input_key="steps"),
                denoise_binding=NodeBinding(kind="denoise", node_type="KSampler", input_key="denoise"),
            ),
        }

    def _check_server(self) -> None:
        url = f"http://{self.comfy_host}:{self.comfy_port}/system_stats"
        # ComfyUI is shared: it may be down only because someone else is restarting it.
        deadline = time.monotonic() + self.restart_wait_seconds
        while True:
            try:
                with urllib.request.urlopen(url, timeout=5):
                    return
            except urllib.error.HTTPError as exc:  # something answered, so waiting cannot help
                raise RuntimeError(self._connection_error_message()) from exc
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(self._connection_error_message()) from exc
                time.sleep(0.5)

    def _connection_error_message(self) -> str:
        return (
            f"ComfyUI is not reachable at {self.comfy_host}:{self.comfy_port}. "
            "Start ComfyUI first, or pass --comfy-host/--comfy-port to agentic."
        )

    @staticmethod
    def _serialize_payload(payload: dict[str, Any]) -> dict[str, Any]:
        serialized: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, Path):
                serialized[key] = str(value)
            else:
                serialized[key] = value
        return serialized


def register_comfy_workflow_tools(
    tool_registry: ToolRegistry,
    asset_registry: AssetRegistry,
    output_root: Path,
    comfy_host: str | None = None,
    comfy_port: int | None = None,
) -> None:
    toolset = ComfyWorkflowToolset(
        asset_registry=asset_registry,
        output_root=output_root,
        comfy_host=comfy_host,
        comfy_port=comfy_port,
    )
    toolset.register_tools(tool_registry)
