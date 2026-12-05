"""Resolve workflow nodes and turn a render request into node input updates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from agentic.tools.comfyui.client import AgenticComfyCommunicator


class AgenticNodeManager:
    BUILTIN_STRATEGIES = {
        "text": {
            "priority": [
                {"node_type": "PrimitiveString", "input_key": "value", "filter_key": "is_negative"},
                {"node_type": "CLIPTextEncode", "input_key": "text", "filter_key": "is_negative"},
            ]
        },
        "sampler": {
            "priority": [
                {"node_type": "RandomNoise", "input_key": "noise_seed"},
                {"node_type": "KSamplerAdvanced", "input_key": "noise_seed"},
                {"node_type": "KSampler", "input_key": "seed"},
                {"node_type": "MMAudioSampler", "input_key": "seed"},
            ]
        },
    }

    @staticmethod
    def load_workflow_config() -> dict[str, Any]:
        config_path = Path("configs/workflow/workflow_config.yaml")
        if not config_path.exists():
            return {}
        try:
            content = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            return dict(content.get("workflows", {}))
        except Exception:
            return {}

    @classmethod
    def match_workflow_config(cls, workflow_path: str) -> dict[str, Any] | None:
        normalized = workflow_path.replace("\\", "/")
        configs = cls.load_workflow_config()
        if normalized in configs:
            return configs[normalized]
        for key, value in configs.items():
            if normalized.endswith(key) or Path(normalized).name == key:
                return value
        return None

    @classmethod
    def resolve_alias(cls, workflow_path: str, alias_name: str) -> str | None:
        config = cls.match_workflow_config(workflow_path)
        if not config:
            return None
        aliases = config.get("node_aliases", {})
        return str(aliases.get(alias_name)) if alias_name in aliases else None

    @staticmethod
    def get_node_indices(workflow: dict[str, Any], node_type: str, **filters: Any) -> list[int]:
        matching = AgenticComfyCommunicator.identify_all_nodes(workflow).get(node_type, [])
        if filters:
            filtered = []
            for node in matching:
                metadata = node.get("metadata", {})
                if all(
                    (str(value).lower() in str(metadata.get("title_lower", "")) if key == "title" else metadata.get(key) == value)
                    for key, value in filters.items()
                ):
                    filtered.append(node)
            matching = filtered
        return list(range(len(matching)))

    @staticmethod
    def create_node_update(node_type: str, node_index: int, inputs: dict[str, Any], **additional_params: Any) -> dict[str, Any]:
        return {"type": node_type, "node_index": node_index, "inputs": inputs, **additional_params}

    @classmethod
    def generate_updates(
        cls,
        workflow: dict[str, Any],
        updates_config: list[dict[str, Any]] | None = None,
        description: str | None = None,
        seed: int | None = None,
        use_noise_seed: bool = False,
        exclude_sampler_indices: list[int] | None = None,
        workflow_path: str | None = None,
        **additional_params: Any,
    ) -> list[dict[str, Any]]:
        del workflow_path
        updates: list[dict[str, Any]] = []
        if updates_config:
            updates.extend(cls._generate_custom_updates(workflow, updates_config))
        has_text_update = any(u.get("node_type") in {"PrimitiveString", "CLIPTextEncode"} for u in (updates_config or []))
        if description is not None and not has_text_update:
            updates.extend(cls._generate_builtin_text_updates(workflow, description, **additional_params))
        if seed is not None:
            updates.extend(
                cls._generate_builtin_sampler_updates(
                    workflow,
                    seed,
                    use_noise_seed=use_noise_seed,
                    exclude_indices=exclude_sampler_indices or [],
                )
            )
        return updates

    @classmethod
    def _generate_custom_updates(
        cls, workflow: dict[str, Any], updates_config: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for config in updates_config:
            if "node_id" in config:
                results.append({"type": "direct_update", "node_id": config["node_id"], "inputs": dict(config.get("inputs", {}))})
                continue
            node_type = str(config.get("node_type", ""))
            node_index = int(config.get("node_index", 0))
            inputs = dict(config.get("inputs", {}))
            filters = dict(config.get("filter", {}))
            indices = cls.get_node_indices(workflow, node_type, **filters)
            if not indices and node_type == "PrimitiveString" and "value" in inputs:
                # Fallback: workflow uses CLIPTextEncode directly instead of PrimitiveString
                # (e.g. Krea2 workflows). Reuse the same title/is_negative filters so
                # positive and negative nodes are matched correctly.
                fallback_indices = cls.get_node_indices(workflow, "CLIPTextEncode", **filters)
                if fallback_indices:
                    clip_index = min(node_index, len(fallback_indices) - 1)
                    results.append(cls.create_node_update("CLIPTextEncode", fallback_indices[clip_index], {"text": inputs["value"]}, **filters))
                continue
            if indices and node_index < len(indices):
                results.append(cls.create_node_update(node_type, indices[node_index], inputs, **filters))
            elif indices:
                for index in indices:
                    results.append(cls.create_node_update(node_type, index, inputs, **filters))
        return results

    @classmethod
    def _generate_builtin_text_updates(
        cls,
        workflow: dict[str, Any],
        description: str,
        **additional_params: Any,
    ) -> list[dict[str, Any]]:
        filter_value = additional_params.get("is_negative", False)
        for priority in cls.BUILTIN_STRATEGIES["text"]["priority"]:
            node_type = priority["node_type"]
            input_key = priority["input_key"]
            filter_key = priority["filter_key"]
            indices = cls.get_node_indices(workflow, node_type, **{filter_key: filter_value})
            if indices:
                return [
                    cls.create_node_update(node_type, index, {input_key: description}, **{filter_key: filter_value})
                    for index in indices
                ]
        return []

    @classmethod
    def _generate_builtin_sampler_updates(
        cls,
        workflow: dict[str, Any],
        seed: int,
        use_noise_seed: bool = False,
        exclude_indices: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        exclude = set(exclude_indices or [])
        priorities = list(cls.BUILTIN_STRATEGIES["sampler"]["priority"])
        if use_noise_seed:
            priorities.sort(key=lambda item: 0 if item["input_key"] == "noise_seed" else 1)
        updates: list[dict[str, Any]] = []
        for priority in priorities:
            node_type = priority["node_type"]
            input_key = priority["input_key"]
            if use_noise_seed and input_key == "seed":
                continue
            indices = [
                index
                for index in cls.get_node_indices(workflow, node_type)
                if index not in exclude
            ]
            if indices:
                updates.extend(
                    cls.create_node_update(node_type, index, {input_key: seed + index}) for index in indices
                )
                if use_noise_seed and input_key == "noise_seed":
                    break
        return updates
