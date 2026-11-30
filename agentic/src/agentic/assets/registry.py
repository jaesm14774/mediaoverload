from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODELS_ROOT_ENV = "COMFYUI_MODELS_ROOT"


def resolve_models_root(explicit: str | Path | None = None) -> Path | None:
    """The one folder ComfyUI loads models from: the E-drive models folder on the host, its read-only mount in Docker."""
    configured = str(explicit).strip() if explicit else os.environ.get(MODELS_ROOT_ENV, "").strip()
    return Path(configured).expanduser().resolve() if configured else None


def comfy_model_name(name: str) -> str:
    """The loader value ComfyUI accepts for a registry name: it runs on Windows and lists subfolders with backslashes."""
    return name.replace("/", "\\")



def _load_workflow_metadata(workflow_dir: Path) -> dict[str, dict[str, Any]]:
    """Load optional workflow contracts without making YAML a hard dependency."""

    config_path = workflow_dir / "workflow_config.yaml"
    if not config_path.exists():
        return {}
    try:
        from agentic.runtime.yaml_config import safe_yaml_load

        payload = safe_yaml_load(config_path.read_text(encoding="utf-8")) or {}
        raw = payload.get("workflows", {}) if isinstance(payload, dict) else {}
        return {str(key): dict(value) for key, value in raw.items() if isinstance(value, dict)}
    except Exception:
        return {}


def _metadata_for_workflow(metadata: dict[str, dict[str, Any]], name: str) -> dict[str, Any]:
    return dict(metadata.get(name) or metadata.get(f"{name}.json") or {})


@dataclass(slots=True)
class AssetRequirement:
    name: str
    kind: str
    target_dir: str
    source: str | None = None
    expected_size: int | None = None
    sha256: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssetRequirement":
        return cls(
            name=data["name"],
            kind=data["kind"],
            target_dir=data["target_dir"],
            source=data.get("source"),
            expected_size=int(data["expected_size"]) if data.get("expected_size") not in {None, ""} else None,
            sha256=str(data["sha256"]) if data.get("sha256") else None,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "target_dir": self.target_dir,
            "source": self.source,
        }
        if self.expected_size is not None:
            payload["expected_size"] = self.expected_size
        if self.sha256:
            payload["sha256"] = self.sha256
        return payload


@dataclass(slots=True)
class WorkflowManifest:
    name: str
    media_types: list[str]
    workflow_path: str
    summary: str
    required_assets: list[AssetRequirement] = field(default_factory=list)
    recommended_defaults: dict[str, Any] = field(default_factory=dict)
    conditioning: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "media_types": self.media_types,
            "workflow_path": self.workflow_path,
            "summary": self.summary,
            "required_assets": [asset.to_dict() for asset in self.required_assets],
            "recommended_defaults": self.recommended_defaults,
            "conditioning": self.conditioning,
        }
        return payload


_WORKFLOW_RECOMMENDED_DEFAULTS: dict[str, dict[str, Any]] = {
    "krea2_turbo": {"width": 1024, "height": 576, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"},
    "flux3_image_klein_img2img": {"steps": 16, "cfg": 1.0, "denoise": 1.0, "sampler_name": "euler", "scheduler": "simple"},
    "anima_anime": {"width": 1024, "height": 1024, "steps": 25, "cfg": 3.5},

}


def _workflow_json_dir(project_root: Path) -> Path:
    """Prefer repo-level configs/workflow when project_root is the agentic package dir."""
    parent_wf = project_root.parent / "configs" / "workflow"
    nested_wf = project_root / "configs" / "workflow"
    if parent_wf.is_dir() and any(parent_wf.glob("*.json")):
        return parent_wf
    if nested_wf.is_dir():
        return nested_wf
    return parent_wf


def _relative_to_project(project_root: Path, absolute_file: Path) -> str:
    root = project_root.resolve()
    wf = absolute_file.resolve()
    try:
        return str(wf.relative_to(root))
    except ValueError:
        return str(Path(os.path.relpath(str(wf), str(root))))


def _infer_media_types(stem: str) -> list[str]:
    lower = stem.lower()
    shared_image = [
        "image",
        "animated_sticker",
        "carousel",
        "sticker_pack",
        "text2img2img",
    ]
    if "upscal" in lower or "tile" in lower:
        return ["image_upscale"]
    if "i2i" in lower or "img2img" in lower:
        return ["image_refine"]
    if "i2v" in lower:
        return ["image_to_video", "image_to_video_audio", "long_video"]
    return shared_image + ["text2video", "text2img2video", "video_narrate"]


def _synthetic_manifest(
    name: str,
    workflow_rel_path: str,
    metadata: dict[str, Any] | None = None,
) -> WorkflowManifest:
    values = dict(metadata or {})
    raw_required_assets = values.get("required_assets") or []
    required_assets = [
        AssetRequirement.from_dict(item)
        for item in raw_required_assets
        if isinstance(item, dict) and item.get("name") and item.get("kind") and item.get("target_dir")
    ]
    return WorkflowManifest(
        name=name,
        media_types=list(values.get("media_types") or _infer_media_types(name)),
        workflow_path=workflow_rel_path,
        summary=str(values.get("summary") or ""),
        required_assets=required_assets,
        recommended_defaults=dict(values.get("recommended_defaults") or _WORKFLOW_RECOMMENDED_DEFAULTS.get(name, {})),
        conditioning=dict(values.get("conditioning") or {}),
    )


class AssetRegistry:
    def __init__(self, project_root: Path, models_root: Path | str | None = None) -> None:
        self.project_root = project_root
        self.models_root = Path(models_root) if models_root is not None else None
        self._workflow_dir = _workflow_json_dir(project_root)
        self._manifests = self._discover_workflows()

    def _discover_workflows(self) -> dict[str, WorkflowManifest]:
        manifests: dict[str, WorkflowManifest] = {}
        if not self._workflow_dir.is_dir():
            return manifests
        metadata = _load_workflow_metadata(self._workflow_dir)
        for path in sorted(self._workflow_dir.glob("*.json")):
            stem = path.stem
            rel = _relative_to_project(self.project_root, path)
            values = _metadata_for_workflow(metadata, stem)
            h3_mode = values.get("conditioning", {}).get("h3_mode")
            if h3_mode:
                from agentic.assets.minimax_h3 import h3_requirements
                defaults = values["recommended_defaults"]
                values["required_assets"] = h3_requirements(
                    h3_mode, defaults.get("model_profile", "q4")
                )
            manifests[stem] = _synthetic_manifest(stem, rel, values)
        return manifests

    def all_manifests(self) -> list[WorkflowManifest]:
        return list(self._manifests.values())

    def refresh(self) -> None:
        self._workflow_dir = _workflow_json_dir(self.project_root)
        self._manifests = self._discover_workflows()

    def get_manifest(self, name: str) -> WorkflowManifest:
        if name not in self._manifests:
            raise KeyError(
                f"Unknown workflow: {name!r}. Expected a JSON file in {self._workflow_dir} (stem matches name)."
            )
        return self._manifests[name]

    def pick_workflow(self, media_type: str) -> WorkflowManifest:
        recommendations = self.recommend_workflows(media_type, limit=1)
        if recommendations:
            return self.get_manifest(str(recommendations[0]["workflow_name"]))
        raise LookupError(f"No workflow JSON supports media type: {media_type} (under {self._workflow_dir})")

    def recommend_workflows(
        self,
        media_type: str,
        style: str = "",
        prompt: str = "",
        *,
        limit: int = 3,
        require_ready: bool = False,
    ) -> list[dict[str, Any]]:
        style_terms = self._tokenize(f"{style} {prompt}")
        scored: list[dict[str, Any]] = []
        for manifest in self._manifests.values():
            if media_type not in manifest.media_types:
                continue
            requirement_status = self.ensure_requirements(manifest)
            ready_count = sum(1 for item in requirement_status if item["status"] == "ready")
            missing_count = len(requirement_status) - ready_count
            if require_ready and missing_count:
                continue
            manifest_terms = self._tokenize(f"{manifest.name} {manifest.summary}")
            style_matches = sorted(style_terms.intersection(manifest_terms))
            score = (ready_count * 10) - (missing_count * 5) + (len(style_matches) * 2)
            rationale_parts = [
                f"ready_assets={ready_count}/{len(requirement_status)}",
                f"missing_assets={missing_count}",
            ]
            if style_matches:
                rationale_parts.append(f"style_matches={', '.join(style_matches)}")
            scored.append(
                {
                    "workflow_name": manifest.name,
                    "media_types": list(manifest.media_types),
                    "summary": manifest.summary,
                    "score": score,
                    "style_matches": style_matches,
                    "missing_assets": missing_count,
                    "ready_assets": ready_count,
                    "required_assets": [asset.to_dict() for asset in manifest.required_assets],
                    "asset_status": requirement_status,
                    "rationale": "; ".join(rationale_parts),
                }
            )
        ranked = sorted(scored, key=lambda item: (-int(item["score"]), int(item["missing_assets"]), str(item["workflow_name"])))
        return ranked[:limit]

    def validate_workflow(self, workflow_name: str) -> dict[str, Any]:
        manifest = self.get_manifest(workflow_name)
        workflow_path = self.materialize_workflow(manifest)
        issues: list[str] = []
        warnings: list[str] = []
        aliases: list[str] = []
        output_nodes: list[str] = []
        unresolved_inputs: list[dict[str, str]] = []

        if not workflow_path.exists():
            return {
                "workflow_name": workflow_name,
                "workflow_path": str(workflow_path),
                "valid": False,
                "issues": [f"Workflow file does not exist: {workflow_path}"],
                "warnings": [],
                "aliases": [],
                "output_nodes": [],
                "unresolved_inputs": [],
            }

        workflow = self.load_workflow_template(manifest)
        if not isinstance(workflow, dict) or not workflow:
            issues.append("Workflow JSON is empty or not a node mapping.")
        else:
            node_ids = set(workflow.keys())
            for node_id, node in workflow.items():
                if not isinstance(node, dict):
                    issues.append(f"Node '{node_id}' is not an object.")
                    continue
                inputs = node.get("inputs", {})
                if not isinstance(inputs, dict):
                    issues.append(f"Node '{node_id}' inputs are not a mapping.")
                    continue
                meta = node.get("_meta", {})
                if isinstance(meta, dict):
                    alias = meta.get("alias")
                    if isinstance(alias, str) and alias:
                        aliases.append(alias)
                class_type = str(node.get("class_type", ""))
                if class_type.startswith("Save") or "Preview" in class_type or "Video" in class_type:
                    output_nodes.append(node_id)
                for input_key, value in inputs.items():
                    if isinstance(value, list) and value:
                        dependency_id = str(value[0])
                        if dependency_id not in node_ids:
                            unresolved_inputs.append({"node_id": str(node_id), "input_key": str(input_key), "missing_node": dependency_id})
            if unresolved_inputs:
                issues.extend(
                    f"Node '{item['node_id']}' input '{item['input_key']}' references missing node '{item['missing_node']}'."
                    for item in unresolved_inputs
                )
            if not output_nodes:
                warnings.append("No obvious output nodes detected; expected Save*/Preview*/Video* class types.")

        return {
            "workflow_name": workflow_name,
            "workflow_path": str(workflow_path),
            "valid": not issues,
            "issues": issues,
            "warnings": warnings,
            "aliases": sorted(set(aliases)),
            "output_nodes": sorted(set(output_nodes)),
            "unresolved_inputs": unresolved_inputs,
        }

    def ensure_workflow_ready(self, workflow_name: str) -> dict[str, Any]:
        manifest = self.get_manifest(workflow_name)
        asset_status = self.ensure_requirements(manifest)
        workflow_path = self.materialize_workflow(manifest)
        return {
            "workflow_name": manifest.name,
            "workflow_path": str(workflow_path),
            "asset_status": asset_status,
        }



    def ensure_requirements(self, manifest: WorkflowManifest) -> list[dict[str, Any]]:
        statuses: list[dict[str, Any]] = []
        for requirement in manifest.required_assets:
            target_path = self._candidate_asset_path(requirement)
            exists = target_path.exists()
            existing_path = target_path if exists else None
            size_mismatch = bool(
                exists
                and requirement.expected_size is not None
                and existing_path is not None
                and existing_path.stat().st_size != requirement.expected_size
            )
            if exists and size_mismatch:
                status = "corrupt"
                action = "redownload"
            elif exists:
                status = "ready"
                action = "reuse"
            else:
                status = "missing"
                action = "manual_setup"
            statuses.append(
                {
                    "asset": requirement.name,
                    "kind": requirement.kind,
                    "target_path": str(target_path),
                    "status": status,
                    "action": action,
                    "source": requirement.source,
                    "expected_size": requirement.expected_size,
                    "sha256": requirement.sha256,
                }
            )
        return statuses

    def _candidate_asset_path(self, requirement: AssetRequirement) -> Path:
        """`target_dir` is the ComfyUI model folder key; `name` is the path under it as ComfyUI lists it."""
        if self.models_root is None:
            return Path(f"<{MODELS_ROOT_ENV} is not set>") / requirement.target_dir / requirement.name
        return self.models_root / requirement.target_dir / requirement.name

    def materialize_workflow(self, manifest: WorkflowManifest) -> Path:
        return (self.project_root / manifest.workflow_path).resolve()

    def load_workflow_template(self, manifest: WorkflowManifest) -> dict[str, Any]:
        path = self.materialize_workflow(manifest)
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        normalized = "".join(character.lower() if character.isalnum() else " " for character in text)
        return {part for part in normalized.split() if len(part) >= 3}
