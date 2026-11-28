"""Install existing RMUC 2026 runtime assets into this checkout."""
import argparse
import json
import os
import shutil
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
FIELD = Path("wheelleg_warp/research/robomaster_2026_official")
SCENES = [
    "pruned_map_preview/scene.xml",
    "mujoco_full_map_collision_v8/collision_spec.xml",
    "mujoco_full_map_collision_v9/collision_spec.xml",
    "mujoco_full_map_collision_v10/collision_spec.xml",
    "mujoco_gpu_training_v2/collision_spec.xml",
]
DATA = [
    "terrain_prior.npz", "terrain_navigation_layers.npz",
    "pruned_details.json", "collision_classification.json",
    "pruned_map_preview/scene.mjb",
    "mujoco_full_map_collision_v8/conversion.json",
    "mujoco_full_map_collision_v9/conversion.json",
    "mujoco_full_map_collision_v10/conversion.json",
    "mujoco_gpu_training_v2/manifest.json",
    *(f"full_map_meshes/part_{i:05d}.npz" for i in (153, 170, 181, 183)),
]


def install(source, destination, *, portable=False):
    if source == destination:
        raise ValueError("Select the original workspace as source, not this checkout.")
    files = set(DATA)
    removed = set(json.loads((source / "pruned_details.json").read_text())["removed_part_ids"])
    parts = json.loads((source / "collision_classification.json").read_text())["parts"]
    files.update(f"full_map_meshes/{part['file']}" for part in parts if part["index"] not in removed)
    scenes = {}
    for relative in SCENES:
        tree = ElementTree.parse(source / relative)
        # Original serializations contain absolute paths. Preserve each path
        # below the official field directory and point the XML at this checkout.
        def suffix(value):
            marker = FIELD.as_posix() + "/"
            _, found, tail = value.partition(marker)
            if not found:
                raise ValueError(f"Unexpected absolute asset path: {value}")
            return Path(tail)

        compiler = tree.find("compiler")
        meshdir = compiler.attrib.get("meshdir", "")
        relative_dir = suffix(meshdir) if Path(meshdir).is_absolute() else Path(relative).parent / meshdir
        if meshdir:
            path = os.path.relpath(relative_dir, Path(relative).parent) if portable else destination / relative_dir
            compiler.set("meshdir", Path(path).as_posix())
        for element in tree.iter():
            value = element.get("file")
            if not value:
                continue
            asset = Path(value)
            if asset.is_absolute():
                asset = suffix(value)
                path = os.path.relpath(asset, relative_dir) if portable else destination / asset
                element.set("file", Path(path).as_posix())
            else:
                asset = relative_dir / asset
            files.add(asset.as_posix())
        scenes[relative] = tree
    for relative in sorted(files):
        if not (source / relative).is_file():
            raise FileNotFoundError(source / relative)
    for relative in sorted(files):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    for relative, tree in scenes.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        tree.write(target, encoding="unicode")
    print(f"Installed {len(files)} runtime assets and {len(scenes)} scenes in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="Existing research workspace containing the generated field")
    args = parser.parse_args()
    install((args.workspace / FIELD).resolve(), ROOT / FIELD)
