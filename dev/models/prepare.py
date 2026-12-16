"""Prepare the boxers of the game from Quaternius' "Universal Base Characters" (CC0).

    venv-ml/bin/python dev/models/prepare.py <the unzipped "Universal Base Characters[Standard]"> public/models/boxers [ratio]

Download the free ("Standard") pack from https://quaternius.itch.io/universal-base-characters and unzip it.
This keeps what the game uses: the two bodies (male.gltf, female.gltf, rigged, with their eyes and eyebrows),
a few hairstyles (hair_*.gltf, placed on the head at the origin, as the pack has them), and their colors,
shrunk to 128 pixels and saved as WebP. The normal and the roughness maps are left out (the figures are
faceted, and a roughness factor stands in). The licence goes along as LICENSE.txt.

For the faceted look of the game, the meshes are simplified to `ratio` (0.1 by default) of their triangles by
meshoptimizer, through gltf-transform (run by npx; set GLTF_TRANSFORM to the path of another).
"""

import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile

import cv2

BODIES = {"male": "Superhero_Male_FullBody", "female": "Superhero_Female_FullBody"}
HAIRS = ["Hair_SimpleParted", "Hair_Buzzed", "Hair_BuzzedFemale", "Hair_Buns", "Hair_Long", "Hair_Beard"]
# NOTE: The light skins are in no glTF of the pack; the game swaps them in for the light-skinned boxers.
EXTRA = ["T_Superhero_Male_Ligh.png", "T_Superhero_Female_Light_BaseColor.png"]
# NOTE: Coarse on purpose: the game draws them as sharp pixels, the 3D counterpart of pixel art.
SIZE = 128


def stem(name):
    """The name of a texture without the noise of the pack: T_Hair_1_Normal_png.png -> hair_1_normal."""
    s = name.lower().removesuffix(".png").replace("_png", "")
    return s.removeprefix("t_")


def _refs(value):
    """The texture references ({"index": ...}) anywhere in a material."""
    if isinstance(value, dict):
        if "index" in value and len(value) <= 3 and isinstance(value["index"], int):
            yield value
        for v in value.values():
            yield from _refs(v)
    elif isinstance(value, list):
        for v in value:
            yield from _refs(v)


def simplify(path, ratio):
    """Weld and simplify the glTF at `path` in place, keeping its skin."""
    tool = shlex.split(os.environ.get("GLTF_TRANSFORM", "npx --yes @gltf-transform/cli@4.5.1"))
    images = [image["uri"] for image in json.loads(path.read_text()).get("images", [])]
    with tempfile.TemporaryDirectory() as tmp:
        welded, simple = pathlib.Path(tmp) / "welded.glb", pathlib.Path(tmp) / "simple.gltf"
        subprocess.run([*tool, "weld", str(path), str(welded)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([*tool, "simplify", str(welded), str(simple), "--ratio", str(ratio), "--error", "0.01"], check=True, stdout=subprocess.DEVNULL)
        gltf = json.loads(simple.read_text())
        # NOTE: gltf-transform writes the images out again, renamed but in their order: keep ours, drop its copies.
        assert len(gltf.get("images", [])) == len(images)
        for image, uri in zip(gltf.get("images", []), images):
            image["uri"] = uri
            image.pop("mimeType", None)
        (buffer,) = gltf["buffers"]
        shutil.copyfile(simple.parent / buffer["uri"], path.with_suffix(".bin"))
        buffer["uri"] = path.with_suffix(".bin").name
        path.write_text(json.dumps(gltf, indent=1))


def main():
    pack, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    ratio = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
    out.mkdir(parents=True, exist_ok=True)
    bodies = pack / "Base Characters" / "Godot - UE"
    hairs = pack / "Hairstyles" / "Origin at 0" / "glTF (Godot)"
    sources = {}
    for folder in [pack / "Base Characters" / "Textures", hairs, bodies]:
        for png in folder.glob("*.png"):
            sources[stem(png.name)] = png
    written = set()

    def texture(name):
        s = stem(name)
        if s not in written:
            image = cv2.imread(str(sources[s]), cv2.IMREAD_UNCHANGED)
            scale = SIZE / max(image.shape[:2])
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"{s}.webp"), image, [cv2.IMWRITE_WEBP_QUALITY, 90])
            written.add(s)
        return f"{s}.webp"

    def model(source, name):
        gltf = json.loads(source.read_text())
        for i, buffer in enumerate(gltf["buffers"]):
            shutil.copyfile(source.parent / buffer["uri"], out / f"{name}.bin")
            assert i == 0, "one buffer each"
            buffer["uri"] = f"{name}.bin"
        for material in gltf["materials"]:
            material.pop("normalTexture", None)
            pbr = material.get("pbrMetallicRoughness", {})
            if pbr.pop("metallicRoughnessTexture", None) is not None:
                pbr["metallicFactor"] = 0.0
                pbr["roughnessFactor"] = 0.6
        # NOTE: Only the textures and the images a material still uses: the others go, and the rest are renumbered.
        refs = [ref for m in gltf["materials"] for ref in _refs(m)]
        textures = sorted({ref["index"] for ref in refs})
        images = sorted({gltf["textures"][t]["source"] for t in textures})
        for ref in refs:
            ref["index"] = textures.index(ref["index"])
        gltf["textures"] = [dict(gltf["textures"][t], source=images.index(gltf["textures"][t]["source"])) for t in textures]
        gltf["images"] = [{"uri": texture(gltf["images"][i]["uri"])} for i in images]
        (out / f"{name}.gltf").write_text(json.dumps(gltf, indent=1))
        if ratio < 1:
            simplify(out / f"{name}.gltf", ratio)

    for name, source in BODIES.items():
        model(bodies / f"{source}.gltf", name)
    for hair in HAIRS:
        model(hairs / f"{hair}.gltf", hair.lower())
    for extra in EXTRA:
        texture(extra)
    # NOTE: The images no glTF uses any more (the roughness maps) are not written at all.
    shutil.copyfile(pack / "License_Standard.txt", out / "LICENSE.txt")
    total = sum(f.stat().st_size for f in out.iterdir())
    print(f"Wrote {len(list(out.iterdir()))} files, {total / 1e6:.1f} MB, into {out}")


if __name__ == "__main__":
    main()
