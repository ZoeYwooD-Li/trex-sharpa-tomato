"""Copy the AB311 training interpreter and installed dependencies to a Job directory."""

import argparse
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
from collections import defaultdict
from importlib.metadata import distribution
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

TRAINING_PACKAGES = """
torch torchvision accelerate deepspeed transformers datasets wandb pyarrow
opencv-python numpy pillow av einops safetensors setuptools timm tqdm
""".split()


def installed_dependencies():
    pending = list(TRAINING_PACKAGES)
    packages = {}
    while pending:
        name = canonicalize_name(pending.pop())
        if name in packages:
            continue
        package = distribution(name)
        packages[name] = package
        for requirement in map(Requirement, package.requires or ()):
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
    return packages


def snapshot(output):
    prefix = Path(sys.base_prefix)
    stdlib = Path(sysconfig.get_path("stdlib")).relative_to(prefix)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    packages = installed_dependencies()
    files_by_origin = defaultdict(set)
    for package in packages.values():
        origin = package.locate_file("").resolve()
        for path in package.files or ():
            # Console entry points outside site-packages are called via python -m.
            if ".." not in path.parts and "__pycache__" not in path.parts:
                files_by_origin[origin].add(str(path))

    # Copy into a sibling staging directory so consumers see a complete runtime.
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    print(f"Staging runtime in {staging}", flush=True)
    subprocess.run(
        ["rsync", "-aR", "--exclude=site-packages/", "--exclude=__pycache__/",
         f"./bin/python{version}", f"./include/python{version}", f"./{stdlib}",
         *[f"./{path.relative_to(prefix)}" for path in sorted((prefix / "lib").glob(f"libpython{version}.so*"))],
         f"{staging}/"],
        cwd=prefix, check=True,
    )
    site_packages = staging / stdlib / "site-packages"
    site_packages.mkdir()
    for origin, paths in files_by_origin.items():
        subprocess.run(
            ["rsync", "-a", "--from0", "--files-from=-", f"{origin}/", f"{site_packages}/"],
            input=os.fsencode("\0".join(sorted(paths)) + "\0"), check=True,
        )
    (staging / "packages.json").write_text(
        json.dumps({name: package.version for name, package in packages.items()}, indent=2) + "\n"
    )
    if output.exists():
        raise FileExistsError(output)
    staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    snapshot(parser.parse_args().output)
