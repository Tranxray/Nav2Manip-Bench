#!/usr/bin/env python3
"""Static audit of this tree: what the entry points really reach, and what they
pull in from outside.

Check the entry points for unexpected dependencies and unreachable modules.
A module is in the
closure when some module already in it imports it, at module level or inside a
function; importing ``a.b.c`` also runs ``a/__init__.py`` and ``a/b/__init__.py``,
so those count too.  ``from pkg import name`` is followed as ``pkg.name`` when
that resolves to a file, which is how a package's submodules get reached.

usage:
  oss_audit.py                 # summary of the closure and the outside imports
  oss_audit.py --unreachable   # tracked .py files no entry point reaches
  oss_audit.py --why PATH      # the import chain that pulls PATH in
  oss_audit.py --package NAME  # every import of NAME, with file and line
  oss_audit.py --json          # the whole report as JSON
  oss_audit.py --check         # fail on forbidden imports or broken project dependencies
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
CONFIG = REPO / "config" / "release" / "oss_audit.json"

# Fallbacks, used when config/release/oss_audit.json is absent.
DEFAULT_ENTRIES = ["tools/momanip_benchmark.py", "tools/run_momanip_model_eval.py"]
# Packages whose licence blocks the open-source release.  --check fails on these.
DEFAULT_FORBIDDEN = [
    "envflow",
    "physics_simulator",
    "synthnova_config",
    "simgen_motion_planner",
    "render_simulator",
    "auro_utils",
    "lerobot",
    "galbot_dataset_utils",
    "assets_manager",
]
# Reported, never failed on: these are open source, or an optional extra.
DEFAULT_WATCHED = [
    "isaacsim",
    "omni",
    "pxr",
    "pyroki",
    "jax",
    "jaxls",
    "jaxlie",
    "jax_dataclasses",
    "mujoco",
    "mobile_manipulation_rl",
]


def config() -> dict:
    spec = {"entries": DEFAULT_ENTRIES, "forbidden": DEFAULT_FORBIDDEN,
            "watched": DEFAULT_WATCHED, "dynamic": {}}
    if CONFIG.is_file():
        spec.update(json.loads(CONFIG.read_text(encoding="utf-8")))
    return spec


def module_file(module: str, files: set[Path]) -> Path | None:
    base = SRC.joinpath(*module.split("."))
    for candidate in (base / "__init__.py", base.with_suffix(".py")):
        if candidate in files:
            return candidate
    return None


def package_inits(module: str, files: set[Path]) -> list[Path]:
    """The __init__.py files that importing `module` also runs."""
    parts = module.split(".")
    out = []
    for i in range(1, len(parts) + 1):
        candidate = SRC.joinpath(*parts[:i]) / "__init__.py"
        if candidate in files:
            out.append(candidate)
    return out


def imported(path: Path, package: list[str], required: set[str] | None = None):
    """Yield (module, at_module_level, lineno) for every import in `path`.

    `package` includes the module basename for ordinary files. A relative
    import can be resolved against it.  For ``from pkg import a, b`` the
    submodule candidates ``pkg.a`` and ``pkg.b`` are yielded as well as ``pkg``;
    a name that is not a module simply does not resolve to a file.
    """
    if path.name != "__init__.py":
        package = package[:-1]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    deferred = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):
                deferred.add(id(inner))
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
            if required is not None:
                required.update(names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package[: len(package) - node.level + 1]
                base = ".".join(parts + (node.module.split(".") if node.module else []))
            else:
                base = node.module or ""
            if base:
                names = [base] + [f"{base}.{a.name}" for a in node.names]
                if required is not None:
                    required.add(base)
                    # These packages use "from . import ..." for sibling modules.
                    if not node.module or base == "long_horizon_vla.benchmark":
                        required.update(names[1:])
        for name in names:
            yield name, id(node) not in deferred, getattr(node, "lineno", 0)


def walk(spec: dict):
    """Breadth-first closure from the entry points.

    Returns (reached, parent, outside): `reached` maps a repo-relative path to
    the dotted module name it was reached as; `parent` maps it to the
    (importer, lineno, kind) that first reached it; `outside` maps a top-level
    package name to the list of (importer, lineno, kind, module) importing it.
    """
    files = set(SRC.rglob("*.py"))
    watch = set(spec["forbidden"]) | set(spec["watched"])
    reached: dict[str, str] = {}
    parent: dict[str, tuple | None] = {}
    outside: dict[str, list] = collections.defaultdict(list)
    queue = collections.deque()
    for entry in spec["entries"]:
        path = REPO / entry
        if not path.is_file():
            raise SystemExit(f"entry point missing: {entry}")
        queue.append((path, [], entry))
        reached[entry] = entry
        parent[entry] = None
    # Imported by name at run time, so no static walk reaches them.
    for module, reason in spec.get("dynamic", {}).items():
        target = module_file(module, files)
        if target is None:
            raise SystemExit(f"dynamic entry does not resolve: {module}")
        for extra in package_inits(module, files) + [target]:
            child = extra.relative_to(REPO).as_posix()
            if child in reached:
                continue
            name = ".".join(extra.relative_to(SRC).with_suffix("").parts)
            if name.endswith(".__init__"):
                name = name[: -len(".__init__")]
            reached[child] = name
            parent[child] = (f"dynamic: {reason}", 0, "dynamic")
            queue.append((extra, name.split("."), child))
    while queue:
        path, package, rel = queue.popleft()
        required: set[str] = set()
        try:
            edges = list(imported(path, package, required))
        except SyntaxError as exc:
            raise SystemExit(f"parse failed: {rel}: {exc}") from exc
        for module, top_level, lineno in edges:
            root = module.split(".")[0]
            if root in watch:
                outside[root].append((rel, lineno, "module" if top_level else "deferred", module))
            target = module_file(module, files)
            if target is None:
                if (root in {"long_horizon_vla", "nav2manip_score"} and module in required
                        and not SRC.joinpath(*module.split(".")).is_dir()):
                    raise SystemExit(f"{rel}:{lineno}: missing local module {module}")
                continue
            for extra in package_inits(module, files) + [target]:
                child = extra.relative_to(REPO).as_posix()
                if child in reached:
                    continue
                name = ".".join(extra.relative_to(SRC).with_suffix("").parts)
                if name.endswith(".__init__"):
                    name = name[: -len(".__init__")]
                reached[child] = name
                parent[child] = (rel, lineno, "module" if top_level else "deferred")
                queue.append((extra, name.split("."), child))
    return reached, parent, outside


def tracked_py() -> list[str]:
    # A release archive can be extracted inside another Git repository.
    if not (REPO / ".git").exists():
        return sorted(
            path.relative_to(REPO).as_posix()
            for name in ("src", "tests", "tools")
            for path in (REPO / name).rglob("*.py")
        )
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], check=True,
                         capture_output=True).stdout.decode().split("\0")
    return sorted(p for p in out if p.endswith(".py"))


def chain(parent: dict, rel: str) -> list[str]:
    out = []
    while parent.get(rel):
        importer, lineno, kind = parent[rel]
        out.append(f"{importer}:{lineno} ({kind})")
        rel = importer
    return out


def runtime_issues(root: Path, files: dict[str, str]) -> list[str]:
    """Check runtime inputs that cannot be discovered from Python imports."""
    issues = []
    for relative, digest in files.items():
        path = root / relative
        if not path.is_file():
            issues.append(f"missing runtime file: {relative}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            issues.append(f"runtime file changed: {relative}")
    return issues


def packaging_issues(root: Path, forbidden: list[str]) -> list[str]:
    """Check declared dependencies even when Python never imports the distribution."""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    issues = []
    declarations = project["project"]
    dependencies = list(declarations.get("dependencies", []))
    for groups in (declarations.get("optional-dependencies", {}), project.get("dependency-groups", {})):
        for group in groups.values():
            dependencies.extend(item for item in group if isinstance(item, str))
    uv = project.get("tool", {}).get("uv", {})
    dependencies.extend(uv.get("override-dependencies", []))
    dependencies.extend(project.get("build-system", {}).get("requires", []))
    lock = root / "uv.lock"
    if lock.is_file():
        packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
        dependencies.extend(package["name"] for package in packages)
    for path in sorted([*(root / "requirements").glob("*.txt"),
                        *(root / "examples").glob("*/requirements.txt")]):
        dependencies.extend(
            line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    for dependency in dict.fromkeys(dependencies):
        name = re.split(r"[^a-zA-Z0-9_.-]", dependency.strip(), maxsplit=1)[0]
        if re.sub(r"[-_.]+", "_", name.lower()) in forbidden:
            issues.append(f"blocked install dependency: {dependency}")
    sources = uv.get("sources", {})
    for name, source in sources.items():
        for item in source if isinstance(source, list) else [source]:
            if "path" in item and not (root / item["path"]).exists():
                issues.append(f"missing local source for {name}: {item['path']}")
    return issues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unreachable", action="store_true")
    ap.add_argument("--why", metavar="PATH")
    ap.add_argument("--package", metavar="NAME")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    spec = config()
    reached, parent, outside = walk(spec)
    tracked = tracked_py()
    unreachable = [p for p in tracked if p not in reached]

    if args.why:
        if args.why not in reached:
            print(f"{args.why} is not reachable from the entry points")
            return 1
        print(args.why)
        for step in chain(parent, args.why):
            print(f"  <- {step}")
        return 0

    if args.package:
        rows = outside.get(args.package, [])
        for rel, lineno, kind, module in sorted(rows):
            print(f"{kind:9s} {rel}:{lineno}  {module}")
        print(f"-- {len(rows)} imports in {len({r[0] for r in rows})} files")
        return 0

    report = {
        "entries": spec["entries"],
        "runtime_issues": runtime_issues(REPO, spec.get("runtime_files", {})),
        "packaging_issues": packaging_issues(REPO, spec["forbidden"]),
        "reached_modules": len(reached),
        "tracked_py": len(tracked),
        "unreachable_py": len(unreachable),
        "outside": {
            name: {
                "imports": len(rows),
                "files": len({r[0] for r in rows}),
                "module_level": sum(1 for r in rows if r[2] == "module"),
                "forbidden": name in spec["forbidden"],
            }
            for name, rows in sorted(outside.items(), key=lambda kv: -len(kv[1]))
        },
    }
    if args.json:
        report["unreachable"] = unreachable
        print(json.dumps(report, indent=1, ensure_ascii=False))
    elif args.unreachable:
        for path in unreachable:
            print(path)
        print(f"-- {len(unreachable)} of {len(tracked)} tracked .py files are unreachable")
    else:
        print(f"entries: {', '.join(spec['entries'])}")
        print(f"reached: {len(reached)} modules;  tracked .py: {len(tracked)};  "
              f"unreachable: {len(unreachable)}")
        print()
        print(f"{'package':24s} {'imports':>8s} {'files':>6s} {'module-level':>13s}  licence")
        for name, row in report["outside"].items():
            mark = "BLOCKS RELEASE" if row["forbidden"] else "unreviewed"
            print(f"{name:24s} {row['imports']:8d} {row['files']:6d} {row['module_level']:13d}  {mark}")

    if args.check:
        blocking = [n for n in outside if n in spec["forbidden"]]
        for issue in report["runtime_issues"] + report["packaging_issues"]:
            print(f"FAIL: {issue}", file=sys.stderr)
        if blocking:
            print(f"\nFAIL: reachable closed-source packages: {', '.join(sorted(blocking))}",
                  file=sys.stderr)
        if blocking or report["runtime_issues"] or report["packaging_issues"]:
            return 1
        if not args.json:
            print("\nOK: runtime files match and no blocked dependencies were detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
