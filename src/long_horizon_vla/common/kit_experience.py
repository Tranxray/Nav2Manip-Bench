"""Generate the benchmark Kit experience from the user's local Isaac Sim wheel."""

from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import WeakSet

_live = WeakSet()


def cleanup_pending():
    """Workers can exit without running any Python finalizers."""
    for folder in list(_live):
        folder.cleanup()
        _live.discard(folder)


# This logical path is also used by the offline renderer's JSON configuration.
DEFAULT = Path(__file__).resolve().with_name("isaacsim.exp.base.kit")
BASE_SHA256 = "5cc3d5ad3a25763098836e6f108bd88716a0c0bb63f016f61331a9b2c37f07c1"
EXPERIENCE_SHA256 = "16093f42c59106a9ff1143cb52b6deb24090039ea65d14b1461565655434c127"


def configure(source: bytes) -> bytes:
    """Apply a line-based edit only to the exact 5.1.0.0 base file and pin the output."""
    if sha256(source).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected base Kit experience. Install the pinned Isaac Sim 5.1.0.0 wheel.")
    lines = source.decode().splitlines(keepends=True)
    # Leave the camera, RTX, simulation app and legacy sensor extensions active.
    for first, last in ((10, 39), (41, 42), (45, 47), (50, 67), (69, 77), (79, 87), (89, 138)):
        for number in range(first, last + 1):
            i = number - 1
            lines[i] = ("# # " if "isaacsim.asset.importer." in lines[i] else "# ") + lines[i]
    # Use paths relative to the installed Kit executable, including legacy sensors.
    lines[222:227] = ['    "${exe-path}/../' + name + '",\n'
                      for name in ("apps", "exts", "extsDeprecated", "extscache")]
    for number in (204, 206, 212):
        lines[number - 1] = "# " + lines[number - 1]
    lines[193] = (
        'settings.persistent = false        # settings reset on each run with this app\n'
        'vulkan = true                      # Explicitly enable Vulkan\n'
        'enableDeveloperWarnings = false    # disable developer warnings to reduce log noise\n\n\n'
        '# ' + lines[191] + '# ' + lines[192] + lines[193].replace('${app}', '${exe-path}')
    )
    lines[191] = 'name = "Isaac-Sim Python"\n'
    result = ''.join(lines).rstrip().encode()
    if sha256(result).hexdigest() != EXPERIENCE_SHA256:
        raise ValueError("Unexpected benchmark Kit experience after configuration")
    return result


def prepare(options: dict) -> TemporaryDirectory | None:
    """Return the lifetime handle for a generated experience. Preserve custom paths."""
    if options.get("experience") != str(DEFAULT):
        return None
    base = distribution("isaacsim").locate_file("isaacsim/apps/" + DEFAULT.name)
    data = configure(base.read_bytes())
    folder = TemporaryDirectory(prefix="nav2manip-kit-")
    _live.add(folder)
    target = Path(folder.name) / DEFAULT.name
    target.write_bytes(data)
    options["experience"] = str(target)
    return folder
