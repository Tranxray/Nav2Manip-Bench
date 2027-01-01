"""Hide the scene generator's placeholders that the source scene hides.

Astra residential scenes carry ``/Root/Placeholders`` in ``start_result_navigation.usd``
(missing-asset boxes, name labels and front arrows; plus the full blueprint). The source
``scene.usda`` hides it with ``over "Placeholders" { visibility = "invisible" }``; the asset
package renders the inner stage directly, so the override was lost. Physics (MJCF), navmesh
and obstacle boxes never contained them. The override is written to the session layer, so the
package files and their hashes are unchanged; scenes without the prim are untouched.
"""
from __future__ import annotations

PLACEHOLDER_CHILD = 'Placeholders'


def hide_scene_placeholders(stage, root_paths) -> list[str]:
    """Make ``<root>/Placeholders`` invisible for each scene root; return the paths hidden."""
    from pxr import Usd, UsdGeom
    hidden = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for root in dict.fromkeys(str(p) for p in root_paths if p):
            prim = stage.GetPrimAtPath(f'{root.rstrip("/")}/{PLACEHOLDER_CHILD}')
            if prim.IsValid() and prim.IsA(UsdGeom.Imageable):
                UsdGeom.Imageable(prim).MakeInvisible()
                hidden.append(str(prim.GetPath()))
    return hidden


def describe_lights(stage) -> list[dict]:
    """Dome and distant lights in stage order (diagnostics for environment differences)."""
    from pxr import UsdGeom
    rows = []
    for prim in stage.Traverse():
        if prim.GetTypeName() not in ('DomeLight', 'DistantLight'):
            continue
        texture = prim.GetAttribute('inputs:texture:file')
        intensity = prim.GetAttribute('inputs:intensity')
        rows.append({'path': str(prim.GetPath()), 'type': prim.GetTypeName(),
                     'visibility': UsdGeom.Imageable(prim).ComputeVisibility(),
                     'texture': str(texture.Get()) if texture and texture.Get() is not None else None,
                     'intensity': intensity.Get() if intensity else None})
    return rows


def hide_renderer_placeholders(renderer, scene_configs) -> list[str]:
    """Apply :func:`hide_scene_placeholders` to every scene object of the renderer's stage.

    ``MOMANIP_RENDER_HIDE_PLACEHOLDERS=0`` disables it (A/B checks against the published render).
    """
    import os
    import isaacsim.core.utils.stage as stage_utils
    if os.environ.get('MOMANIP_RENDER_HIDE_PLACEHOLDERS', '1') == '0':
        return []
    roots = [obj.prim_path for config in scene_configs if config is not None
             for obj in getattr(config, 'objects', []) or []]
    with renderer.lock:
        return hide_scene_placeholders(stage_utils.get_current_stage(), roots)
