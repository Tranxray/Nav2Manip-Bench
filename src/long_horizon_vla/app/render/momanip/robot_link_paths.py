"""Resolve physics link paths without aliasing similarly named USD links."""


def resolve_robot_link_path(snapshot_path, robot_roots, is_valid, descendants):
    if is_valid(snapshot_path):
        return snapshot_path
    for root in robot_roots:
        if not snapshot_path.startswith(root + "/"):
            continue
        suffix = "/" + snapshot_path[len(root) + 1 :]
        # G1 stores articulation links directly under Geometry. Mesh payloads
        # can contain their own nested base_link; they are not robot links.
        geometry_path = root + "/Geometry" + suffix
        if is_valid(geometry_path):
            return geometry_path
        matches = [path for path in descendants(root) if path.endswith(suffix)]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous robot link {snapshot_path}: {matches}")
        return matches[0] if matches else None
    return None
