"""Assemble the G1 evaluation world from trusted, unpacked MJCF assets."""
from __future__ import annotations

import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from long_horizon_vla.common.quaternion import xyzw_to_wxyz

# References in the benchmark's robot, apartment, object and platform files.
_REFERENCES = frozenset((
    "name", "mesh", "class", "childclass", "material", "texture",
    "body1", "body2", "joint", "joint1", "joint2", "geom1", "geom2",
    "site", "site1", "site2", "tendon", "target", "objname",
))
_OPTIONS = ("timestep", "gravity", "density", "impratio", "viscosity", "integrator",
            "cone", "jacobian", "solver", "iterations", "tolerance",
            "noslip_iterations", "noslip_tolerance")


def _text(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, str) and hasattr(value, "__iter__"):
        return " ".join(map(str, value))
    return str(value)


def _pose(xyz, xyzw):
    return {"pos": _text(xyz), "quat": _text(xyzw_to_wxyz(xyzw))}


def _asset(entity):
    """Resolve each asset's file paths before merging its symbols."""
    path = Path(entity.mjcf_path)
    root = ET.parse(path).getroot()
    if root.tag != "mujoco" or root.find(".//include") is not None:
        raise ValueError(f"Expected self-contained benchmark MJCF at {path}")
    compiler = root.find("compiler")
    options = compiler.attrib if compiler is not None else {}
    if options.get("angle", "radian") != "radian":
        raise ValueError(f"Non-radian MJCF at {path}")
    for node in root.iter():
        if "file" in node.attrib:
            folder = options.get(node.tag + "dir", options.get("assetdir", ""))
            node.set("file", os.path.abspath(path.parent / folder / node.get("file")))
        for key in _REFERENCES.intersection(node.attrib):
            node.set(key, f"{entity.prim_path}/{node.get(key)}")
    # Flatten the single-level default classes used by the packed models.
    # Explicit attributes always take precedence over class attributes.
    templates = {(group.get("class"), item.tag): item.attrib
                 for group in root.findall("default/default") for item in group}

    def expand(node, inherited=None):
        cls = node.attrib.pop("class", inherited)
        if cls:
            node.attrib = templates.get((cls, node.tag), {}) | node.attrib
        child_class = node.attrib.pop("childclass", inherited)
        for child in node:
            expand(child, child_class)

    for section in root:
        if section.tag != "default":
            expand(section)
    return root


class Scene:
    """A single planar robot, packed mesh assets and calibrated camera sites."""

    def __init__(self, config):
        scene, physics = config.scene_config, config.mujoco_config
        self.root = ET.Element("mujoco", model="base")
        compiler = physics.compiler_config.model_dump()
        compiler.pop("meshdir", None)  # All references are already absolute.
        ET.SubElement(self.root, "compiler", {k: _text(v) for k, v in compiler.items()})
        self.options = ET.SubElement(self.root, "option",
                                     {k: _text(getattr(physics, k)) for k in _OPTIONS})
        ET.SubElement(self.root, "size", memory=_text(physics.size_config.memory))
        ET.SubElement(ET.SubElement(self.root, "visual"), "map", znear="0.001")
        self.sections = {name: ET.SubElement(self.root, name) for name in (
            "asset", "worldbody", "contact", "equality", "tendon", "actuator", "sensor")}
        self.objects = set()
        robot, = scene.robots
        self._attach(robot, robot=True)
        for obj in scene.objects:
            if obj.interaction_type == "render_only":
                continue
            self._attach(obj)
            self.objects.add(obj.prim_path)
        bodies = {x.get("name"): x for x in self.sections["worldbody"].iter("body")}
        for sensor in scene.sensors:
            parent = sensor.prim_path.split("/")[-2]
            owner = bodies.get(f"{robot.prim_path}/{parent}")
            if owner is not None and sensor.translation is not None:
                self._camera(owner, sensor)

    @staticmethod
    def _camera(owner, sensor):
        # ROS optical axes (+Z forward, +Y down) differ from the MJCF
        # camera by a half-turn about its local X axis.
        name = f"{sensor.prim_path}/{sensor.name}"
        basis = Rotation.from_quat(sensor.rotation).as_matrix() @ np.diag([1., -1., -1.])
        rotation = Rotation.from_matrix(basis).as_quat()
        if sensor.camera_axes != "ros":
            raise ValueError(f"Expected G1 ROS optical axes for {name}")
        body = ET.SubElement(owner, "body", name=name + "_body",
                             **_pose(sensor.translation, rotation))
        intrinsics = sensor.sensor_config
        fovy = math.degrees(2 * math.atan(intrinsics.height / (2 * intrinsics.fy)))
        ET.SubElement(body, "camera", name=name, mode="fixed", pos="0 0 0",
                      quat="1 0 0 0", fovy=str(fovy),
                      resolution=f"{intrinsics.width} {intrinsics.height}")
        ET.SubElement(body, "site", name=name + "_site", pos="0 0 0",
                      size="0.005", rgba="1 0 0 1")

    def _attach(self, entity, *, robot=False):
        source = _asset(entity)
        path = entity.prim_path
        if any(float(v) != 1 for v in entity.scale):
            raise ValueError(f"Expected pre-scaled MJCF for {path}")
        root = ET.SubElement(self.sections["worldbody"], "body", name=path)
        if not robot:
            root.attrib.update(_pose(entity.position, entity.orientation))
            if entity.interaction_type not in ("dynamic", "static", "ghost"):
                raise ValueError(f"Unsupported interaction type for {path}")
        for section in source:
            if section.tag in ("default", "compiler", "option", "size", "visual"):
                continue
            if section.tag == "worldbody":
                root.extend(section)
            else:
                self.sections[section.tag].extend(section)
        if not robot and entity.interaction_type == "dynamic":
            ET.SubElement(root, "joint", type="free", name=f"{path}/freejoint")
        if entity.gravity_compensation is not None:
            for body in root.iter("body"):
                body.set("gravcomp", str(entity.gravity_compensation))
            for joint in root.iter("joint"):
                joint.set("actuatorgravcomp", "true")
        if entity.interaction_type == "ghost":
            for geom in root.iter("geom"):
                geom.attrib.update(contype="0", conaffinity="0")

    def add_mocap(self, *, name, position, orientation, geom_type, geom_size, rgba):
        body = ET.SubElement(self.sections["worldbody"], "body", mocap="true",
                             name=name, **_pose(position, orientation))
        ET.SubElement(body, "geom", name=name + "_geom", type=geom_type, size=_text(geom_size),
                      rgba=_text(rgba), contype="0", conaffinity="0", group="1")
        ET.SubElement(body, "site", name=name, type="sphere", size="0.005", rgba=_text(rgba))
        ET.SubElement(body, "geom", name=name + "_ray", type="capsule",
                      fromto="0 0 0 0.12 0 0", size="0.004", rgba="0.1 0.9 0.1 0.9",
                      contype="0", conaffinity="0", group="1")

    def get_xml(self):
        return ET.tostring(self.root, encoding="unicode")
