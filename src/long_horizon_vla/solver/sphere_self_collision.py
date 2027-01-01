"""Robot self-collision as spheres attached to links, for IK without the planning stack."""

from __future__ import annotations

from collections.abc import Iterable

import jax
import jax.numpy as jnp
import jax_dataclasses as jdc
import jaxlie
import numpy as onp
import pyroki as pk
import yourdfpy


@jdc.pytree_dataclass
class SelfCollisionSpheres:
    """The ``<sphere>`` collisions of a URDF.

    ``pk.costs.self_collision_cost`` reads it through
    ``compute_self_collision_distance``.
    """

    local_centers: jax.Array  # (N, 3), in the link frame
    radii: jax.Array  # (N,)
    link_indices: jax.Array  # (N,), into robot.links.names
    ignore_link_pair_mask: jax.Array  # (num_links, num_links)

    @staticmethod
    def from_urdf(
        urdf: yourdfpy.URDF,
        robot: pk.Robot,
        ignore_pairs: Iterable[tuple[str, str]] = (),
    ) -> SelfCollisionSpheres:
        names = {name: index for index, name in enumerate(robot.links.names)}
        centers, radii, link_indices = [], [], []
        for link_name, link in urdf.link_map.items():
            if link_name not in names:
                continue
            for collision in link.collisions:
                if collision.geometry.sphere is None:
                    continue
                origin = onp.eye(4) if collision.origin is None else collision.origin
                centers.append(origin[:3, 3])
                radii.append(collision.geometry.sphere.radius)
                link_indices.append(names[link_name])
        if not centers:
            raise ValueError("URDF has no sphere collisions on the robot's links")

        adjacent = [(joint.parent, joint.child) for joint in urdf.joint_map.values()]
        mask = onp.zeros((len(names), len(names)), dtype=bool)
        for first, second in (*adjacent, *ignore_pairs):
            if first in names and second in names:
                mask[names[first], names[second]] = True
                mask[names[second], names[first]] = True
        onp.fill_diagonal(mask, True)

        return SelfCollisionSpheres(
            local_centers=jnp.array(onp.stack(centers)),
            radii=jnp.array(onp.stack(radii)),
            link_indices=jnp.array(onp.stack(link_indices), dtype=jnp.int32),
            ignore_link_pair_mask=jnp.array(mask),
        )

    def compute_self_collision_distance(
        self, robot: pk.Robot, q: jax.Array
    ) -> jax.Array:
        """Surface distance of every sphere pair (..., N, N); ignored pairs are inf."""
        link_poses = jnp.take(robot.forward_kinematics(q), self.link_indices, axis=-2)
        centers = jaxlie.SE3(link_poses).apply(self.local_centers)
        difference = centers[..., :, None, :] - centers[..., None, :, :]
        # The epsilon keeps the gradient finite when two centers coincide.
        center_distance = jnp.sqrt(jnp.sum(jnp.square(difference), axis=-1) + 1e-8)
        distance = (
            center_distance - self.radii[..., :, None] - self.radii[..., None, :]
        )
        ignored = self.ignore_link_pair_mask[
            self.link_indices[:, None], self.link_indices[None, :]
        ]
        distance = jnp.where(ignored, jnp.inf, distance)
        return jnp.where(jnp.isnan(distance), jnp.inf, distance)
