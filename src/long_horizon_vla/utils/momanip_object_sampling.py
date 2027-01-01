"""Sampling buckets are separate from instruction/visual uniqueness classes."""

POLICIES = {"instruction_class", "coarse_v1"}
SMALL_CLASSES = frozenset({"pouch", "jar", "cup", "soap_bar", "tube"})


def sampling_group(instruction_class: str, policy: str) -> str:
    if policy not in POLICIES:
        raise ValueError(f"Unknown object sampling group policy: {policy}")
    if policy == "coarse_v1" and instruction_class in SMALL_CLASSES:
        return "other_packaging"
    return instruction_class


def choose_asset(indices_by_class, rng, policy):
    """Uniform nonempty bucket, then uniform eligible asset within the bucket."""
    buckets = {}
    for name, indices in indices_by_class.items():
        if indices:
            buckets.setdefault(sampling_group(name, policy), []).extend(indices)
    names = sorted(buckets)
    if not names:
        raise ValueError("No eligible object assets")
    name = names[int(rng.integers(len(names)))]
    indices = buckets[name]
    return int(indices[int(rng.integers(len(indices)))]), name, len(names)


def coarse_class_order(indices_by_class, rng):
    """Bucket priority, then asset-weighted class order without replacement.

    The first class within a bucket is weighted by eligible asset count so
    its subsequent uniform asset draw does not overrepresent singleton classes.
    Keep classes distinct for existing geometry fallbacks and uniqueness gates.
    """
    buckets = {}
    for name, indices in indices_by_class.items():
        if indices:
            buckets.setdefault(sampling_group(name, "coarse_v1"), []).append(name)
    names = sorted(buckets)
    result = []
    for i in rng.permutation(len(names)):
        remaining = sorted(buckets[names[int(i)]])
        while remaining:
            sizes = [len(indices_by_class[name]) for name in remaining]
            total = sum(sizes)
            index = int(rng.choice(len(remaining), p=[n / total for n in sizes]))
            result.append(remaining.pop(index))
    return result
