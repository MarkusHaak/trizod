"""Chain IDs (``<entry>_<shift table>_<entity assembly>_<entity>``): their sort
order and the components pairs of them form."""

from __future__ import annotations


def natural_key(rec_id: str) -> tuple:
    """Natural sort key of a sequence ID (``9_1_1_1`` < ``100_1_1_1``; a name
    such as the original CheZOD117 ``hmbdi`` sorts after the numbers of its
    position), never comparing an int with a str."""
    return tuple(
        (0, int(p), "") if p.isdigit() else (1, 0, p) for p in str(rec_id).split("_")
    )


def connected_components(ids, pairs) -> dict[str, str]:
    """``{id: component ID}``: the connected components of ``ids`` under the
    ``pairs`` with both ends in ``ids`` (others are ignored). A component is
    named after its naturally smallest member."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                # the root of a set is its naturally smallest member
                parent[max(ra, rb, key=natural_key)] = min(ra, rb, key=natural_key)
    return {i: find(i) for i in parent}
