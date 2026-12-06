"""Adapt Cartesian test points to the legacy API's native polar arguments.

The VM checks a q->f(q) plot at (q, r), even though it draws that plot in
Cartesian space. Keep expression evaluation and numeric tolerance in KAlgebra;
only translate coordinates and map its answers back to the original keys.
"""
import json
import math
import re

from .transport import KAlgebraAPIError


def _metadata(row):
    return {key: value for key, value in row.items() if not key.startswith("(")}


def _memberships(row):
    values = {}
    for key, value in row.items():
        if not key.startswith("("):
            continue
        try:
            point = json.loads("[" + key[1:-1] + "]")
            if not key.endswith(")") or len(point) != 2:
                raise ValueError("not a 2D point")
            point = tuple(float(number) for number in point)
            if not all(math.isfinite(number) for number in point):
                raise ValueError("non-finite point")
        except (TypeError, ValueError) as error:
            raise KAlgebraAPIError(f"Invalid KAlgebra point key: {key!r}") from error
        if type(value) is not bool:
            raise KAlgebraAPIError(f"Invalid KAlgebra membership at {key}: {value!r}")
        if point in values and values[point] != value:
            raise KAlgebraAPIError(f"Conflicting KAlgebra membership at {key}")
        values[point] = value
    return values


def query_point_status(points, rows, query):
    """Bound response size: the legacy server corrupts replies above ~4 KiB."""
    if not rows or not points:
        return rows
    baseline = len(json.dumps([_metadata(row) for row in rows], ensure_ascii=True)) + 128
    chunks = []
    chunk = []
    size = baseline
    for point in points:
        # Account for every curve, JSON quoting, number formatting differences,
        # separators and the longest boolean spelling. Stay well below 4 KiB.
        cost = len(rows) * (len(json.dumps(str(tuple(point)), ensure_ascii=True)) + 20)
        if baseline + cost > 2500:
            raise KAlgebraAPIError("KAlgebra curve metadata exceeds the safe response budget")
        if chunk and size + cost > 2500:
            chunks.append(chunk)
            chunk = []
            size = baseline
        chunk.append(point)
        size += cost
    if chunk:
        chunks.append(chunk)

    result = [dict(row) for row in rows]
    for chunk in chunks:
        converted = query(chunk)
        if len(converted) != len(rows) or any(
            _metadata(before) != _metadata(after)
            for before, after in zip(rows, converted)
        ):
            raise KAlgebraAPIError("KAlgebra curves changed during coordinate-aware evaluation")
        for index, row in enumerate(converted):
            values = _memberships(row)
            for point in chunk:
                location = tuple(float(number) for number in point)
                if location not in values:
                    raise KAlgebraAPIError("KAlgebra omitted point probe results")
                result[index][str(tuple(point))] = values[location]
    return result


def cartesian_point_status(points, rows, query):
    """Normalize q-> rows for Cartesian probes, leaving other rows untouched.

    Covers the principal/full-turn angle conventions and signed radii. Native
    (q, r) tasks must not opt into this adapter. Arbitrary multi-turn domains
    are not inferred. At the origin the angle is undefined: explicitly reject
    that unsupported probe rather than invent a membership result.
    """
    polar_rows = []
    for index, row in enumerate(rows):
        expression = row.get("expr")
        if not isinstance(expression, str):
            raise KAlgebraAPIError("KAlgebra curve state is missing its expression")
        if re.match(r"^\s*(?:q|\(\s*q\s*\))\s*->", expression):
            polar_rows.append(index)
    if not points or not polar_rows:
        return rows

    probes = []
    candidates = []
    for point in points:
        try:
            if len(point) != 2:
                raise ValueError("not a 2D point")
            x, y = map(float, point)
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError("non-finite point")
        except (TypeError, ValueError) as error:
            raise ValueError("Cartesian polar probes require finite numeric 2D points") from error
        radius = math.hypot(x, y)
        if radius == 0:
            raise KAlgebraAPIError(
                "Polar Cartesian membership at the origin requires domain-aware evaluation"
            )
        angle = math.atan2(y, x)
        opposite = angle + math.pi
        representations = [(angle, radius), (opposite, -radius)]
        if angle < 0:
            representations.append((angle + math.tau, radius))
        if opposite > math.pi:
            representations.append((opposite - math.tau, -radius))
        candidates.append(representations)
        for representation in representations:
            if representation not in probes:
                probes.append(representation)

    converted = query_point_status([list(point) for point in probes], rows, query)

    result = [dict(row) for row in rows]
    for index in polar_rows:
        values = _memberships(converted[index])
        if any(point not in values for point in probes):
            raise KAlgebraAPIError("KAlgebra omitted polar probe results")
        for original, representations in zip(points, candidates):
            # All representations denote the SAME Cartesian point. Never OR
            # these results with the API's original, misinterpreted (x,y) result.
            result[index][str(tuple(original))] = any(values[point] for point in representations)
    return result
