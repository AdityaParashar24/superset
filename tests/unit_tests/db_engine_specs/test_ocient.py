# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

# pylint: disable=import-outside-toplevel

import re
from typing import Any, Callable
from unittest.mock import patch

import pytest

from superset.db_engine_specs.ocient import (
    _linestring_to_geo_json,
    _point_list_to_wkt,
    _point_to_geo_json,
    _polygon_to_geo_json,
    _sanitized_ocient_type_codes,
)
from superset.errors import ErrorLevel, SupersetError, SupersetErrorType

# ---------------------------------------------------------------------------
# Lightweight mocks for pyocient types so tests run without the proprietary
# pyocient driver (and without shapely / geojson).
# ---------------------------------------------------------------------------

_MOCK_TYPE_ST_POINT = 100
_MOCK_TYPE_ST_LINESTRING = 101
_MOCK_TYPE_ST_POLYGON = 102


class _MockSTPoint:
    """Stand-in for pyocient._STPoint."""

    def __init__(self, long: float, lat: float) -> None:
        self.long = long
        self.lat = lat

    def __str__(self) -> str:
        return f"POINT({self.long} {self.lat})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _MockSTPoint):
            return NotImplemented
        return self.long == other.long and self.lat == other.lat

    def __ne__(self, other: object) -> bool:
        if not isinstance(other, _MockSTPoint):
            return NotImplemented
        return not self.__eq__(other)


class _MockSTLinestring:
    """Stand-in for pyocient._STLinestring."""

    def __init__(self, points: list[_MockSTPoint]) -> None:
        self.points = points

    def __str__(self) -> str:
        if not self.points:
            return "LINESTRING EMPTY"
        coords = ", ".join(f"{p.long} {p.lat}" for p in self.points)
        return f"LINESTRING({coords})"


class _MockSTPolygon:
    """Stand-in for pyocient._STPolygon."""

    def __init__(
        self, exterior: list[_MockSTPoint], holes: list[list[_MockSTPoint]]
    ) -> None:
        self.exterior = exterior
        self.holes = holes

    def __str__(self) -> str:
        if not self.exterior:
            return "POLYGON EMPTY"
        ext_coords = ", ".join(f"{p.long} {p.lat}" for p in self.exterior)
        rings = [f"({ext_coords})"]
        for hole in self.holes:
            hole_coords = ", ".join(f"{p.long} {p.lat}" for p in hole)
            rings.append(f"({hole_coords})")
        return f"POLYGON({', '.join(rings)})"


def _mock_wkt_to_geo_json(wkt_str: str) -> dict[str, Any]:
    """Minimal WKT \u2192 GeoJSON Feature converter for testing (no shapely/geojson)."""
    wkt_str = wkt_str.strip()

    if "EMPTY" in wkt_str or "inf" in wkt_str:
        return {"geometry": None, "properties": {}, "type": "Feature"}

    def _num(s: str) -> int | float:
        return float(s) if "." in s else int(s)

    if wkt_str.startswith("POINT"):
        inner = wkt_str[len("POINT(") : -1]
        return {
            "geometry": {
                "coordinates": [_num(x) for x in inner.split()],
                "type": "Point",
            },
            "properties": {},
            "type": "Feature",
        }

    if wkt_str.startswith("LINESTRING"):
        inner = wkt_str[len("LINESTRING(") : -1]
        return {
            "geometry": {
                "coordinates": [
                    [_num(x) for x in p.strip().split()] for p in inner.split(",")
                ],
                "type": "LineString",
            },
            "properties": {},
            "type": "Feature",
        }

    if wkt_str.startswith("POLYGON"):
        content = wkt_str[len("POLYGON(") : -1]
        rings: list[list[list[int | float]]] = []
        for ring_match in re.finditer(r"\(([^)]+)\)", content):
            ring_str = ring_match.group(1)
            rings.append(
                [[_num(x) for x in p.strip().split()] for p in ring_str.split(",")]
            )
        return {
            "geometry": {"coordinates": rings, "type": "Polygon"},
            "properties": {},
            "type": "Feature",
        }

    raise ValueError(f"Unsupported WKT: {wkt_str}")


_MOCK_SANITIZED_TYPE_CODES: dict[int, Callable[..., Any]] = {
    _MOCK_TYPE_ST_POINT: _point_to_geo_json,
    _MOCK_TYPE_ST_LINESTRING: _linestring_to_geo_json,
    _MOCK_TYPE_ST_POLYGON: _polygon_to_geo_json,
}


# (msg,expected)
MARSHALED_OCIENT_ERRORS: list[tuple[str, SupersetError]] = [
    (
        "The referenced user does not exist (User 'mj' not found)",
        SupersetError(
            message='The username "mj" does not exist.',
            error_type=SupersetErrorType.CONNECTION_INVALID_USERNAME_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1012,
                        "message": "Issue 1012 - The username provided when connecting to a database is not valid.",  # noqa: E501
                    }
                ],
            },
        ),
    ),
    (
        "The userid/password combination was not valid (Incorrect password for user)",
        SupersetError(
            message="The user/password combination is not valid (Incorrect password for user).",  # noqa: E501
            error_type=SupersetErrorType.CONNECTION_INVALID_PASSWORD_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1013,
                        "message": "Issue 1013 - The password provided when connecting to a database is not valid.",  # noqa: E501
                    }
                ],
            },
        ),
    ),
    (
        "No database named 'bulls' exists",
        SupersetError(
            message='Could not connect to database: "bulls"',
            error_type=SupersetErrorType.CONNECTION_UNKNOWN_DATABASE_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1015,
                        "message": "Issue 1015 - Either the database is spelled incorrectly or does not exist.",  # noqa: E501
                    }
                ],
            },
        ),
    ),
    (
        "Unable to connect to unitedcenter.com:4050",
        SupersetError(
            message='Could not resolve hostname: "unitedcenter.com".',
            error_type=SupersetErrorType.CONNECTION_INVALID_HOSTNAME_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1007,
                        "message": "Issue 1007 - The hostname provided can't be resolved.",  # noqa: E501
                    }
                ],
            },
        ),
    ),
    (
        "Port out of range 0-65535",
        SupersetError(
            message="Port out of range 0-65535",
            error_type=SupersetErrorType.CONNECTION_INVALID_PORT_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1034,
                        "message": "Issue 1034 - The port number is invalid.",
                    }
                ],
            },
        ),
    ),
    (
        "An invalid connection string attribute was specified (failed to decrypt cipher text)",  # noqa: E501
        SupersetError(
            message="Invalid Connection String: Expecting String of the form 'ocient://user:pass@host:port/database'.",
            error_type=SupersetErrorType.GENERIC_DB_ENGINE_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1002,
                        "message": "Issue 1002 - The database returned an unexpected error.",  # noqa: E501
                    }
                ],
            },
        ),
    ),
    (
        "There is a syntax error in your statement (extraneous input 'foo bar baz' expecting {<EOF>, 'trace', 'using'})",  # noqa: E501
        SupersetError(
            message="Syntax Error: extraneous input \"foo bar baz\" expecting \"{<EOF>, 'trace', 'using'}",  # noqa: E501
            error_type=SupersetErrorType.SYNTAX_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1030,
                        "message": "Issue 1030 - The query has a syntax error.",
                    }
                ],
            },
        ),
    ),
    (
        "There is a syntax error in your statement (mismatched input 'to' expecting {<EOF>, 'trace', 'using'})",  # noqa: E501
        SupersetError(
            message="Syntax Error: mismatched input \"to\" expecting \"{<EOF>, 'trace', 'using'}",  # noqa: E501
            error_type=SupersetErrorType.SYNTAX_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1030,
                        "message": "Issue 1030 - The query has a syntax error.",
                    }
                ],
            },
        ),
    ),
    (
        "The referenced table or view 'goats' does not exist",
        SupersetError(
            message='Table or View "goats" does not exist.',
            error_type=SupersetErrorType.TABLE_DOES_NOT_EXIST_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1003,
                        "message": "Issue 1003 - There is a syntax error in the SQL query. Perhaps there was a misspelling or a typo.",  # noqa: E501
                    },
                    {
                        "code": 1005,
                        "message": "Issue 1005 - The table was deleted or renamed in the database.",  # noqa: E501
                    },
                ],
            },
        ),
    ),
    (
        "The reference to column 'goats' is not valid",
        SupersetError(
            message='Invalid reference to column: "goats"',
            error_type=SupersetErrorType.COLUMN_DOES_NOT_EXIST_ERROR,
            level=ErrorLevel.ERROR,
            extra={
                "engine_name": "Ocient",
                "issue_codes": [
                    {
                        "code": 1003,
                        "message": "Issue 1003 - There is a syntax error in the SQL query. Perhaps there was a misspelling or a typo.",  # noqa: E501
                    },
                    {
                        "code": 1004,
                        "message": "Issue 1004 - The column was deleted or renamed in the database.",  # noqa: E501
                    },
                ],
            },
        ),
    ),
]


@pytest.mark.parametrize("msg,expected", MARSHALED_OCIENT_ERRORS)
def test_connection_errors(msg: str, expected: SupersetError) -> None:
    from superset.db_engine_specs.ocient import OcientEngineSpec

    result = OcientEngineSpec.extract_errors(Exception(msg))
    assert result == [expected]


def _generate_gis_type_sanitization_test_cases() -> list[
    tuple[str, int, Any, dict[str, Any]]
]:
    return [
        (
            "empty_point",
            _MOCK_TYPE_ST_POINT,
            _MockSTPoint(long=float("inf"), lat=float("inf")),
            {
                "geometry": None,
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "valid_point",
            _MOCK_TYPE_ST_POINT,
            _MockSTPoint(long=float(33), lat=float(45)),
            {
                "geometry": {
                    "coordinates": [33.0, 45.0],
                    "type": "Point",
                },
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "empty_line",
            _MOCK_TYPE_ST_LINESTRING,
            _MockSTLinestring([]),
            {
                "geometry": None,
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "valid_line",
            _MOCK_TYPE_ST_LINESTRING,
            _MockSTLinestring(
                [_MockSTPoint(long=t[0], lat=t[1]) for t in [(1, 0), (1, 1), (1, 2)]]
            ),
            {
                "geometry": {
                    "coordinates": [[1, 0], [1, 1], [1, 2]],
                    "type": "LineString",
                },
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "downcast_line_to_point",
            _MOCK_TYPE_ST_LINESTRING,
            _MockSTLinestring([_MockSTPoint(long=t[0], lat=t[1]) for t in [(1, 0)]]),
            {
                "geometry": {
                    "coordinates": [1, 0],
                    "type": "Point",
                },
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "empty_polygon",
            _MOCK_TYPE_ST_POLYGON,
            _MockSTPolygon(exterior=[], holes=[]),
            {
                "geometry": None,
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "valid_polygon_no_holes",
            _MOCK_TYPE_ST_POLYGON,
            _MockSTPolygon(
                exterior=[
                    _MockSTPoint(long=t[0], lat=t[1]) for t in [(1, 0), (1, 1), (1, 0)]
                ],
                holes=[],
            ),
            {
                "geometry": {
                    "coordinates": [[[1, 0], [1, 1], [1, 0]]],
                    "type": "Polygon",
                },
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "valid_polygon_with_holes",
            _MOCK_TYPE_ST_POLYGON,
            _MockSTPolygon(
                exterior=[
                    _MockSTPoint(long=t[0], lat=t[1]) for t in [(1, 0), (1, 1), (1, 0)]
                ],
                holes=[
                    [
                        _MockSTPoint(long=t[0], lat=t[1])
                        for t in [(2, 0), (2, 1), (2, 0)]
                    ],
                    [
                        _MockSTPoint(long=t[0], lat=t[1])
                        for t in [(3, 0), (3, 1), (3, 0)]
                    ],
                ],
            ),
            {
                "geometry": {
                    "coordinates": [
                        [[1, 0], [1, 1], [1, 0]],
                        [[2, 0], [2, 1], [2, 0]],
                        [[3, 0], [3, 1], [3, 0]],
                    ],
                    "type": "Polygon",
                },
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "downcast_poly_to_point",
            _MOCK_TYPE_ST_POLYGON,
            _MockSTPolygon(
                exterior=[_MockSTPoint(long=t[0], lat=t[1]) for t in [(1, 0)]],
                holes=[],
            ),
            {
                "geometry": {
                    "coordinates": [1, 0],
                    "type": "Point",
                },
                "properties": {},
                "type": "Feature",
            },
        ),
        (
            "downcast_poly_to_line",
            _MOCK_TYPE_ST_POLYGON,
            _MockSTPolygon(
                exterior=[_MockSTPoint(long=t[0], lat=t[1]) for t in [(1, 0), (0, 1)]],
                holes=[],
            ),
            {
                "geometry": {
                    "coordinates": [[1, 0], [0, 1]],
                    "type": "LineString",
                },
                "properties": {},
                "type": "Feature",
            },
        ),
    ]


@pytest.mark.parametrize(
    "name,type_code,geo,expected", _generate_gis_type_sanitization_test_cases()
)
def test_gis_type_sanitization(
    name: str, type_code: int, geo: Any, expected: Any
) -> None:
    # Hack to silence erroneous mypy errors
    def die(any: Any) -> Callable[[Any], Any]:
        pytest.fail(f"no sanitizer for type code {type_code}")
        raise AssertionError()

    with (
        patch.dict(
            _sanitized_ocient_type_codes,
            _MOCK_SANITIZED_TYPE_CODES,
            clear=True,
        ),
        patch(
            "superset.db_engine_specs.ocient._wkt_to_geo_json",
            side_effect=_mock_wkt_to_geo_json,
        ),
    ):
        type_sanitizer = _sanitized_ocient_type_codes.get(type_code, die)
        actual = type_sanitizer(geo)
        assert expected == actual


def test_point_list_to_wkt() -> None:
    wkt = _point_list_to_wkt(
        [_MockSTPoint(long=t[0], lat=t[1]) for t in [(2, 0), (2, 1), (2, 0)]]
    )
    assert wkt == "LINESTRING(2 0, 2 1, 2 0)"
