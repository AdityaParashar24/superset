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

from pandas import DataFrame

from superset.utils.pandas_postprocessing.rank import rank


def test_rank_basic() -> None:
    df = DataFrame({"city": ["A", "B", "C"], "metric": [10, 30, 20]})
    result = rank(df, metric="metric")
    expected_ranks = [
        1 / 3,
        1.0,
        2 / 3,
    ]
    assert result["rank"].tolist() == expected_ranks


def test_rank_with_group_by() -> None:
    df = DataFrame(
        {
            "city": ["A", "A", "B", "B"],
            "metric": [10, 20, 30, 40],
        }
    )
    result = rank(df, metric="metric", group_by="city")
    assert "rank" in result.columns
    assert result["rank"].tolist() == [0.5, 1.0, 0.5, 1.0]


def test_rank_empty_dataframe() -> None:
    df = DataFrame({"city": [], "metric": []})
    result = rank(df, metric="metric")
    assert result.empty
    assert "rank" not in result.columns


def test_rank_empty_dataframe_with_group_by() -> None:
    df = DataFrame({"city": [], "metric": []})
    result = rank(df, metric="metric", group_by="city")
    assert result.empty
    assert "rank" not in result.columns
