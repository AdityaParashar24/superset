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
import pandas as pd

from superset.utils.pandas_postprocessing.rank import rank


def test_rank_empty_dataframe_without_group_by():
    df = pd.DataFrame({"metric": []})
    result = rank(df, "metric")
    assert result.empty
    assert list(result.columns) == ["metric"]


def test_rank_empty_dataframe_with_group_by():
    df = pd.DataFrame({"metric": [], "group": []})
    result = rank(df, "metric", group_by="group")
    assert result.empty
    assert list(result.columns) == ["metric", "group"]


def test_rank_nonempty_dataframe_without_group_by():
    df = pd.DataFrame({"metric": [10, 30, 20]})
    result = rank(df, "metric")
    assert "rank" in result.columns
    expected = df["metric"].rank(pct=True).tolist()
    assert result["rank"].tolist() == expected


def test_rank_nonempty_dataframe_with_group_by():
    df = pd.DataFrame(
        {
            "metric": [10, 20, 30, 40],
            "group": ["A", "A", "B", "B"],
        }
    )
    result = rank(df, "metric", group_by="group")
    assert "rank" in result.columns
    # Within each group of size 2, ranks are 0.5 and 1.0
    assert result["rank"].tolist() == [0.5, 1.0, 0.5, 1.0]
