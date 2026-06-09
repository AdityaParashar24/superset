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
from pandas import DataFrame

from superset.utils.pandas_postprocessing.rank import rank


def test_rank_basic():
    df = DataFrame({"group": ["a", "a", "b"], "metric": [10, 20, 30]})
    result = rank(df, metric="metric")
    assert "rank" in result.columns
    assert len(result) == 3


def test_rank_with_group_by():
    df = DataFrame({"group": ["a", "a", "b", "b"], "metric": [10, 20, 30, 40]})
    result = rank(df, metric="metric", group_by="group")
    assert "rank" in result.columns
    assert len(result) == 4


def test_rank_empty_dataframe():
    df = DataFrame(
        {"group": pd.Series([], dtype="str"), "metric": pd.Series([], dtype="float64")}
    )
    result = rank(df, metric="metric")
    assert result.empty
    assert "rank" not in result.columns


def test_rank_empty_dataframe_with_group_by():
    df = DataFrame(
        {"group": pd.Series([], dtype="str"), "metric": pd.Series([], dtype="float64")}
    )
    result = rank(df, metric="metric", group_by="group")
    assert result.empty
    assert "rank" not in result.columns
