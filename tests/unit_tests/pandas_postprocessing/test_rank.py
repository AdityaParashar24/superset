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

import numpy as np
import pandas as pd

from superset.utils.pandas_postprocessing.rank import rank


def test_rank_multi_row_no_group_by():
    df = pd.DataFrame({"city": ["A", "B", "C"], "val": [10, 30, 20]})
    result = rank(df.copy(), metric="val")
    expected = pd.Series([1 / 3, 1.0, 2 / 3], name="rank")
    pd.testing.assert_series_equal(result["rank"], expected)


def test_rank_multi_row_with_group_by():
    df = pd.DataFrame(
        {
            "grp": ["x", "x", "y", "y"],
            "val": [10, 20, 30, 40],
        }
    )
    result = rank(df.copy(), metric="val", group_by="grp")
    expected = pd.Series([0.5, 1.0, 0.5, 1.0], name="rank")
    pd.testing.assert_series_equal(result["rank"], expected)


def test_rank_single_row_with_group_by():
    df = pd.DataFrame({"grp": ["x"], "val": [42]})
    result = rank(df.copy(), metric="val", group_by="grp")
    assert result["rank"].tolist() == [1.0]


def test_rank_single_row_no_group_by():
    df = pd.DataFrame({"val": [42]})
    result = rank(df.copy(), metric="val")
    assert result["rank"].tolist() == [1.0]


def test_rank_multiple_groups_single_element_each():
    df = pd.DataFrame(
        {
            "grp": ["a", "b", "c"],
            "val": [100, 200, 300],
        }
    )
    result = rank(df.copy(), metric="val", group_by="grp")
    assert result["rank"].tolist() == [1.0, 1.0, 1.0]


def test_rank_nan_metric_values():
    df = pd.DataFrame(
        {
            "grp": ["x", "x", "x"],
            "val": [10.0, np.nan, 30.0],
        }
    )
    result = rank(df.copy(), metric="val", group_by="grp")
    assert result["rank"].iloc[0] == 0.5
    assert np.isnan(result["rank"].iloc[1])
    assert result["rank"].iloc[2] == 1.0
