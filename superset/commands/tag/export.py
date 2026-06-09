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
# isort:skip_file


from typing import Any, Callable, List, Optional, Union
from collections.abc import Iterator

import yaml
from superset.commands.chart.exceptions import ChartNotFoundError
from superset.commands.dashboard.exceptions import DashboardNotFoundError
from superset.daos.chart import ChartDAO
from superset.daos.dashboard import DashboardDAO
from superset.extensions import feature_flag_manager
from superset.tags.models import TagType
from superset.commands.tag.exceptions import TagNotFoundError


# pylint: disable=too-few-public-methods
class ExportTagsCommand:
    not_found = TagNotFoundError

    @staticmethod
    def _file_name() -> str:
        # Use the model to determine the filename
        return "tags.yaml"

    @staticmethod
    def _merge_tags(
        dashboard_tags: List[dict[str, Any]], chart_tags: List[dict[str, Any]]
    ) -> List[dict[str, Any]]:
        # Create a dictionary to prevent duplicates based on tag name
        tags_dict = {tag["tag_name"]: tag for tag in dashboard_tags}

        # Add chart tags, preserving unique tag names
        for tag in chart_tags:
            if tag["tag_name"] not in tags_dict:
                tags_dict[tag["tag_name"]] = tag

        # Return merged tags as a list
        return list(tags_dict.values())

    @staticmethod
    def _get_dashboard_tags(
        dashboard_ids: List[Union[int, str]],
    ) -> List[dict[str, Any]]:
        tags: List[dict[str, Any]] = []
        for dashboard_id in dashboard_ids:
            dashboard = DashboardDAO.find_by_id(dashboard_id)
            if dashboard is None:
                raise DashboardNotFoundError(str(dashboard_id))
            obj_tags = dashboard.tags if hasattr(dashboard, "tags") else []
            tags.extend(
                {"tag_name": tag.name, "description": tag.description}
                for tag in obj_tags
                if tag.type == TagType.custom
            )
        return tags

    @staticmethod
    def _get_chart_tags(
        chart_ids: List[Union[int, str]],
    ) -> List[dict[str, Any]]:
        tags: List[dict[str, Any]] = []
        for chart_id in chart_ids:
            chart = ChartDAO.find_by_id(chart_id)
            if chart is None:
                raise ChartNotFoundError()
            obj_tags = chart.tags if hasattr(chart, "tags") else []
            tags.extend(
                {"tag_name": tag.name, "description": tag.description}
                for tag in obj_tags
                if "type:" not in tag.name and "owner:" not in tag.name
            )
        return tags

    @staticmethod
    def _file_content(
        dashboard_ids: Optional[Union[int, List[Union[int, str]]]] = None,
        chart_ids: Optional[Union[int, List[Union[int, str]]]] = None,
    ) -> str:
        dashboard_tags: List[dict[str, Any]] = []
        chart_tags: List[dict[str, Any]] = []

        if dashboard_ids:
            if isinstance(dashboard_ids, int):
                dashboard_ids = [dashboard_ids]
            dashboard_tags = ExportTagsCommand._get_dashboard_tags(dashboard_ids)

        if chart_ids:
            if isinstance(chart_ids, int):
                chart_ids = [chart_ids]
            chart_tags = ExportTagsCommand._get_chart_tags(chart_ids)

        merged_tags = ExportTagsCommand._merge_tags(dashboard_tags, chart_tags)
        payload: dict[str, list[dict[str, Any]]] = {"tags": merged_tags}
        return yaml.safe_dump(payload, sort_keys=False)

    @staticmethod
    def export(
        dashboard_ids: Optional[Union[int, List[Union[int, str]]]] = None,
        chart_ids: Optional[Union[int, List[Union[int, str]]]] = None,
    ) -> Iterator[tuple[str, Callable[[], str]]]:
        if not feature_flag_manager.is_feature_enabled("TAGGING_SYSTEM"):
            return

        yield (
            ExportTagsCommand._file_name(),
            lambda: ExportTagsCommand._file_content(dashboard_ids, chart_ids),
        )
