"""Google BigQuery tools backed by the shared read-only Google Cloud connection."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Literal

from google.api_core.exceptions import BadRequest, GoogleAPIError

from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.credentials.manager import CredentialsManager  # noqa: TC001  # resolved by tool contract introspection
from mindroom.custom_tools.google_service import GoogleCloudToolkit, matches_google_function
from mindroom.oauth.google import google_cloud_oauth_provider
from mindroom.tool_system.native_helpers import reject_unexpected_args, require_enabled_action, restrict_actions

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = ["GoogleBigQueryTools"]

_SERVICE_NAME = "Google BigQuery"
_BigQueryInspectAction = Literal["list_tables", "describe_table"]
_INSPECT_ACTION_FIELDS: dict[str, str] = {
    "list_tables": "",
    "describe_table": "table_id",
}
_READ_ONLY_ERROR = "Only a single read-only SELECT query is allowed"
_MAX_ERROR_DETAIL = 500
_DEFAULT_MAX_ROWS = 100
_MAX_ROWS_LIMIT = 1000
# api_core prefixes REST errors with the request, as in `POST https://bigquery.googleapis.com/...?prettyPrint=false: `.
_REST_REQUEST_PREFIX = re.compile(r"\A[A-Z]+ \S+: ")
# A query may open with parentheses, as in `(SELECT 1) UNION ALL (SELECT 2)`, but must start with SELECT or WITH.
_READ_ONLY_START = re.compile(r"[\s(]*(select|with)\b", re.IGNORECASE)
_MAX_STRING_PREFIX = 2
# The SQL lexer ends a single-line comment at either kind of line break.
_LINE_END = re.compile(r"[\r\n]")


def _has_raw_prefix(sql: str, index: int) -> bool:
    """Return whether the quote at index opens a raw string (an r, rb or br prefix)."""
    start = index
    while start > 0 and index - start < _MAX_STRING_PREFIX and sql[start - 1].isalpha():
        start -= 1
    if start > 0 and (sql[start - 1].isalnum() or sql[start - 1] == "_"):
        return False
    return sql[start:index].lower() in {"r", "rb", "br"}


def _skip_quoted(sql: str, index: int) -> int | None:
    """Return the index after the quoted token starting at index, or None if unterminated or ambiguous.

    A backslash before a quote is ambiguous inside raw strings and backtick identifiers, because the
    SQL lexer and a literal reading disagree about where the token ends, so such SQL is refused.
    """
    quote = sql[index]
    delimiter = quote * 3 if quote != "`" and sql.startswith(quote * 3, index) else quote
    literal_backslash = quote == "`" or _has_raw_prefix(sql, index)
    position = index + len(delimiter)
    while position < len(sql):
        if sql[position] == "\\":
            if literal_backslash and sql[position + 1 : position + 2] == quote:
                return None
            position += 2
        elif sql.startswith(delimiter, position):
            return position + len(delimiter)
        else:
            position += 1
    return None


def _statement_text(sql: str) -> str | None:
    """Return sql with comments and quoted tokens blanked, or None if a token is unterminated."""
    pieces: list[str] = []
    index = 0
    while index < len(sql):
        char = sql[index]
        if char in {"'", '"', "`"}:
            end = _skip_quoted(sql, index)
            if end is None:
                return None
            pieces.append(" ")
            index = end
        elif sql.startswith("--", index) or char == "#":
            line_end = _LINE_END.search(sql, index)
            index = len(sql) if line_end is None else line_end.end()
            pieces.append(" ")
        elif sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            if end == -1:
                return None
            index = end + 2
            pieces.append(" ")
        else:
            pieces.append(char)
            index += 1
    return "".join(pieces)


def _is_read_only_select(sql: str) -> bool:
    """Return whether sql is exactly one statement starting with SELECT or WITH, optionally inside parentheses."""
    text = _statement_text(sql)
    if text is None:
        return False
    body = text.strip()
    if body.endswith(";"):
        body = body[:-1].rstrip()
    if not body or ";" in body:
        return False
    return _READ_ONLY_START.match(body) is not None


class GoogleBigQueryTools(GoogleCloudToolkit):
    """List tables, describe schemas, and run read-only SQL in one BigQuery dataset."""

    _oauth_provider = google_cloud_oauth_provider()
    _oauth_tool_name = "google_bigquery"

    def __init__(
        self,
        *,
        dataset: str,
        project: str,
        location: str,
        runtime_paths: RuntimePaths,
        credentials_manager: CredentialsManager | None = None,
        worker_target: ResolvedWorkerTarget | None = None,
        runtime_config: Config | None = None,
        list_tables: bool = True,
        describe_table: bool = True,
        run_sql_query: bool = True,
        all: bool = False,  # noqa: A002
        max_rows: int = _DEFAULT_MAX_ROWS,
        **kwargs: Any,  # noqa: ANN401
    ) -> None:
        self.dataset = dataset
        self.project = project
        self.location = location
        if not isinstance(max_rows, int) or not 1 <= max_rows <= _MAX_ROWS_LIMIT:
            msg = f"Google BigQuery max_rows must be a whole number between 1 and {_MAX_ROWS_LIMIT}"
            raise ValueError(msg)
        self.max_rows = max_rows
        inspect_actions: list[_BigQueryInspectAction] = []
        if all or list_tables:
            inspect_actions.append("list_tables")
        if all or describe_table:
            inspect_actions.append("describe_table")
        self._inspect_actions: tuple[_BigQueryInspectAction, ...] = tuple(inspect_actions)

        tools: list[Any] = []
        if self._inspect_actions:
            tools.append(self.google_bigquery_inspect)
        if all or run_sql_query:
            tools.append(self.google_bigquery_run_sql_query)
        super().__init__(
            name="google_bigquery",
            tools=tools,
            runtime_paths=runtime_paths,
            credentials_manager=credentials_manager,
            worker_target=worker_target,
            runtime_config=runtime_config,
            **kwargs,
        )

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Restrict ``google_bigquery_inspect`` actions and parameters to enabled actions."""
        if matches_google_function(function.name, "google_bigquery_inspect"):
            return restrict_actions(function, self._inspect_actions, action_fields=_INSPECT_ACTION_FIELDS)
        return function

    def _client(self) -> Any:  # noqa: ANN401
        from google.cloud import bigquery  # noqa: PLC0415

        return self._google_cloud_client(
            "bigquery",
            lambda credentials: bigquery.Client(project=self.project, credentials=credentials, location=self.location),
        )

    def google_bigquery_inspect(
        self,
        action: _BigQueryInspectAction,
        table_id: str | None = None,
    ) -> str:
        """Inspect tables and schemas in the configured BigQuery dataset as JSON.

        - `list_tables`: List table IDs in the dataset.
        - `describe_table`: Describe `table_id` (table description and column names, types, modes, descriptions).
        """
        if (
            error := require_enabled_action(action, self._inspect_actions)
            or reject_unexpected_args(action, _INSPECT_ACTION_FIELDS, {"table_id": table_id is not None})
        ) is not None:
            return json.dumps({"error": error})
        if action == "list_tables":
            return self._list_tables()
        return self._describe_table(table_id)

    def _list_tables(self) -> str:
        try:
            tables = self._client().list_tables(f"{self.project}.{self.dataset}")
            return json.dumps({"tables": [table.table_id for table in tables]})
        except GoogleAPIError as exc:
            return self._google_cloud_error_result(_SERVICE_NAME, "list_tables", exc)

    def _describe_table(self, table_id: str | None) -> str:
        if not table_id or not table_id.strip():
            return json.dumps({"error": "table_id is required for action='describe_table'."})
        # google-cloud-bigquery 3.47 reads `project.dataset.a.b` as dataset `dataset.a`, so a dotted name is refused here.
        if "." in table_id:
            return json.dumps({"error": "Invalid table_id"})
        client = self._client()
        try:
            table = client.get_table(f"{self.project}.{self.dataset}.{table_id}")
        except ValueError:
            # The client library rejects a table ID that does not parse as a single table name.
            return json.dumps({"error": "Invalid table_id"})
        except GoogleAPIError as exc:
            # GoogleAPIError also covers RetryError, whose text can carry provider messages.
            return self._google_cloud_error_result(_SERVICE_NAME, "describe_table", exc)
        columns = [
            {"name": field.name, "type": field.field_type, "mode": field.mode, "description": field.description}
            for field in table.schema
        ]
        return json.dumps({"table_description": table.description or "", "columns": columns})

    def google_bigquery_run_sql_query(self, query: str) -> str:
        """Run one read-only GoogleSQL SELECT query; unqualified tables resolve in the configured dataset.

        Args:
            query: A single SELECT or WITH statement.

        Returns:
            JSON with columns, at most max_rows rows, and whether more rows were available.

        """
        if not _is_read_only_select(query):
            return json.dumps({"error": _READ_ONLY_ERROR})
        from google.cloud import bigquery  # noqa: PLC0415

        job_config = bigquery.QueryJobConfig(default_dataset=f"{self.project}.{self.dataset}")
        try:
            rows = self._client().query_and_wait(
                query,
                job_config=job_config,
                location=self.location,
                max_results=self.max_rows + 1,
            )
            columns = [field.name for field in rows.schema]
            records = [dict(row) for row in rows]
        except BadRequest as exc:
            # The message describes the requester's own SQL and data, which this tool already returns.
            detail = _REST_REQUEST_PREFIX.sub("", str(exc.message), count=1)[:_MAX_ERROR_DETAIL]
            return json.dumps({"error": f"{_SERVICE_NAME} request failed (HTTP {exc.code}): {detail}"})
        except GoogleAPIError as exc:
            return self._google_cloud_error_result(_SERVICE_NAME, "google_bigquery_run_sql_query", exc)
        truncated = len(records) > self.max_rows
        return json.dumps(
            {"columns": columns, "rows": records[: self.max_rows], "truncated": truncated},
            default=str,
        )
