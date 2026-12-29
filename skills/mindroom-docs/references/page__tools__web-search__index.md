# Web Search

Use these tools to give agents general web search, news search, answer-style search APIs, Google- or Baidu-oriented results, or a self-hosted SearXNG backend.

## Tools On This Page

| Tool | Needs | Best for |
| --- | --- | --- |
| [`duckduckgo`] | Nothing | Lowest-friction web and news search. |
| [`googlesearch`] | Nothing | Web and news search that asks for the Google engine first. |
| [`baidusearch`] | Nothing | Baidu-indexed and Chinese-language results. |
| [`tavily`] | API key | Current-information search with an optional synthesized answer, a compact context mode, and URL extraction. |
| [`exa`] | API key | Research: domain and date filters, page contents, similar-page lookup, answers, and long-running research tasks. |
| [`serpapi`] | API key | Paid Google and YouTube results. |
| [`serper`] | API key | Paid Google web, news, and Scholar results plus a webpage scrape call. |
| [`searxng`] | Your SearXNG `host` | Self-hosted search, including image, IT, map, music, science, news, and video categories. |
| [`linkup`] | API key | Raw results or a sourced answer from one call. |
| [`tinyfish`] | API key | Ranked web results from TinySearch and pages read as Markdown with TinyFetch. |
| [`searchapi`] | API key | Paid Google web and Google News results trimmed to title, link, snippet, date, and site. |

## Setup

Add the tool to an agent's `tools` list; see [Per-Agent Tool Configuration](https://docs.mindroom.chat/tools/#per-agent-tool-configuration) for inline options and `include_tools`/`exclude_tools`.
`duckduckgo`, `googlesearch`, and `baidusearch` work without any setup.
`searxng` needs only a reachable `host` URL.
The API-backed tools need an `api_key`, set through the dashboard or credential store (see [Security Restrictions](https://docs.mindroom.chat/tools/#security-restrictions)).
Each API-backed tool also reads its key from the environment when no `api_key` is stored:

| Tool | Environment variable |
| --- | --- |
| `tavily` | `TAVILY_API_KEY` (and `TAVILY_API_BASE_URL` for `api_base_url`) |
| `exa` | `EXA_API_KEY` |
| `serpapi` | `SERP_API_KEY` |
| `serper` | `SERPER_API_KEY` |
| `linkup` | `LINKUP_API_KEY` |
| `tinyfish` | `TINYFISH_API_KEY` |
| `searchapi` | `SEARCHAPI_API_KEY` |

Missing Python dependencies install on first use; see [Automatic Dependency Installation](https://docs.mindroom.chat/tools/#automatic-dependency-installation).
Every toolkit that has an `all` option enables all of its functions when `all: true`, regardless of the individual `enable_*` flags, except that [`tavily`] still provides only one search function.

## [`duckduckgo`]

`duckduckgo` searches the web and news through DuckDuckGo with no API key.
It provides `duckduckgo_search(query, action, max_results=None)` with actions `web` and `news`, returning DDGS results as JSON.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `enable_search` | `boolean` | `true` | Enable `action="web"`. |
| `enable_news` | `boolean` | `true` | Enable `action="news"`. |
| `modifier` | `text` | `null` | Text prepended to every `duckduckgo_search()` query, for example `site:docs.example.com`. |
| `fixed_max_results` | `number` | `null` | Result count for every call, replacing the per-call `max_results`. |
| `timelimit` | `text` | `null` | Age filter: `d`, `w`, `m`, or `y`. |
| `region` | `text` | `null` | DDGS region code, such as `us-en`. |
| `backend` | `text` | `duckduckgo` | DDGS backend override. |
| `proxy` | `url` | `null` | Proxy for search requests. |
| `timeout` | `number` | `10` | Request timeout in seconds. |
| `verify_ssl` | `boolean` | `true` | Verify TLS certificates. |

```yaml
agents:
  researcher:
    tools:
      - duckduckgo:
          fixed_max_results: 8
          timelimit: w
```

## [`googlesearch`]

`googlesearch` provides `google_search(query, action, max_results=None)` with the same `web` and `news` actions, options, and output as [`duckduckgo`], except that it has no `backend` option and requests the Google engine.
It is not an official Google API.
DDGS currently falls back to automatic engine selection for Google requests, so results and ranking are not guaranteed to come from Google.
Use [`serper`] or [`serpapi`] when you need real Google results.

```yaml
agents:
  researcher:
    tools:
      - googlesearch:
          modifier: site:docs.mindroom.chat
          fixed_max_results: 6
```

## [`baidusearch`]

`baidusearch` provides `baidu_search(query, max_results=5, language="zh")`, which returns a JSON array of results with `title`, `url`, `abstract`, and `rank`.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `enable_baidu_search` | `boolean` | `true` | Enable `baidu_search()`. |
| `all` | `boolean` | `false` | Enable all functions. |
| `fixed_max_results` | `number` | `null` | Result count for every call, replacing the per-call `max_results`. |
| `fixed_language` | `text` | `null` | Replaces the per-call `language`; has no effect on results. |
| `headers` | `password` | `null` | Has no effect. |
| `proxy` | `url` | `null` | Has no effect. |
| `timeout` | `number` | `10` | Has no effect. |
| `debug` | `boolean` | `false` | Has no effect. |

Only the query and result count reach Baidu, so `language`, `fixed_language`, `headers`, `proxy`, `timeout`, and `debug` do not change the search.

```yaml
agents:
  cn_research:
    tools:
      - baidusearch:
          fixed_max_results: 8
```

## [`tavily`]

`tavily` searches current information through the Tavily API and can extract page content from URLs.
It provides one search function, `tavily_search(query, max_results=5)` by default or `tavily_search_context(query)` when `enable_search_context: true`, plus `tavily_extract(urls)` when `enable_extract: true`.
`tavily_search()` returns results and, with `include_answer`, a synthesized answer, as Markdown or JSON according to `format`.
`tavily_search_context()` returns one compact context block instead of a result list.
`tavily_extract()` accepts one URL or a comma-separated list and returns page content as Markdown or plain text according to `extract_format`.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | Tavily API key; required unless `TAVILY_API_KEY` is set. |
| `api_base_url` | `url` | `null` | API base URL override. |
| `enable_search` | `boolean` | `true` | Enable the search function. |
| `enable_search_context` | `boolean` | `false` | Provide `tavily_search_context()` instead of `tavily_search()`. |
| `enable_extract` | `boolean` | `false` | Enable `tavily_extract()`. |
| `all` | `boolean` | `false` | Enable search and `tavily_extract()`; `enable_search_context` still selects the search function. |
| `max_tokens` | `number` | `6000` | Output budget for search results and context mode. |
| `include_answer` | `boolean` | `true` | Include Tavily's answer in search output. |
| `search_depth` | `text` | `advanced` | `basic`, `advanced`, `fast`, or `ultra-fast`. |
| `format` | `text` | `markdown` | Search output format: `markdown` or `json`. |
| `topic` | `text` | `null` | Search category: `general`, `news`, or `finance`. |
| `time_range` | `text` | `null` | `day`, `week`, `month`, or `year` (or `d`, `w`, `m`, `y`). |
| `start_date` | `text` | `null` | Only results published after this date (`YYYY-MM-DD`). |
| `end_date` | `text` | `null` | Only results published before this date (`YYYY-MM-DD`). |
| `days` | `number` | `null` | Days back to include; `news` topic only. |
| `include_domains` | `string[]` | `null` | Restrict results to these domains. |
| `exclude_domains` | `string[]` | `null` | Exclude these domains. |
| `country` | `text` | `null` | Boost results from this country, such as `united states`. |
| `auto_parameters` | `boolean` | `false` | Let Tavily tune search parameters; explicitly set options take precedence. |
| `chunks_per_source` | `number` | `null` | Content chunks per source, `1` to `3`; `advanced` depth only. |
| `extract_depth` | `text` | `basic` | `basic` or `advanced`. |
| `extract_format` | `text` | `markdown` | `markdown` or `text`. |
| `extract_timeout` | `number` | `null` | Extraction timeout in seconds. |
| `include_images` | `boolean` | `false` | Requests images from Tavily during extraction, but the returned content does not include them. |
| `include_favicon` | `boolean` | `false` | Requests favicons from Tavily during extraction, but the returned content does not include them. |

The filters from `topic` through `chunks_per_source` apply only to `tavily_search()`, not to context mode.

```yaml
agents:
  newsdesk:
    tools:
      - tavily:
          enable_extract: true
          topic: news
          time_range: week
```

## [`exa`]

`exa` is the research-oriented search toolkit.
It provides `exa_lookup(action, query=None, url=None, urls=None, num_results=None, category=None, text=None)` (`search`, `contents`, `similar`, `answer`) and, only when `enable_research: true`, the long-running `exa_research(instructions, output_schema=None)`.
Search results include title, author, published date, URL, and page text truncated to `text_length_limit`.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | Exa API key; required unless `EXA_API_KEY` is set. |
| `enable_search` | `boolean` | `true` | Enable `exa_lookup(action="search")`. |
| `enable_get_contents` | `boolean` | `true` | Enable `exa_lookup(action="contents")`. |
| `enable_find_similar` | `boolean` | `true` | Enable `exa_lookup(action="similar")`. |
| `enable_answer` | `boolean` | `true` | Enable `exa_lookup(action="answer")`. |
| `enable_research` | `boolean` | `false` | Enable `exa_research()`. |
| `all` | `boolean` | `false` | Enable all functions. |
| `text` | `boolean` | `true` | Include page text in results. |
| `text_length_limit` | `number` | `1000` | Maximum text length per result. |
| `summary` | `boolean` | `false` | Request result summaries. |
| `num_results` | `number` | `null` | Result count for every call, replacing the per-call `num_results`. |
| `type` | `text` | `null` | Exa search mode, such as `auto`. |
| `category` | `text` | `null` | Content category, such as `news`; replaces the per-call `category`. |
| `include_domains` | `string[]` | `null` | Domain allowlist. |
| `exclude_domains` | `string[]` | `null` | Domain denylist. |
| `include_text` | `string[]` | `null` | Text every result must contain; Exa takes a list of one string of at most five words. |
| `exclude_text` | `string[]` | `null` | Text no result may contain; Exa takes a list of one string of at most five words. |
| `user_location` | `text` | `null` | Two-letter country code that localizes `exa_lookup(action="search")` results. |
| `moderation` | `boolean` | `null` | Filter unsafe content from `exa_lookup(action="search")` results. |
| `highlights` | `boolean` | `false` | Add the most relevant snippets of each page to results. |
| `start_published_date` | `text` | `null` | Earliest publication date, ISO 8601. |
| `end_published_date` | `text` | `null` | Latest publication date, ISO 8601. |
| `start_crawl_date` | `text` | `null` | Deprecated; Exa ignores it. |
| `end_crawl_date` | `text` | `null` | Deprecated; Exa ignores it. |
| `livecrawl` | `text` | `null` | Live-crawl mode such as `always`, `fallback`, or `never`, deprecated by Exa. Unset sends none; a saved value, `always` included, now takes effect. |
| `model` | `text` | `null` | Model for `exa_lookup(action="answer")` only: `exa` or `exa-pro`. |
| `research_model` | `text` | `exa-research` | Model for `exa_research()` only: `exa-research` or `exa-research-pro`. |
| `timeout` | `number` | `30` | API timeout in seconds. |
| `show_results` | `boolean` | `false` | Log raw parsed results. |

Publication-date filters cannot be combined with the `company` and `people` categories.

```yaml
agents:
  analyst:
    tools:
      - exa:
          enable_research: true
          type: auto
          category: news
          include_domains:
            - matrix.org
            - element.io
```

## [`serpapi`]

`serpapi` provides `serpapi_search_google(query, num_results=10)` and, when enabled, `serpapi_search_youtube(query)` through SerpApi.
`serpapi_search_google()` returns organic results plus recipes, shopping, knowledge graph, and related questions.
`serpapi_search_youtube()` returns video, movie, and channel results.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | SerpApi key; required unless `SERP_API_KEY` is set. |
| `enable_search_google` | `boolean` | `true` | Enable `serpapi_search_google()`. |
| `enable_search_youtube` | `boolean` | `false` | Enable `serpapi_search_youtube()`. |
| `all` | `boolean` | `false` | Enable all functions. |

```yaml
agents:
  researcher:
    tools:
      - serpapi:
          enable_search_youtube: true
```

## [`serper`]

`serper` provides `serper(action, query=None, url=None, num_results=None, markdown=None)` (`web`, `news`, `scholar`, `scrape`) through the Serper API.
All actions return Serper's raw JSON, and `serper(action="scrape", url=..., markdown=True)` also requests the page as Markdown.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | Serper API key; required unless `SERPER_API_KEY` is set. |
| `location` | `text` | `us` | Google country code (`gl`) for all searches. |
| `language` | `text` | `en` | Google language code (`hl`) for all searches. |
| `num_results` | `number` | `10` | Default result count when a call does not pass one. |
| `date_range` | `text` | `null` | Google date filter (`tbs`) for all searches, such as `qdr:w`. |
| `enable_search` | `boolean` | `true` | Enable `serper(action="web")`. |
| `enable_search_news` | `boolean` | `true` | Enable `serper(action="news")`. |
| `enable_search_scholar` | `boolean` | `true` | Enable `serper(action="scholar")`. |
| `enable_scrape_webpage` | `boolean` | `true` | Enable `serper(action="scrape")`. |
| `all` | `boolean` | `false` | Enable all functions. |
| `timeout` | `number` | `30` | Request timeout in seconds. |

```yaml
agents:
  analyst:
    tools:
      - serper:
          location: de
          language: de
          enable_scrape_webpage: false
```

## [`searxng`]

`searxng` searches through your own SearXNG instance.
It provides `searxng_search(query, category=None, max_results=5)`, supporting general web search (when `category` is omitted) or the `images`, `it`, `map`, `music`, `news`, `science`, and `videos` categories.
The instance must allow JSON output (`json` in SearXNG's `search.formats`).

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `host` | `url` | required | Instance root URL, such as `https://search.example.com`, not a `/search` URL. |
| `engines` | `string[]` | `[]` | Restrict searches to these SearXNG engines. |
| `fixed_max_results` | `number` | `null` | Result count for every call, replacing the per-call `max_results`. |
| `timeout` | `number` | `30` | Request timeout in seconds. |

The tool sends no credentials, so put any authentication or access policy at the network or reverse-proxy layer.

```yaml
agents:
  privacy_research:
    tools:
      - searxng:
          host: https://search.example.com
          engines:
            - duckduckgo
            - wikipedia
```

## [`linkup`]

`linkup` provides `linkup_search(query, depth=None, output_type=None)`, which returns Linkup's response as a result list or a sourced answer.
The configured `depth` and `output_type` apply when a call does not pass its own.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | Linkup API key; required unless `LINKUP_API_KEY` is set. |
| `depth` | `text` | `standard` | `standard` or `deep`. |
| `output_type` | `text` | `searchResults` | `searchResults` or `sourcedAnswer`. |
| `enable_web_search_with_linkup` | `boolean` | `true` | Enable `linkup_search()`. |
| `all` | `boolean` | `false` | Enable all functions. |

```yaml
agents:
  briefings:
    tools:
      - linkup:
          depth: deep
          output_type: sourcedAnswer
```

## [`tinyfish`]

`tinyfish` provides `tinyfish(action, query=None, location=None, language=None, urls=None)` (`search`, `fetch`) on one TinyFish API key.
`tinyfish(action="search", query=...)` uses TinySearch and returns JSON results with `position`, `title`, `url`, `snippet`, `site_name`, and `date` when known.
A call that passes `location` or `language` uses only its own values; with neither set anywhere, results are for the US in English.
`tinyfish(action="fetch", urls=[...])` uses TinyFetch to read 1 to 10 URLs per call as Markdown and returns JSON `pages` plus `errors` for URLs it could not read, with TinyFetch's reason (such as `page_not_found` or `bot_blocked`).
Queries and fetched URLs are sent to TinyFish's API and are subject to TinyFish's terms, so do not pass private URLs or URLs that carry credentials or tokens.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | TinyFish API key; required unless `TINYFISH_API_KEY` is set. |
| `location` | `text` | `null` | Default two-letter country code for searches, such as `US`. |
| `language` | `text` | `null` | Default two-letter language code for searches, such as `en`. |
| `max_content_length` | `number` | `20000` | Characters kept per fetched page; values below 1 count as 1. |
| `timeout` | `number` | `60` | Request timeout in seconds; values below 5 count as 5. |
| `enable_search` | `boolean` | `true` | Enable `tinyfish(action="search")`. |
| `enable_fetch` | `boolean` | `true` | Enable `tinyfish(action="fetch")`. |
| `all` | `boolean` | `false` | Enable all functions. |

```yaml
agents:
  researcher:
    tools:
      - tinyfish:
          location: GB
```

## [`searchapi`]

`searchapi` provides `searchapi(action, query=None, num_results=None, time_period=None)` (`web`, `news`) through the SearchApi API.
`searchapi(action="web", query=...)` returns Google web results and `searchapi(action="news", query=...)` returns Google News results, each as JSON `results` with `position`, `title`, `link`, `snippet`, `date`, and `site` when known.
One call returns one Google page, so `num_results` is 1 to 10 and the answer says when Google returned fewer.
Some `link` values are Google redirect URLs; `site` names the publisher by domain or by name, so filter or cite by `site` rather than by `link`.
Queries are sent to SearchApi's API and are subject to SearchApi's terms.

| Option | Type | Default | Notes |
| --- | --- | --- | --- |
| `api_key` | `password` | `null` | SearchApi API key; required unless `SEARCHAPI_API_KEY` is set. |
| `location` | `text` | `null` | Google country code (`gl`) for all searches, such as `br`; unset means Google's default. |
| `language` | `text` | `null` | Google interface language (`hl`) for all searches, such as `en` or `pt-br`; a locale such as `en-GB` maps to its language, and an unsupported value makes every search fail with an error. |
| `num_results` | `number` | `10` | Default result count when a call does not pass one; values outside 1 to 10 count as the nearest limit. |
| `time_period` | `text` | `null` | Default date filter for all searches: `last_hour`, `last_day`, `last_week`, `last_month`, or `last_year`. |
| `enable_search` | `boolean` | `true` | Enable `searchapi(action="web")`. |
| `enable_search_news` | `boolean` | `true` | Enable `searchapi(action="news")`. |
| `all` | `boolean` | `false` | Enable all functions. |
| `timeout` | `number` | `30` | Request timeout in seconds; values below 5 count as 5. |

```yaml
agents:
  analyst:
    tools:
      - searchapi:
          location: br
          language: pt-br
          time_period: last_year
```

## Related Docs

- [Tools Overview](https://docs.mindroom.chat/tools/)
- [Research Sources](https://docs.mindroom.chat/tools/research-sources/)
- [Web Scraping & Browser](https://docs.mindroom.chat/tools/web-scraping-and-browser/)
