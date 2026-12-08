<!--
SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Changelog
All notable changes to this project will be documented in this file.

## [1.10.0] - 2026-12-07

NVIDIA NeMo Agent Toolkit has reached end of life. The project no longer accepts contributions or receives updates.

### 🚨 Breaking Changes
* remove(core): drop the unused url_join utility by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2256
* fix(core): stop parsing environment variable values as YAML text by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2325
* fix(fastapi): send a mid-stream workflow failure as an SSE error event by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2458
* Upgrade dependencies and retire the Ragas integration by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2357
### ✨ New Features
* Add OTel exporter for weave + example config by @zbirenbaum in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1827
* feat(fastapi): cap step payloads and optimize token streaming by @sankhyanreyansh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2179
* Trace middleware, guardrails and rail LLM calls by @armstrongsam25 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2288
* feat(eval): keep finished items on disk and resume an interrupted nat eval by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2394
* feat(retry): wait for the provider's Retry-After before retrying by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2450
### 🔧 Improvements
* tests: share the structured streaming-chunk fixture across defense middleware tests by @ColinM-sys in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2340
* enhancement: make FastAPI session concurrency configurable by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2436
* fix(deps): unblock patched Pillow and LiteLLM by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2491
* Update UI submodule to latest upstream main by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2496
* fix(deps): enforce patched pip, Transformers, and protobuf versions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2498
* fix(strands_demo): use a live Bedrock model in example configs by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2562
### 🐛 Bug Fixes
* fix(core): support zero-argument functions by @mikemikimike in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2191
* fix(langchain): support Windows graph paths by @mikemikimike in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2192
* fix(core): do not expand ${VAR} references a second time inside env values by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2242
* fix: close workflow-owned file logging handlers by @1fanwang in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2240
* fix: wake all producer-consumer queue waiters on close by @deepujain in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2239
* fix(middleware): Guard the last user message of chat requests by @Shubham-Padkonde in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2237
* fix(security): analyze defense middleware stream chunks as text by @CodeAlex52 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2236
* fix(core): isolate retry context per call chain instead of per instance by @AmirF194 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2178
* fix: Preserve optional defaults in ADK tool signatures by @mikemikimike in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2186
* fix: recover ReAct payload from empty/think-wrapped thoughts (#1611) by @cestercian in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2227
* fix: respect do_auto_retry in LLM, embedder, and memory framework adapters by @pranaysb in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2215
* Fix truncate_string exceeding max_length for small limits by @AnishPatel526 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2221
* fix(core): support union types in DecomposedType.is_instance by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2225
* fix(core): report the full field path in config validation errors by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2249
* Fix evaluation with a null dataset filter by @LittleYier in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2251
* fix(opentelemetry): support authentication on the MLflow telemetry exporter by @deepujain in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2246
* fix(core): return NotImplemented from HashableBaseModel comparisons with other types by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2244
* fix(cli): keep object store config defaults for options left unset by @dfedoryshchev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2253
* fix(core): let TypeConverter return a converted None by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2255
* fix(core): return the last yielded value from a sync generator in ainvoke_any by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2257
* fix(observability): write file exporter traces as UTF-8 by @MohammedAlkindi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2259
* fix(core): reject an empty messages list in ChatRequest by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2262
* fix(core): dump pydantic tool inputs and keep empty input messages in the ATIF converter by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2263
* fix(core): give a Span created without a context a default SpanContext by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2265
* fix(core): raise a clear error for empty or non-mapping config files by @iarjunganesh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2270
* fix(langchain): parse JSON ReAct actions instead of accepting them as final answers by @CodeAlex52 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2275
* fix(observability): round a float second to the nearest nanosecond by @SashaMIT in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2279
* fix(langchain): keep verify_ssl out of Dynamo ChatOpenAI kwargs by @MohammedAlkindi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2284
* fix(eval): fail only the timed-out item in remote evaluation by @MohammedAlkindi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2285
* Preserve queue wakeup handoff when a waiter is cancelled by @sylvesterkaczmarek in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2290
* fix(core): stop reactive observers and subjects after errors by @iarjunganesh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2292
* fix(tool-calling-agent): report token usage on streamed chat completions by @cagyirey in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2287
* fix(mcp): support non-string and reserved-name enum values by @MohammedAlkindi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2286
* fix(core): make remove_r1_think_tags actually remove think blocks by @PerryLink in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2293
* fix(core): scope CacheMiddleware entries to the calling function by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2295
* fix(core): handle typing.Union return types in TypeConverter by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2297
* fix(core): raise TimeoutMiddleware timeouts only for its own deadline by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2299
* fix(data-flywheel): pass the Elasticsearch password as a plain string by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2301
* fix(opentelemetry): pass resource_attributes to the Langfuse, LangSmith and Patronus exporters by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2303
* fix(eval): ignore items without steps when computing total runtime by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2305
* fix(crewai): pair profiler end events with their start events by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2307
* fix(core): preserve streaming retry exceptions on empty replay by @cestercian in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2226
* fix(security): render guardrails stream chunks as text instead of reprs by @CodeAlex52 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2308
* fix(core): match converter source types without raw isinstance by @CodeAlex52 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2310
* fix(rewoo): return the no-input message instead of crashing on it by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2312
* fix(rewoo): accept every ToolMessage content shape a tool can return by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2314
* fix(cli): accept a decimal --override for a setting written as an integer by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2327
* fix(bedrock): honor credentials_profile_name in the Strands and LlamaIndex clients by @ayeshachohan in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2318
* fix(eval): skip completed items with list outputs without crashing by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2320
* fix(langchain): stop writing a placeholder tool_call_id on tool messages by @amriksingh0786 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2323
* fix(eval): keep json dataset values as written by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2332
* fix(optimizer): pick the balanced Pareto trial in harmonic mode by @dfedoryshchev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2341
* fix(profiler): count only LLM_START events in get_common_prefixes by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2339
* fix(eval): pair LLM start and end events by UUID for the LLM latency by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2338
* fix(milvus): return every page from the iterator search by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2337
* fix(customizer): keep tool call ids on DPO prompt messages by @amriksingh0786 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2330
* fix(openpipe): send tool results as tool messages, not assistant turns by @amriksingh0786 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2329
* fix(eval): use output_dir for an output section without dir by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2344
* fix(cli): remove the ignored --db option from nat object-store mysql by @iarjunganesh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2349
* fix(mem0): keep run_id in the caller's memory item metadata by @iarjunganesh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2347
* fix(observability): resolve the OpenInference span kind from the configured span prefix by @Winoren in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2345
* fix(core): resolve union targets in DecomposedType.is_subtype by @CodeAlex52 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2309
* Pair profiler LLM latency events by UUID by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2354
* Write eval output when no evaluator returns a result by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2352
* fix(core): keep the event loop responsive during JobStore cleanup by @CrstalLi02 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2356
* fix(github): send get_issue label filters as one comma-separated value by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2359
* Keep explicit null for required MCP tool arguments by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2361
* fix(s3): respect the resolved region when creating buckets by @xili-ljs in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2373
* fix(mcp): resolve local $ref in MCP tool input schemas by @SergeevDmitry in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2375
* fix(router): prefer the longest branch name in the response by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2371
* fix(a365): keep auth_token when nat serve reloads the config by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2369
* fix(agents): stop agents at max_tool_calls / max_iterations by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2365
* fix(agents): honor two ignored options in per_user_react_agent by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2367
* fix(agents): stop ReAct from re-running a tool after a parsing failure by @hesam-shams in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2380
* fix(github): read commit and tag links in github_files_tool by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2382
* fix(mcp): accept tuple arrays in MCP tool input schemas by @Revinand in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2391
* fix(mcp): return the text of embedded resources from MCP tool calls by @SergeevDmitry in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2389
* Keep the pinned version and wheel paths in nat registry pull by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2387
* fix: publish the wheel that was just built in build_wheel by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2396
* fix(deps): declare packaging as a dependency of nvidia-nat-core by @WeAreResilience in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2392
* fix(server): keep the observability trace ID out of /generate/full answers by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2402
* fix(cli): match the generated config _type to the registered name by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2399
* fix(registry): stop blocking the event loop on subprocesses by @Sathwik-giddi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2273
* fix(agents): report the token usage the model reported by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2377
* fix(core): keep expanded credentials out of YAML error diagnostics by @kskszq in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2324
* fix(agents): use the configured description for the reasoning agent by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2404
* fix(adk): apply the retry and thinking options to ADK clients by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2406
* fix(llm): keep automatic retries when a thinking prompt is set by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2408
* fix(profiler): build prediction trie paths the way the runtime looks them up by @dfedoryshchev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2414
* fix(cli): make nat info channels --type filter the channel list by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2413
* fix(semantic_kernel): send the config's sampling options and max_retries by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2410
* fix(settings): keep registry channel tokens when saving settings by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2400
* fix(a2a): exit non-zero when a nat a2a client command fails by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2417
* fix(server): pass the text of content parts to str workflows by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2418
* fix(react_agent): name the model when the backend rejects an override by @WeAreResilience in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2428
* fix(cli): exit non-zero when nat workflow commands fail by @WeAreResilience in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2426
* fix(a2a): return the status message text for failed and input-required tasks by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2420
* fix(runtime): end the root workflow span when a run fails or is cancelled by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2422
* fix(github): run the since validator on GithubGetIssueModel by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2384
* fix(observability): mark the span of a function that raised as failed by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2424
* fix(mysql): build the object store when username or password is unset by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2431
* fix(core): handle cycles when clearing retry exception tracebacks by @iarjunganesh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2435
* fix(react_agent): stream the same answer as single_fn by @hesam-shams in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2433
* fix(mcp): alias MCP tool properties that pydantic cannot use as field names by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2442
* fix(crewai): keep verify_ssl out of crewai.LLM kwargs by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2440
* fix(mcp,fastmcp): match function groups in tool_names with the `__` separator by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2445
* fix(eval): skip blank lines in jsonl datasets by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2449
* fix(settings): let --config_file override saved channel settings by @PerryLink in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2452
* fix(observability): keep batching spans after the first run by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2454
* fix(builder): let MCP servers publish group functions without include by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2456
* fix(logging): let configured logging handlers receive records below the CLI log level by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2460
* fix(fastapi): drop intermediate steps queued after a failed stream closes its queue by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2462
* fix(bedrock): keep the "None" region out of the LangChain and LlamaIndex clients by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2464
* fix(agents): keep the word "observation" inside a ReAct action input by @alphasafal in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2467
* fix(cli): don't log expanded config when --override by @praann07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2443
* fix(tools): register every built-in tool when langchain-core is not installed by @Sonica-B in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2474
* fix(mcp): return a timezone-aware token expiry from the service account provider by @AkshayShah03 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2476
* fix(memmachine): pass user, agent and session ids as memory metadata by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2472
* Record only automatic_retries sleeps in test_retry_after by @Oussama-zbir in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2488
* fix(optimizer): pick the Optuna suggest method from low, high and step by @v0ropaev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2483
* fix(builder): move framework instrumentation into core so tracing works without nvidia-nat-profiler by @Somay-kousis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2469
* fix(strands): report cacheReadInputTokens as cached_tokens in the profiler by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2486
* Set `EvalOutputItem.error` when a custom evaluator fails on an item by @Oussama-zbir in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2479
* fix(cli): reject workflow names that are not valid Python package names by @akshat-lakhera in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2470
* fix(observability): overwrite the trace file once, not on every run by @dfedoryshchev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2480
* fix(eval): validate question columns and support non-string questions by @hardikkaurani in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2477
* fix(mcp): validate the token resource when no audience is configured by @playb0t in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2497
* feat(eval): surface evaluator error counts in EvalOutput and nat eval summary by @Oussama-zbir in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2495
* fix(react_agent): raise on truncated LLM output (finish_reason='length') by @WeAreResilience in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2519
* fix(app): treat a membership test on the state as a read of the key by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2513
* fix(app): order cycle nodes topologically in cycle_node_order by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2505
* fix(eval): reject empty datasets before size adjustment by @FOWEPJF255 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2494
* fix(customizer): skip DPO pairs with tied scores by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2517
* fix(core): read cached and reasoning tokens from nested usage details by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2523
* fix(app): keep the outgoing edges of partial and opaque nodes in the schedule by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2507
* fix(profiler): keep the LLM_START text in prefix span call nodes by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2500
* fix(atif): keep Anthropic and Gemini system prompts in ATOF conversion by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2502
* fix(api_server): use creation-time WebSocket message timestamps by @sarankumar1325 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2527
* fix(app): record state.update, pop and setdefault called on the state object by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2511
* fix(github): honor line references in ?plain=1 links in github_files_tool by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2525
* fix(phoenix): parent unresolved ATIF spans to the workflow span by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2515
* fix(atif): map OpenAI image_url content parts to ATIF multimodal image parts by @hardikkaurani in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2520
* fix: await deferred redaction callback results by @Yushu-Li in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2535
* fix(security): format empty-output error message in red teaming evaluator by @sarankumar1325 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2530
* fix(langchain): make the local HuggingFace embedder work with its defaults by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2529
* fix(app): order a read before a later write of the same field by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2509
* fix(phoenix): read step-level tool metadata and per-call tool timings in the ATIF exporter by @anishmehta24 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2533
* fix(s3): do not fail delete_object on versioned buckets by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2544
* fix(ttc): build llm_based_plan_selection with the workflow builder by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2548
* fix(alert_triage_agent): launch triage runs with a config file that exists by @trackoor in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2538
* fix(langchain): support endpoint_url and timeout in HuggingFace embedder by @Bhumit267 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2542
* fix(atif): support string and snake_case Gemini system instructions by @hardikkaurani in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2555
* fix(tool_calling_agent): do not run tool calls from a cut-off reply by @simin-yuan in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2551
* fix(react_agent): do not run native tool calls from a cut-off reply by @simin-yuan in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2553
* fix(profiler): pass common prefixes to prefix span analysis by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2559
* fix(ttc): use temperature midpoint when single_shot_multi_plan generates one plan by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2557
* fix(adk): pass max_retries to the ADK OpenAI and Dynamo clients by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2561
* fix(llama_index): count Anthropic cache_read_input_tokens as cached tokens by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2564
* fix(crewai): tolerate streaming LLM responses in profiler by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2573
* fix(langchain): pass top_k to the Milvus LangChain retriever by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2570
* fix(autogen): record token usage and positional messages in the profiler by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2568
* fix(a2a): serve per-user workflows from the A2A front end by @EnesYilmazcode in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2167
* fix(mcp,fastmcp): serve per-user workflows from MCP front ends by @BarneyChambers in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2170
* fix(strands): pass max_retries to the OpenAI client by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2575
* fix(semantic_kernel): keep streaming working under the profiler and record total tokens by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2572
* fix(langchain): request streaming token usage for Azure OpenAI client by @pcbeingused33 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2574
* fix(middleware): apply all policies to every component client by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2579
* fix(auth): isolate introspection cache entries by full token by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2580
* fix(agno): re-raise litellm.completion errors from the profiler by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2583
* fix(llama_index): close the LLM step for failed and completion calls by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2585
* fix(llama_index): record the text of chat responses that hold reasoning or tool-call blocks by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2591
* fix(langchain): keep langgraph_wrapper streaming without node messages by @hskhyl in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2587
* fix(adk): close failed steps and record streamed LLM calls in the profiler by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2589
* fix(eval): use the --user_id given to nat eval for workflow sessions by @David-Wu1119 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2593
* fix(eval): evaluate items with ATIF-only evaluators on /evaluate/item by @David-Wu1119 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2592
* fix(langchain): close failed tool and chain steps in the profiler by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2598
* fix(crewai): close failed LLM and tool steps in the profiler by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2599
* fix(crewai): record streamed LLM calls in the profiler by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2603
* fix(eval): checkpoint trajectory steps that hold non-JSON values by @0z5a in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2607
* fix(security): keep red teaming results when the evaluator fails on an item by @siddhant-rajhans in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2610
* fix(strands): close tool steps that a hook cancels or interrupts by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2605
* fix(core): keep backslashes in config values that have no ${...} reference by @0z5a in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2622
* fix(security): reject a red teaming target_field that matches an object, a list or null by @siddhant-rajhans in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2620
* fix(profiler): skip an unreachable sizing target instead of failing the calculation by @udsy19 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2618
* fix(optimizer): keep grid search range values within high by @udsy19 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2617
* fix(mcp): fetch every page of tools from paginated MCP servers by @saquibjawedbit in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2614
* fix(eval): put trajectory scores recovered from judge parser errors on the 0 to 1 scale by @siddhant-rajhans in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2612
* fix(finetuning): strip logprobs from input messages by @efegokdemir in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2624
* fix(crewai): record async LLM calls in the profiler by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2627
* fix(mcp): list every page in `nat mcp client tool list --direct` by @YusefSyed in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2630
* fix(langchain): return Exa highlights when text content is disabled by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2633
* fix(milvus): keep the content field in the iterator search and leave output_fields untouched by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2632
* fix(auth): send the client secret value on OAuth2 token refresh by @dfedoryshchev in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2626
* fix(profiler): count LLM steps by llm_call_count in ATIF evaluators by @chuenchen309 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2635
* fix(eval): report unparseable tunable RAG judge replies as errors by @YusefSyed in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2641
* fix(security): report no attack success rate when no red teaming evaluation succeeded by @siddhant-rajhans in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2643
* fix(llama-index): pass base_url as api_base to the OpenAI embedder by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2653
* fix(memmachine): return the text of semantic memories from search by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2649
* fix(rag): keep NIM API keys as secrets when building the NVIDIA RAG config by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2647
* fix(langchain): pass the Milvus content field as text_field in the LangChain retriever by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2646
* fix(agno): build the Agno LiteLLM client without unsupported arguments by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2651
* fix(llama-index): forward top_p and seed to the LlamaIndex LLM clients by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2654
* fix(llama-index): apply the Bedrock base_url to the boto3 client by @abhishekacharya200 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2655
* fix(ttc): read scores followed by a period and skip think blocks in the plan scorer by @ShivamSharma43 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2685
* Preserve structured evaluation rows without dataset IDs by @ZedingZhang in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2679
* fix(agents): give number or boolean tool inputs their declared type by @chaitanya0305 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2677
* fix(core): do not replay the first request's context in per-user workflows by @chaitanya0305 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2671
* fix(weave): apply redact_keys when redact_pii is off by @leninworld in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2661
* fix(fastapi): keep the request session open while a streaming route runs the workflow by @chaitanya0305 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2683
* Exclude prompt candidates with missing objectives from GA selection by @ZedingZhang in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2681
* fix(tool_calling_agent): keep the truncation retry budget per request by @chaitanya0305 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2675
* fix(fastapi): deliver HITL answers to restored workflow after reconnect by @chaitanya0305 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2673
* fix(mcp): preserve the OAuth client and resource through exchange by @playb0t in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2665
* fix(mcp): scope stored OAuth grants to the client registration by @playb0t in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2666
* fix(agno): record async LiteLLM calls in the profiler by @chuenchen309 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2669
* fix(tools): use Pydantic v2 for Milvus document search by @dcaayushd in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2691
* fix(mcp): verify the authorization server issuer for pre-registered clients by @playb0t in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2667
* fix(profiler): handle workflow runtimes for empty traces by @dcaayushd in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2696
* fix(atif): convert integer ATOF timestamps to UTC by @dcaayushd in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2689
* fix(s3): clean up clients after failed store initialization by @dcaayushd in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2693
* fix(opentelemetry): export spans that carry events by @dundysm in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2702
### 📝 Documentation Updates
* Update links to the ATOF specification in NVIDIA NeMo Relay.
* docs: document nat serve /health endpoint in REST API guide by @valter-silva-au in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2094
* docs: correct file:// loading rules for prompts and other fields by @iarjunganesh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2268
* docs: add Memanto third-party memory plugin by @het0814 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2350
* docs: add NeMo Agent Toolkit deprecation notices and migration guidance by @exactlyallan in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2437
* docs: list AffixIO NeMo plugin as a third-party plugin by @AffixIO in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2446
* docs: add HOL Guard third-party plugin by @kantorcodes in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2271
* Add deprecation notices for new issues and pull requests by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2549
* docs: add bhived third-party memory plugin by @yossufyahya2000 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2566
* fix(docs): broken links in example notebooks and READMEs by @pratikgx in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2601
* fix(docs): use multipart uploads and port 8000 in file server examples by @akashdeep62992-star in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2687
### Other Changes
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2199
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2205
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2207
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2210
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2211
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2217
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2218
* Forward-merge release/1.9 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2219

### New Contributors
* @zbirenbaum made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1827
* @mikemikimike made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2191
* @valter-silva-au made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2094
* @anishmehta24 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2242
* @1fanwang made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2240
* @deepujain made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2239
* @Shubham-Padkonde made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2237
* @CodeAlex52 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2236
* @AmirF194 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2178
* @cestercian made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2227
* @LittleYier made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2251
* @dfedoryshchev made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2253
* @iarjunganesh made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2270
* @SashaMIT made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2279
* @sylvesterkaczmarek made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2290
* @cagyirey made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2287
* @PerryLink made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2293
* @v0ropaev made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2312
* @Somay-kousis made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2327
* @ayeshachohan made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2318
* @amriksingh0786 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2323
* @armstrongsam25 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2288
* @Winoren made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2345
* @het0814 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2350
* @CrstalLi02 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2356
* @abhishekacharya200 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2359
* @xili-ljs made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2373
* @SergeevDmitry made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2375
* @hesam-shams made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2380
* @Revinand made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2391
* @WeAreResilience made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2392
* @Sathwik-giddi made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2273
* @kskszq made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2324
* @AffixIO made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2446
* @alphasafal made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2467
* @praann07 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2443
* @Sonica-B made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2474
* @AkshayShah03 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2476
* @Oussama-zbir made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2488
* @pcbeingused33 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2486
* @akshat-lakhera made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2470
* @kantorcodes made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2271
* @hardikkaurani made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2477
* @playb0t made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2497
* @FOWEPJF255 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2494
* @sarankumar1325 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2527
* @Yushu-Li made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2535
* @ShivamSharma43 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2548
* @trackoor made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2538
* @Bhumit267 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2542
* @simin-yuan made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2551
* @yossufyahya2000 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2566
* @BarneyChambers made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2170
* @hskhyl made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2587
* @David-Wu1119 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2593
* @pratikgx made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2601
* @0z5a made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2607
* @siddhant-rajhans made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2610
* @udsy19 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2618
* @saquibjawedbit made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2614
* @efegokdemir made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2624
* @YusefSyed made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2630
* @chuenchen309 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2635
* @ZedingZhang made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2679
* @chaitanya0305 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2677
* @leninworld made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2661
* @akashdeep62992-star made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2687
* @dcaayushd made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2691
* @dundysm made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2702

## [1.9.0] - 2026-09-10
### 🚨 Breaking Changes
* chore: Remove `local_sandbox` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2194
* fix: Don't expose the `user_id` parameter to the LLM by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2190
* Improved user identity resolution by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2197
### ✨ New Features
* feat(middleware): add HITLMiddleware for human-in-the-loop function interception by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2060
* Enable preflight authentication for applicable authentication providers by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2078
* Track LangChain Runnable callbacks by @WilliamK112 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2100
* Add MLflow OTLP telemetry exporter, docs, and example by @EnesYilmazcode in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2112
* feat(plugin-api): export runtime context and interactive HITL models by @DABH in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2113
* feat(core): add opt-in provider hooks for generated ids and timestamps by @DABH in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2114
* feat(plugin-api): export the interactive prompt content models by @DABH in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2145
* feat(core): route interaction prompt ids and timestamps via providers by @DABH in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2144
* feat(core): Add CircuitBreakerMiddleware for tool fault tolerance by @sankhyanreyansh in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2158
### 🔧 Improvements
* Update the wheel upload script by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2101
* feat(langchain): split provider integrations into optional extras by @marcusds in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1989
* fix(finetune): apply CLI config overrides in finetuning runtime by @pranaysb in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2103
* build(ruff): enforce B019 to prevent lru_cache/cache memory leaks by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2106
* Add option to enable redirect-based OAuth flow by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1835
* chore: bump nat-ui submodule to 0297fb14 by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2120
* fix(cache-middleware): bound cache size and enforce safe fuzzy threshold by @ColinM-sys in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1879
* Forward-merge release/1.8 into develop by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2130
* ci(pre-commit): scope pre-commit checks to PR changes by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2139
* build(core): require cryptography 48 by @DABH in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2149
* feat(core): make JobStore connection pooling configurable by @jonthedecepticon in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2150
* fix: improve content safety guard result handling by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2180
* feat: Add a new boolean config `fail_closed` to `output_verifier_tools` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2187
* fix(websocket): bind conversation reconnection to user identity by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2189
* chore: Update models by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2195
* feat(auth): configure WebSocket identity credentials by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2196
* fix(adk): prevent split OpenTelemetry stack by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2209
* Package updates by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2216
### 🐛 Bug Fixes
* fix(api-server): Fix OpenAI chat completions tool-call history validation by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2077
* fix(agent): flatten list-style message content for Bedrock/Anthropic by @ctrlsam in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2064
* fix(latency_sensitivity_demo): wire draft_response fan-in as a barrier by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2086
* fix(multi_frameworks): correct supervisor routing by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2089
* fix(router_agent): terminate graph after branch execution by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2088
* fix(auto_desc): reduce parallel batch summaries by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2090
* fix(mcp): tolerate workflows without aliases by @WilliamK112 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2097
* Honor ChatRequest.model in LangChain react_agent workflows by @marcusds in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2036
* fix memory leak lru cache by @pranaysb in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2105
* fix(mcp): sanitize parameter names from upstream MCP tool schemas by @zamal-db in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2079
* fix: support function workflows in FastMCP front end by @kiwigitops in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1993
* Fix MessageValidator default message metadata by @fallintoplace in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2011
* fix(core): resolve lru_cache memory retention in DiscoveryMetadata by @pranaysb in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2118
* fix(core): resolve string annotations against the defining module in FunctionInfo by @DABH in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2115
* fix(mcp): recover the MCP client when the lifecycle worker dies by @Hokonoken in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2121
* fix(profiler): import the CrewAI profiler handler from its real module by @EnesYilmazcode in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2128
* fix(profiler): deduplicate Semantic Kernel patch targets by @jstar0 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2131
* fix(langchain): pass conversation_id as LangGraph thread_id by @Rahulreddy1020 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2074
* fix(profiler): extract LlamaIndex OpenAI token usage by @jstar0 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2132
* fix(core): guard bare generic type args in recursive_componentref_discovery by @knQzx in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2135
* fix(mcp): preserve tool schema constraints by @onurserce in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2134
* fix(observability): emit user_id as span attribute in SpanExporter by @Christian-Sidak in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2152
* Fix avg_llm_latency ATIF evaluator always reporting 0.0 by @AnishPatel526 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2140
* fix: do not forward the unknown-model sentinel as a per-request model override by @knQzx in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2141
* fix(core): a non-positive retry budget no longer skips the wrapped call by @DABH in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2146
* fix(deps): resolve eval and langchain extra conflict by @harshtripathi6 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2155
* fix(langchain): set a User-Agent for the wiki_search tool by @min9pm8 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2157
* Make the async job submit timeout configurable by @AnishPatel526 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2159
* fix(auth): isolate OAuth2 client per flow in console/MCP auth handler by @pranaysb in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2165
* fix(core): prevent duplicate middleware registrations in function chains by @alwaysprince05 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2160
* fix(adk): resolve PEP 563 string annotations in tool wrapper by @Christian-Sidak in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2166
* fix(optimizer): reject empty search spaces by @primorLee in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2174
* fix: `local_sandbox` Improvements  by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2181
* fix: Add input validation for github_tool inputs by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2188
* fix: Misc v1.9 pre-flight fixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2200
* fix: Misc bugs reported by QA by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2206
* fix `haystack_deep_research_agent` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2208
### 📝 Documentation Updates
* chore(deps): upgrade transformers to v5 by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2091
* chore: Cut Redis plugin over to provider-managed package by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2096
* docs: install config optimizer for Dynamo benchmark by @WilliamK112 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2099
* docs: relocate ATOF spec to NeMo Relay by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2143
* docs: restructure About Building Workflows to the about-procedural-task template by @chenopis in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2058
* docs(get-started): mark native Windows x86_64 unsupported by @MohammedAlkindi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2169

## New Contributors
* @ctrlsam made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2064
* @marcusds made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1989
* @WilliamK112 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2097
* @pranaysb made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2105
* @zamal-db made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2079
* @kiwigitops made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1993
* @fallintoplace made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2011
* @EnesYilmazcode made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2112
* @DABH made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2113
* @Hokonoken made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2121
* @jstar0 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2131
* @Rahulreddy1020 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2074
* @knQzx made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2135
* @onurserce made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2134
* @Christian-Sidak made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2152
* @chenopis made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2058
* @AnishPatel526 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2140
* @jonthedecepticon made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2150
* @harshtripathi6 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2155
* @min9pm8 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2157
* @MohammedAlkindi made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2169
* @alwaysprince05 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2160
* @sankhyanreyansh made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2158
* @primorLee made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2174


## [1.8.0] - 2026-06-16
### 🚀 Notable Features and Improvements
* Add Guardrails support
* Add Experimental coding-agent adapters with NeMo-Relay telemetry
* Add Microsoft Agent 365 integration plugin
* Add Windows WSL2 setup instructions

### 🚨 Breaking Changes
* Add NeMo Guardrails policy middleware by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2006
* Remove integration package for RagaAI Catalyst by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2013
* docs: Migrate Tavily search to provider-managed third-party plugin by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2015
* fix(middleware): wire is_final enforcement with build-time validation and runtime call_next suppression by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2070
### ✨ New Features
* feat(a365): add Microsoft Agent 365 integration plugins by @afourniernv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1571
* experimental(agent): Add experimental coding-agent adapters with NeMo-Relay telemetry by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1995
### 🔧 Improvements
* Generate a list of NIM models used in workflow YAML files in `pre-commit` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1982
* Fix running `pytest` from the root of the repo by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2000
* Bump langchain NVIDIA endpoints dependency by @freshyjmp in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2002
* chore: Update dependencies by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2022
* chore: bump nat-ui submodule to f4926a2 by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2031
* fix(hitl): improve por_to_jiratickets example by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2032
* Update ATIF Eval notebooks to install NAT from pypi by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2035
* chore: Remove DBNL appears to have gone away by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2043
* chore: Update to latest commit in NAT-UI main by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2053
* chore: Update ADK version by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2056
### 🐛 Bug Fixes
* fix(observability): Emit `OpenInference` LLM cost lookup attributes for span exports by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1988
* fix(tool_wrapper): Fix `LangChain` tool input normalization for chat agent branches by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1990
* fix(agent): Fix thinking metadata handling in agents by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1992
* Fix and improve integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1996
* fix(packaging): ship nat.plugin_api in nvidia-nat-core wheel by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1997
* Fix HTTP 500 on human-in-the-loop pause for non-streaming FastAPI endpoints by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1999
* Fix LangSmith integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1998
* fix(agent): Fix ReWOO nested evidence placeholder substitution by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2003
* docs: Fix vLLM serve command for Nemotron model in local LLMs guide by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2007
* Subclass EmptyFunctionConfig, avoids name clash with other registered functions by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2012
* fix(example): Fix `Agno` personal finance workflow for Agno 2.x and switch to NIM by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2016
* fix(auth): Fix protected `FastMCP` OAuth token validation by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2019
* fix: handle empty web ingest responses by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2021
* fix: update Dynamo latency demo compose path by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2020
* fix(fastapi): fix Generate endpoint for WebSocket non-streaming and HTTP streaming by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2009
* fix(examples): Keep Haystack indexing chunks within NIM embedder token limit by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2008
* fix: memmachine notebook by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2041
* fix: improve Dynamo latency demo startup reliability by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2050
* fix: Delay deleting of environment directories when generating coverage files by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2061
* fix: harden Dynamo latency demo against SGlang version drift and degenerate trie predictions by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2067
* fix(dynamo): correct request-priority polarity for Dynamo >= 1.1.0 and mark integration as experimental by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2076
### 📝 Documentation Updates
* Move Kaggle MCP example out of toolkit by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1972
* plugin docs: Stabilize the public plugin authoring API by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1959
* docs: update Tavily examples to use function group by @lakshyaag-tavily in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2028
* docs: highlight third-party plugin contributors by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2039
* Docs: add Redis third party package reference to release notes by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2051
* docs: add Windows WSL2 setup section by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2065

## New Contributors
* @freshyjmp made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2002
* @lakshyaag-tavily made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2028
* @hemachandra666 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/2065


## [1.7.0] - 2026-05-21
### 🚀 Notable Features and Improvements
* Add AI coding agent skills for NeMo Agent Toolkit
* Add consent-gated runtime telemetry for NeMo Agent Toolkit CLI commands

### 🚨 Breaking Changes
* chore: migrate openai dependency from 1.x to 2.x by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1849
* chore: dependency cleanup - drops optuna chain and openinference from core by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1902
* Remove the `nvidia-nat-vanna` integration package by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1926
### ✨ New Features
* Add ATIF trajectory exporter for Phoenix visualization and debugging by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1869
* Add Exa Search API support as internet search tool by @maxwbuckley in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1846
* Add OCI LangChain support for hosted Nemotron workflows by @fede-kamel in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1804
* ATOF v0.1: Agentic Trajectory Observability Format (aligned spec) by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1890
* feat(cli): add consent-gated runtime telemetry for NAT CLI commands by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1897
* feat(observability): Arize AX OTLP exporter, docs, and examples by @ryoung562 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1898
* Feature: token streaming support for ReAct Agent by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1851
### 🔧 Improvements
* Misc CI improvements by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1866
* Misc CI improvements by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1867
* Support client-id-only MCP OAuth2 and refine Outlook auth example config by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1885
* Misc test improvements and update model in the workflow template by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1884
* Widen the version range for `starlette` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1887
* Filter AIMessage state updates from streaming output by @MylesShannon in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1863
* Add optional `--client-id` and `--client-secret` flags to `nat mcp client` sub-commands by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1891
* dependency fix: remove flask as a hard dependency of nat-core by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1895
* dependency cleanup: move aioboto3, plotly, and wikipedia to dependent subpackages by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1896
* fix(tool): stop leaking exception details in chat_completion error response by @ColinM-sys in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1876
* fix(example): Improve ADK-demo example with dynamic weather and time tools by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1927
* chore: bump dependency versions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1931
* chore: bump dependency versions by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1936
* chore: Replace `llama-3.2-nv-embedqa-1b-v2` with `llama-nemotron-embed-1b-v2` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1937
* chore: set dependency version range for `azure-identity` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1942
* Replace `llama-3.2-nv-rerankqa-1b-v2` with `llama-nemotron-rerank-1b-v2` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1944
* Update older models by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1960
* Adopt latest changes from NAT-UI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1963
* Update `model_health_check.py` to check for deprecation header by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1974
### 🐛 Bug Fixes
* fix(memmachein): preserve conversation message order in `add_items` by @fede-kamel in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1856
* Add an expiration time to cached MCP auth credentials by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1872
* Fix `observability_evaluation_and_profiling` example notebook by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1874
* Fix shutdown on Cntrl+c for `ci/scripts/run_tests.py` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1886
* fix: preserve tool_calls in _stream_llm for native tool calling by @getglad in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1864
* fix(mcp-client): set proper httpx timeouts for streamable-http transport by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1889
* fix(front-end): Fix `HTTPInteractiveRunner` streaming cleanup on client disconnect by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1916
* fix(deps): update selected dependency floors by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1923
* fix(haystack): update urllib3 dependency floor by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1922
* fix(agno): update Agno dependency stack by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1919
* fix(fastmcp): update FastMCP to 3.2.4 by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1918
* Remove currency A2A example from release validation by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1924
* Update RL OpenPipe example by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1925
* fix(Phoenix): Fix Phoenix telemetry API key support by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1928
* fix(example): Fix `typing.Any` runtime checks in function conversion by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1949
* Fix MCP schema model reuse for Kaggle tools by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1954
* fix(example): Fix auto-memory wrapper user ID lookup by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1948
* fix(mcp): Fix MCP reconnect lifecycle after local server crash by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1935
* Update LLM used in `simple_auth_mcp` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1966
* fix(example): Fix `typing.Any` and string input handling in NAT LangChain tools by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1965
* Fix auto memory recall scoping by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1968
* fix: improve auto memory wrapper example and code by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1976
* fix(server): emit canonical {"value": ...} envelope from /generate/full by @matthewgrossman in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1980
### 📝 Documentation Updates
* Update LLMs used in the profiler documentation by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1904
* docs(memory): add Synap third-party memory plugin by @visy-ani in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1906
* Add AI coding agent skills for NAT by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1921
* fix(skills): Fix skill-evolution routing for skill update decisions by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1970
* Update the ` Using Local LLMs` documentation by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1979
### Other Changes
* Forward-merge release/1.6 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1857
* Forward-merge release/1.6 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1858
* Forward-merge release/1.6 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1860

### New Contributors
* @fede-kamel made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1856
* @maxwbuckley made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1846
* @getglad made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1864
* @ColinM-sys made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1876
* @visy-ani made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1906
* @ryoung562 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1898
* @matthewgrossman made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1980


## [1.6.0] - 2026-04-09
### 🚀 Notable Features and Improvements
* Adds ATIF-based evaluation, including a standalone evaluator class that can evaluate ATIF trajectories generated by any system

## What's Changed
### 🚨 Breaking Changes
* NAT Eval Dependency Reduction by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1690
* Migrate nvidia_nat_ragas to Ragas v0.4 by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1780
* Add support for optionally disabling SSL/TLS verification by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1640
* Add centralized user identity management and custom WebSocket authentication by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1775
* Feat/optimizer package extraction by @bhuvan002 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1637
* Decouple ATIF schemas from core and make nvidia-nat-eval lightweight by default by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1833
### ✨ New Features
* Add TimeoutMiddleware by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1677
* feat(agent): stream tool call chunks by @MylesShannon in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1717
* Add ATIF adapter: `IntermediateStep` to Harbor ATIF v1.6 trajectory conversion by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1663
* feat(control_flow): add built-in parallel_executor with example by @antoniomtz in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1733
* Restore TimeoutMiddleware reverted by #1710 by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1753
* Add ATIF-native evaluator interface and runtime dual-lane dispatch by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1747
* Add LLM error recovery, retry logic, and diagnostic logging to Tool Calling Agent by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1757
* Add ATIF-only custom evaluator example and docs by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1766
* feat(profiler): ATIF-native profiler by @afourniernv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1751
* Add pre-tool verifier defense middleware for input instruction violation detection by @lidan-capsule in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1605
* Add MemMachine memory integration for NeMo Agent Toolkit by @Charlie-Yi-2002 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1460
* Nested ATIF lineage by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1814
### 🔧 Improvements
* Forward-merge release/1.5 into develop by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1676
* Add user attribution to Weave traces and feedback by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1668
* Move eval callbacks to nvidia_nat_eval and guard core shim path by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1748
* Refactor eval file output into FileEvalCallback for Python API support by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1743
* Add AtifBaseEvaluator for reusable concurrent ATIF custom evaluators by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1769
* Use nvidia-nat-eval from PyPI in the custom evaluator notebook by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1778
* chore(pre-commit): any `pyproject.toml` changes should trigger `uv lock` checks by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1790
* Remove unneeded warning filter by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1789
* Remove old/unused compatibility code by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1794
* fix: handle Anthropic-style tool schemas in LangchainProfilerHandler by @cluster2600 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1770
* Add ATIF-native evaluators for nvidia-nat-profiler runtime metrics by @afourniernv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1791
* Update old CI variable names by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1813
* Explicitly set `framework_wrappers` for LangChain tools by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1820
* Report installed packages when testing built wheels by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1821
* chore: pin LiteLLM to known good version by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1823
* Ensure file paths are properly quoted in `gitutils.py` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1832
* Update `LICENSE-3rd-party.txt` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1840
* Informational ATIF mapping docs and sample output colocation (no functional changes) by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1844
* fix: guard nim_langchain against ChatNVIDIA model lookup crash by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1843
* Document that MemMachine integration is Experimental by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1854
* Restore profiler intermediate-step compatibility by rolling back selected ATIF-native changes by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1853
### 🐛 Bug Fixes
* Fix Simple Calculator MCP example to return consistent timezone results by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1708
* fix: preserve nested Pydantic models when unpacking multi-arg functions by @MylesShannon in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1696
* Fix `_running_workflow_task` always being `None` due to method chaining by @AjayThorve in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1744
* Fix LoRA inference routing in OpenPipe ART cookbook by @aslanshi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1662
* Add profiler callback to sequential executor for LLM observability by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1786
* Enhance chat completion functionality to support OpenAI-style message history by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1674
* fix(crewai): CrewAI Profiler Handler logic `>=1.1.0` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1803
* fix: add missing dependencies and repair logic for some tests by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1815
* Fix urls in pypi markdown files by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1828
* Fix default values for datetime fields in `JobInfo` objects by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1829
* add targeted MCP OAuth2 diagnostics for redirect URI mismatches by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1830
* Ensure proper cancellation of in-flight workflow tasks by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1819
* Ensure HTTP request attributes are propagated into eval and async requests  by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1838
* Update weave version to pickup fixes for tracing LangChain workflows by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1841
* fix(middleware): improve pre-tool middleware guarding logic by @cparadis-nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1824
### 📝 Documentation Updates
* Add notebooks demonstrating standalone ATIF evaluation via Python API by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1752
* Add notebook demonstrating end-to-end interoperability between third-party agent frameworks and the NeMo Agent Toolkit evaluation harness by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1799
* docs: add LangSmith to list of supported observability platforms by @abhisawa-Nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1825
* Fix license header in memmachine's README.md by @Charlie-Yi-2002 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1831
* add memmachine into docs/ by @Charlie-Yi-2002 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1839
* Document Otel endpoints for custom LangSmith deployments by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1845

## New Contributors
* @AjayThorve made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1744
* @cluster2600 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1770
* @afourniernv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1791
* @bhuvan002 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1637
* @lidan-capsule made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1605
* @abhisawa-Nvidia made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1825
* @Charlie-Yi-2002 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1460
* @cparadis-nvidia made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1824


## [1.5.0] - 2026-03-11

### 🚀 Notable Features and Improvements

- [**Dynamo Runtime Intelligence:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.5/examples/dynamo_integration/latency_sensitivity_demo/README.md) Automatically infer per-request latency sensitivity from agent profiles and apply runtime hints for cache control, load-aware routing, and priority-aware serving.
- [**Agent Performance Primitives (APP):**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.5/packages/nvidia_nat_app/src/meta/pypi.md) Introduce framework-agnostic performance primitives that accelerate graph-based agent frameworks such as LangChain, CrewAI, and Agno with parallel execution, speculative branching, and node-level priority routing.
- [**LangSmith Native Integration:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.5/docs/source/run-workflows/observe/observe-workflow-with-langsmith.md) Observe end-to-end agent execution with native LangSmith tracing, run evaluation experiments, compare outcomes, and manage prompt versions across development and production workflows.
- [**FastMCP Workflow Publishing:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.5/docs/source/run-workflows/fastmcp-server.md) Publish NeMo Agent Toolkit workflows as MCP servers using the FastMCP runtime to simplify MCP-native deployment and integration.

**Migration notice:** `1.5.0` includes packaging and compatibility refactors (meta-package restructure, eval/profiling package split, and import-path updates). See the [Migration Guide](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.5/docs/source/resources/migration-guide.md#v150).

## What's Changed
### 🚨 Breaking Changes
* Dynamic Inference Headers with Prediction Trie Integration by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1483
* improvement(packaging): Packaging Restructure for libraries by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1512
* fix: Langchain agents should reuse runnable config by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1604
* Refactor: Split eval/profiler into optional nvidia-nat-eval package by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1599
* improvement: nvext.agent_hints and nvext.cache_control clean up by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1648
### ✨ New Features
* Add evaluator feedback to GA optimizer by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1442
* Add similarity scores and threshold filtering to Redis semantic search by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1434
* Add end-to-end custom metadata propagation for observability by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1480
* Expose MCP session ID and add custom headers support for session correlation by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1500
* Preserve workflow state across WebSocket reconnections by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1541
* feat(ci-scripts): utility scripts for license updates and SBOM by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1548
* Add example of control flow composition with router agent and sequential executor by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1550
* Add support for publishing a NeMo Agent Toolkit workflow as a MCP server via FastMCP3 by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1539
* Add dataset store registration and support by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1576
* Allow for prompts to be stored in/loaded from files by @pastorsj in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1567
* feat(observability): Cross-Workflow Observability by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1598
* FastAPI Frontend Refactor with HTTP HITL and OAuth Support by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1603
* Add support for LangSmith evaluators by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1592
* Add automatic latency sensitivity inference by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1618
* RAG Library Mode integration by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1440
* feat: Add HuggingFace Inference API and Embedder providers by @bledden in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1570
* Integrate LangSmith Observability with Evaluation and Optimization by @pastorsj in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1593
* Add experimental nvidia-nat-app Agent Performance Primitives subpackage by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1636
* Add Dynamo Example for Latency Sensitivity Assignment by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1634
* Revert unintended changes from PR #1704, preserve nat-ui submodule fix by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1710
### 🔧 Improvements
* Restore version 1.5 on develop after forward merge by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1324
* Forward-merge release/1.4 into develop (conflict resolution) by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1394
* Add OAuth2-Protected MCP Calculator Example by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1403
* Forward-merge release/1.4 into develop by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1453
* Merge release/1.4 into develop by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1459
* Add `use_native_tool_calling` option to `ReAct` agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1476
* Add `raise_on_parsing_failure` option to `ReAct` agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1477
* Enable per-user workflow support in nat eval by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1503
* feat: make tavily internet search tool configurable by @cdgamarose-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1518
* Update nat-ui submodule to latest main by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1551
* chore(pre-commit): update versions in pre-commit; add root-level `uv.lock` check by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1553
* Add a new per-user MCP client tool list endpoint by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1561
* Add HTTP retry logic and error resilience for workflow evaluation by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1563
* Fix workflow name regression introduced by custom OTEL span naming by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1572
* Add Support for NVExt Annotations and Latency Sensitivity for Dynamo by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1575
* chore(ci): add stale action for old Issues/PRs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1581
* Update dynamo headers to provide raw integer values by default by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1583
* Resolve user ID from JWT or nat-session cookie by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1584
* Add support for Weave feedback comments by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1586
* chore(llm-providers): Add env `OPENAI_BASE_URL` for `openai` ; unify llm provider configs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1577
* HITL prompt timeouts and API error responses by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1591
* Update nat-ui submodule to latest main by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1594
* enh(sbom-licenses): refactor common code; enable multi-version diffs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1597
* Populate full connection attributes and payload for HTTP and WebSocket sessions by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1602
* Refactor latency sensitivity to use integers instead of enums. by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1601
* chore: update nat-ui submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1606
* Add cache pinning strategy for KV cache with TTL control by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1609
* Add type converters for langgraph wrapper `nat serve` endpoints by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1610
* Add max_sensitivity for latency-based prioritization by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1612
* feat(agent): add token-by-token streaming to tool_calling_agent by @MylesShannon in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1595
* chore(deps): upgrade uv.lock deps prior to release; relax dependencies by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1621
* Allow running `pytest` from project root by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1622
* Fix warning messages emitted from `test_per_user_fastapi_integration.py` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1624
* feature: dynamo integration with nat profiler and prometheus/grafana dashboard by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1486
* Remove `ci/release/update_toml_dep.py` script by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1646
* CI fix: exclude CHANGELOG.md from pre-commit checks by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1653
* Remove NASSE naming by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1632
* chore: remove all unnecessary docker deployment guides from examples by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1655
* Remove Profiler Agent Example from the Primary Toolkit Repo by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1656
* improvement: nvext.cache_control warning and HiCache for SgLang images by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1658
* Fix multi_frameworks example UnboundLocalError and upgrade default LLM  by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1661
* Fixes and improvements for tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1659
* improvement(logging): add file logging mode option by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1651
* Refactor defense and red teaming middleware with pre/post invoke hooks by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1671
* Add a server-side override for the A2A Agent Card URL by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1673
* Fix Mem0 metadata validation error and improve auto_memory_wrapper example by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1683
* Add an optional proxy server to map model names for integration testing by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1679
* chore(deps): bump package versions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1682
* Fix DynamicFunctionMiddleware builder patching regression by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1691
* Fix incorrect CLI flag in auto_memory_wrapper README by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1692
* Add E2E test for Tool Calling Responses API Agent by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1726
* Fix Milvus connection failures in RAG integration tests by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1724
* feat: add NIM model endpoint health check by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1716
* feat: add embedder inference check and Slack reporting for model health by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1736
* Update container tag for the `nginx-rewrite-models` service by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1740
* Improve the text file ingest E2E test by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1759
* Update `uv.lock` files by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1762
* Improves FastMCP dev experience and docs  by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1773
* Observability user experiences fixes by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1760
### 🐛 Bug Fixes
* fix: bump NAT version to 1.5 for packages that were added under `release/1.4` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1399
* Fix MCP tool validation for nullable optional fields by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1507
* fix(serve): ensure a single event loop for python 3.11 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1528
* fix: flaky batching processor test by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1529
* fix(ci): coverage reports should only be for `nat` code and examples by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1536
* fix(ci): Fix build_wheels and slack notifications for nightlies by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1537
* fix(tests): add required deps for some e2e tests; get notebook tests working by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1538
* Forward-merge release/1.4 into develop by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1552
* Use relative paths for symlink creation in workflow create command by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1557
* fix(milvus): Fix vector_field config mapping and document_id type by @rmalani-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1555
* Refactor span attribute serialization to use JSON strings by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1574
* fix(ci): ensure packaging works in GitLab CI by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1582
* Fix FastMCP example E2E tests by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1580
* fix(gitlab-ci): ensure gitlab artifact upload is configured correctly by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1588
* fix(ci): ensure stale action has required permissions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1589
* fix(mcp): Cache enum classes to prevent validation errors by @bledden in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1564
* fix(tests): prepare for OpenAI endpoint for nightlies; fix failing tests by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1596
* Refactor call index tracking for prefix predictions by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1608
* Fix failures after `nvidia-nat-eval` isolation by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1615
* fix(mcp-client): ensure tools are only invoked when available by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1616
* fix: update openpipe-art accuracy reward logic by @aslanshi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1623
* fix: Preserve custom dataset fields in workflow output by @bledden in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1628
* fix: Skip output directory cleanup when --skip_workflow is set by @bledden in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1627
* fix: Pass request_timeout through to OpenAI/Azure LLM clients by @bledden in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1626
* fix: Filter empty LLM responses from ReAct retry scratchpad by @bledden in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1629
* Fix auth callback trace and update test scripts by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1633
* fix(http-hitl-oauth): fix streaming and default configuration values by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1641
* Add validation alias for nvext_max_sensitivity in DynamoLLM by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1657
* Treat explicit null defaults as nullable in MCP schema translation by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1665
* Fix Unicode escape sequences showing in console workflow output by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1664
* Improve ReAct tool input parsing for Python-style Action Input literals by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1666
* Add missing dependency for `nvidia-nat-opentelemetry` to `nvidia-nat-langchain` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1670
* Fix ReAct agent parsing failures with reasoning models (`<think>` tags) by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1667
* Simplify the example questions to bypass priv levels by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1672
* Fix `thought` matching issue in ReAct agent with the `Llama-3.1-Nemotron-Nano-4B-v1.1` model by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1675
* chore(deps): provide upper-bound for starlette; bump grpcio versions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1669
* Fix setting the openai base url for llama index by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1686
* examples(mcp): make example more robust to LLM hallucination by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1695
* Fix mixture of agent example from reaching `GRAPH_RECURSION_LIMIT` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1697
* fix: handle GraphRecursionError gracefully in tool_calling_agent by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1705
* Update nat-ui submodule to include conversation state fix by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1704
* Fix alert_triage_agent empty reports in offline mode (#1699) by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1703
* fix(notebooks): add missing nat workflow reinstall before nat run by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1713
* fix(simple-web-query): harden tool description; disable thinking by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1722
* Fix pydantic model validation for nvext hints by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1723
* Pin nvidia-nat-ragaai to setuptools v81 by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1730
* Fix Strands integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1731
* fix: replace llama-3.1-405b model in email phishing analyzer by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1712
* Fix alert triage agent: switch to nemotron-3-nano model and improve prompts by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1750
* fix(ci): sanitize sbom license response by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1763
* fix: replace deprecated mistral-nemo-12b and fix reasoning agent tool discovery by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1781
* fix: toplevel `pyproject.toml` should specify `tool.uv.managed=true` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1783
### 📝 Documentation Updates
* Fix typo in documentation for uv sync command  by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1542
* docs: 1.5 migration guide for packaging by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1625
* chore(docs): add GitHub Issues/PRs to Linkcheck ignorelist by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1642
* Ensure that we allways spell vLLM with the same casing that the proje… by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1644
* Document the need to set the `NVIDIA_API_KEY` in the Redis example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1678
* Add documentation for langsmith evaluators by @pastorsj in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1643
* Organize alternate source/package install commands into tabs by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1737
* Cleanup vale vocabulary by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1745
### Other Changes
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1275
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1279
* Revert langchain version update in example for dynamo by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1299
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1302
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1325
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1396
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1413
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1461
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1467
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1468
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1470
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1471
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1473
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1474
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1481
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1487
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1488
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1496
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1497
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1502
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1504
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1510
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1511
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1517
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1519
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1521
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1523
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1524
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1527
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1531
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1532
* Forward-merge release/1.4 into develop by @rapids-bot[bot] in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1534

## New Contributors
* @bledden made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1564
* @pastorsj made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1567

## [1.4.1] - 2026-02-09

### 🐛 Bug Fixes
* fix(serve): ensure a single event loop for python 3.11 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1558

### 📚 Documentation
* Document new `nat serve` CLI flags by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1562

**Full Changelog**: https://github.com/NVIDIA/NeMo-Agent-Toolkit/compare/v1.4.0...v1.4.1

## [1.4.0] - 2026-02-02

### 🚀 Notable Features and Improvements
- [**LangGraph Agent Automatic Wrapper:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/examples/frameworks/auto_wrapper/langchain_deep_research/README.md) Easily onboard existing LangGraph agents to NeMo Agent Toolkit. Use the automatic wrapper to access NeMo Agent Toolkit advanced features with very little modification of LangGraph agents.
- [**Automatic Reinforcement Learning (RL):**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/docs/source/improve-workflows/finetuning/index.md) Improve your agent quality by fine-tuning open LLMs to better understand your agent's workflows, tools, and prompts. Perform GRPO with [OpenPipe ART](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/docs/source/improve-workflows/finetuning/rl_with_openpipe.md) or DPO with [NeMo Customizer](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/docs/source/improve-workflows/finetuning/dpo_with_nemo_customizer.md) using NeMo Agent Toolkit built-in evaluation system as a verifier.
- [**Initial NVIDIA Dynamo Integration:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/examples/dynamo_integration/README.md) Accelerate end-to-end deployment of agentic workflows with initial Dynamo support. Utilize the new agent-aware router to improve worker latency by predicting future agent behavior.
- [**A2A Support:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/docs/source/components/integrations/a2a.md) Build teams of distributed agents using the A2A protocol.
- [**NeMo Agent Toolkit Safety and Security:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/examples/safety_and_security/retail_agent/README.md) Strengthen safety and security of workflows by simulating scenario-based attacks, profiling risk, running guardrail-ready evaluations, and applying defenses with red teaming. Validate defenses, profile risk, monitor behavior, and harden agents across any framework.
- [**Amazon Bedrock AgentCore and Strands Agents Support:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/docs/source/components/integrations/frameworks.md#strands) Build agents using Strands Agents framework and deploy them securely on Amazon Bedrock AgentCore runtime.
- [**Microsoft AutoGen Support:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/docs/source/components/integrations/frameworks.md#autogen) Build agents using the Microsoft AutoGen framework.
- [**Per-User Functions:**](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.4/docs/source/extend/custom-components/custom-functions/per-user-functions.md) Use per-user functions for deferred instantiation, enabling per-user stateful functions, per-user resources, and other features.

### 🚨 Breaking Changes
* Update weave trace identifiers by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1055
* feat: switch calculator functions to a single function group by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/954
* Use Pydantic `SecretStr` fields for all sensitive values by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1123
* Migrate Zep Cloud integration from v2 to v3 API by @jackaldenryan in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1122
* feat!(llm): exclude unset fields in model dump for all LLMs and Embedders by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1143
* Documentation Restructure by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1231
* Implement Per-User Function Instantiation by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1206
* Remove `default_user_id` from `GeneralConfig` to prevent unsafe per-user workflow sharing by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1282
* chore: update dependency package versions for 1.4 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1316
* improvement: change Function Group separator to `__` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1328
* Refactor MCP Frontend: Move to nvidia-nat-mcp package by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1332
* chore: update `nvidia-nat-all` and add documentation by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1340
### ✨ New Features
* Add DBNL Telemetry Exporter by @dbnl-renaud in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1111
* Add default Phoenix session tracking support by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1132
* Add support for workflow configuration inheritance by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1152
* Add `Middleware` and native support for `FunctionMiddleware` for all functions by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1130
* Add support for a customizable MCP service account auth provider by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1176
* Introduce vanna text2sql by @jiaxiangr in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/974
* Strands integration by @ronjer30 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1063
* NAT A2A Client & Server Support by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1147
* Introduce Finetuning Harness for In-Situ Reinforcement Learning of Agentic Workflows by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1221
* Add Support for NeMo Customizer to Finetuning Harness by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1241
* Register per-user `ReAct` agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1274
* dynamo llm integration with examples, analysis, and custom predictive routers by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1242
* Add a bridge between NAT and A2A auth mechanisms by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1232
* Migrate the a2a client implementation to per-user mode by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1281
* Add weave feedback integration for chat interactions by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/781
* Extend Middleware interface with pre/post invoke hooks and add DynamicFunctionMiddleware by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1216
* Agent Safety And Security Engine by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1262
* Microsoft Autogen Framework Integration [Synopsys] by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1330
* Implement per-user resource usage monitoring endpoint by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1280
* Add automatic wrappers for LangGraph Agents by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1322
* Make All CLI Commands Plugin-Discoverable by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1346
* feat: Add AutoMemoryWrapper agent for automatic memory management by @jackaldenryan in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1137
* Add health endpoint to FastAPI server by @antoniomtz in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1466
### 🔧 Improvements
* Add a configurable memory profiler for the MCP frontend by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/961
* Optimize retry logic with memory management improvements by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1014
* Refactor to make `model_name` an optimizable field across LLMs by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1020
* Added new agent and example utilizing the OpenAI Responses API by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/414
* Include input and output messages in weave observability traces by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1050
* Allow attaching arbitrary attributes to Weave traces by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1057
* feat: nat optimizer support for Optuna GridSearch  by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1076
* Lint fixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1097
* Make the `run_workflow` method a part of the core API by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1098
* Support Redis password authentication by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1110
* Update example notebook to use the `run_workflow` function by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1113
* Add E2E tests for Simple RAG Example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1114
* Add E2E test for ADK demo example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1115
* Cleanup E2E tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1116
* Update password fields to use Pydantic `SecretStr` type by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1118
* Update fastapi version by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1117
* Support custom MCP server implementations by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1087
* Add reference to NAT job_id in Weave evaluation attributes by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1140
* Add evaluator reasoning to Weave score logs by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1141
* Add E2E tests for notebook examples by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1128
* Add E2E test for simple auth example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1148
* Support Unix shell-style wildcards in dataset filter configuration by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1146
* Add optional TTL configuration for Redis object store by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1157
* Local sandbox improvements by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1162
* Forward merge 'release/1.3' into develop by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1135
* feat: relax temperature bounds to be model-specific by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1172
* Update the `test_lifetime_task_timeout` test to not take 60s by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1171
* Ensure that the compatibility loader is removed after each test by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1177
* Add an E2E test for Simple Calculator Galileo observability example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1095
* Improve haystack_deep_research_agent example by @mpangrazzi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1170
* Add a simple evaluate_item endpoint by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1138
* Remove work-around for qdrant/qdrant-client#983 by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1186
* Provide a method for adding routes at the root level of the NAT-MCP server by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1187
* Silence warnings being emitted during tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1189
* Work-around slow import issue for google-adk by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1192
* Remove `pytest-pretty` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1193
* Add E2E test for RagaAI Catalyst by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1194
* Create TTC Functions for Multi-LLM Generation by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1203
* Add a Kaggle MCP usage example by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1209
* Security and Lint updates for AgentCore Deploy by @BuildOnCloud in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1220
* Add a tabular output for evaluation results by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1239
* Update finetuning docs and add harness to workflows guide by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1245
* Update README for RL Example by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1252
* Mark wheels with a beta tag as `ready` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1284
* fix: uv.lock update for nat_react_benchmark_agent by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1285
* Add rules to try and catch a bug where `default=''` is used for a `SecretStr` field by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1304
* dynamo unit test patch and cleanup by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1303
* fix: AWS AgentCore IAM policy rules and example prerequisites  by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1315
* Update copyright year by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1317
* Fix: add parent-child lineage to trace/span exporter attributes by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1320
* changed to simplified  system prompt and properly handle no inputs by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1307
* Add configurable description for sequential executor by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1293
* Add early exit mechanisms for Sequential Executor by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1289
* chore: bump github actions version to v6 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1334
* Implement Non-session-aware Per-user `MCPClient` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1253
* Add Configuration Preservation to Evaluation Output by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1336
* chore: bump langchain deps; regenerate uv.lock by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1333
* Remove stray file unintentionally added to the repository by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1339
* Rename Sequential Executor input parameter for compatibility with generate endpoints by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1291
* Implement CLI Plugin Discovery System by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1341
* Improve Safety and Security Engine README by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1344
* Add documentation specific rules to `.coderabbit.yaml` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1348
* Improves finetuning end status logging by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1350
* chore: update NAT UI submodule by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1352
* Update the build_wheel CI stage to always build wheels with matching version dependencies by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1343
* Update langsmith.xlsx to match data in langsmith.csv by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1360
* Clean up SWE-bench example: Remove unmaintained predictor and migrate to remote datasets by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1361
* chore: update ui submodule, semantic-kernel, and langchain versions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1369
* Reorganize A2A Examples for Clarity by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1368
* add support for langchain agents that are wrapped as async context managers by @gfreeman-nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1371
* chore: bump urllib3+langchain; specify werkzeug as transitive dep by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1375
* chore: speed up tests by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1378
* Decouple HuggingFace LLM provider from LangChain dependency by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1367
* Add code owners for example data directories by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1379
* Fix Windows path parsing in find_package_root by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1380
* chore: update nvidia_nat_weave > weave > fickling dependency by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1386
* Add a pre-commit script to ensure output cells of notebooks are cleared by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1381
* Increase the time limit for the test stage by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1400
* Expose Dask `memory_limit` config by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1401
* Standardize RAG service response schema parsing by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1406
* Fix/simplify event loop test by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1405
* fix: correct ReWOO planner prompt JSON example format by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1410
* Add pytest-timeout and set a global 5min timeout by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1411
* Expose Dask threads per worker by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1408
* Handle consecutive status check failures with retry logic in DPO trainer adapter by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1415
* Fix multi_frameworks workflow CI failure  by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1418
* Update middleware to use FunctionGroup.SEPARATOR for function matching by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1448
* Update A2A docs by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1447
* Update the build_wheel CI script to test that built wheels are installable by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1457
* Add websocket MCP auth check script (no UI) by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1465
* docs: Restore Llama config docs in simple_web_query_eval README by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1472
* fix: dynamo multi-worker deployment shell script update by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1479
* update package versions in uv.lock; update UI submodule by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1469
* Update Dask by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1478
* Improve Safety and Security retail agent docs by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1492
* improvement(adk-example): update example to prefer NVIDIA NIM by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1495
* add name attribute to FunctionBaseConfig for workflow naming in span exporter by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1482
* chore: prefer non-required packages are manually installed by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1516
* chore: remove huggingface extra by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1525
### 🐛 Bug Fixes
* Ensure CI uses `--first-parent` when calling `git describe` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/940
* Fixes to detect optional parameters in tool conversion used by "nat mcp serve" by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1126
* Mini Patch ReWOO Test Failure by @billxbf in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1155
* Fix documentation version switcher by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1159
* Ensure that the `ADKProfilerHandler` patches are not applied more than once by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1175
* Fix `documentation_checks.sh` script to run on MacOS by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1178
* Add bind_tools and bind methods to LangChainTestLLM  by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1181
* Truncate long error messages by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1182
* Ensure jq is installed prior to running integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1183
* fix(azure-openai): ensure api_version is specified by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1185
* Replace `nest-asyncio` with `nest-asyncio2` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1190
* Bug/strands unit tests by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1196
* Fix: Add ca-certificates to simple_calculator Dockerfile by @rmalani-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1201
* Use secret value for client_secret in OAuth client by @dzmitryv111111 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1198
* Fix the `aiq_compatibility_span_prefix` fixture by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1199
* Add `model_name` as a computed field to `AzureOpenAIModelConfig` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1214
* Enable observability for individual function calls in MCP server by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1234
* Update the `nvidia-nat-vanna` dependency on nvidia-nat to declare plugins using the square bracket form by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1238
* Use a local Piston server for E2E integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1244
* Fix ReAct agent TypeError with LiteLLM and Anthropic models by @sjarmak in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1251
* Adopt fixes for image generation by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1286
* Unify the `user_id` adding logic to `context_state` for multiple CLI commands by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1287
* Fix MCP workflow entry function handling by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1277
* Fix bug where `SecretStr` fields defaulting to an empty string were not being instantiated by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1298
* Fix `TypeConverter` not able to handle `Union` type conversion by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1301
* Revert version specification to 1.4 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1312
* Change the `url` field in `ImageUrl` model from `HttpUrl` to `str` by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1314
* Add error handling to E2E test report script by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1319
* Fix notebook E2E tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1321
* Update openpipe-art to version 0.5.4 by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1323
* Fix simple_calculator protected a2a server installation issues by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1326
* Improve Multi-User Testing Instructions in Math Assistant A2A Example  by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1329
* Resolve dependency conflicts from `nvidia_nat_openpipe_art` package by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1331
* Add missing `tzdata` package to Docker image by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1337
* Fix CI failures: RAG recursion and eval assertion  by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1347
* Fix A2A Client CLI Commands After Multi-User Migration by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1353
* Revert system prompt for react agent's prompt by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1358
* fix: strip remaining occurrences of `.` for function groups by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1362
* Update weave to latest version, resolves a conflict with autogen by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1363
* Update `FunctionGroup` separator in MCP client CLI by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1359
* Fix training cancellation 404 error by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1364
* chore: ensure all installable examples are specified in root `pyproject.toml` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1373
* For tagged and nightly builds use GIT_TAG as-is by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1376
* bug fix: Dynamo SGLang Startup Script Cleanup by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1357
* fix: Amd64 Support for Bedrock Strands Demo by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1377
* Update currency agent A2A example instructions to use openai models by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1372
* fix: langchain<>huggingface integration by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1382
* Async endpoint improvements by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1374
* Fix/agno flaky test release 1.4 by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1383
* fix: update `config_inheritance` example with proper setup by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1384
* fix: update configs for autogen example; fix MCP tool wrapping by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1387
* Fix nvbug: SSL cert verification and FD exhaustion in email_phishing_analyzer Docker build by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1389
* Fix issues with haystack deep research agent example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1388
* Update help string and doc for "nat run --input_file" by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1390
* autogen demo: LA traffic example by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1426
* Update test models to nemotron 3 and fix test assertions by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1425
* Re-generate several dataset in examples by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1427
* fix(oauth2): Add client_id to refresh_token request for MaaS OAuth servers by @andywy110 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1421
* Fix token usage statistics and image viewing in Profiler Agent by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1428
* Update deep research notebook with `Nemotron` models and clearer instructions by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1436
* fix(eval): prevent awaited coroutine reuse on Exception by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1438
* fix(weave): ensure contextmanager protocol is implemented for weave mock by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1439
* fix(deps): version specifiers with major.minor.patch should not use `~=` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1452
* Update models and inputs `langgraph_deep_research` notebook to enhance performance and consistency by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1444
* Fix MCP tool UI display by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1462
* Fix CI failures: Complete Llama→Nemotron migration for remaining exam… by @mnajafian-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1464
* Fix concurrent async generate requests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1498
* Remove the task_timeout from the a2a sample config files by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1508
* Escape special characters in Redis user_id for vector search by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1494
* chore: update UI submodule to have latest fixes by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1522
* Fix LLM calling actions not traced in `phoenix` when running `nat serve` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1520
* fix(testing): guard huggingface integration test with importorskip by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1535
### 📝 Documentation Updates
* docs: initial nat optimizer notebook by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1053
* doc: cleanup notebook 6 (nat optimize) and alert triage agent optimization by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1125
* docs: getting started notebook 7 - mcp client and server setup using NAT by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1145
* docs: renumbering the getting started notebooks by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1149
* Enhance documentation for Strands Agents integration by @ronjer30 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1205
* Updates to AWS AgentCore README and scripts by @ronjer30 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1208
* google-adk version upgrade by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1217
* tests: remove obsolete conftest by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1219
* Restructuring and reorganizing workflows by @lvojtku in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1173
* Update Cursor rules to use the new naming guidance by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1273
* Define terms in documentation on first use, and refer back to definition when used in other documents by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1254
* Add support matrix for RL  by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1327
* Update README instructions for consistency and clarity by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1338
* Add documentation compatibility redirects for old 1.3 urls by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1351
* Update Python version to 3.13 in README example by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1366
* Fix `kaggle_mcp` example input by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1395
* docs: fix docker run commands for local LLMs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1398
* Update `langchain_deep_research` documentation to mention Anthropic API key is needed by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1402
* docs: add deepwiki badge; update troubleshooting to mention conda by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1412
* docs: add complexity levels to all examples by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1422
* bug fix: dynamo integration - model download and instructions clarification by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1420
* Add no cache installation to ART by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1424
* fix: strands demo reliability improvements by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1429
* docs: nat-dynamo startup scripts improved envar documentation by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1443
* docs: add conda install warning to installation.md by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1446
* docs: add CUDA prereq warning to examples by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1455
* Minor cleanup to Simple Calculator Eval documentation by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1463
* docs: dynamo readme simplification and hardware requirements cleanup by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1509
* Update RL README with OpenAI API key setup and adjust commands by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1514
* docs: dynamo integration performance comparison docs by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1515
* Update documentation for prerequisites and logprobs clarification by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1530
* docs: add migration guide for 1.4 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1533
* docs: 1.4 changelog and release notes by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1544
* Update README for 1.4 Release by@mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1546

### 🙌 New Contributors
* @dbnl-renaud made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1111
* @mpangrazzi made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1170
* @jiaxiangr made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/974
* @ronjer30 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1063
* @rmalani-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1201
* @dzmitryv111111 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1198
* @BuildOnCloud made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1220
* @sjarmak made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1251
* @andywy110 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1421

## [1.3.1] - 2025-11-07

### 📦 Overview
This is a minor release with documentation updates, bug fixes, and non-breaking improvements.

### ✨ New Features
* feat: Add claude-sonnet-4.5 support by model-gating `top_p` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1134
* Add support for arbitrary JSON body types in custom routes by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1163
### 🐛 Bug Fixes
* bug: fix non json serializable objects in config by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1112
* fix ADK demo multi-user session by @antoniomtz in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1120
* Fixes to detect optional parameters in tool conversion used by "nat mcp serve" by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1133
* Async Chat fixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1131
* Fix code concatenation issue with `code_execution_tool` when using a Piston server by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1154
* Fix documentation version switcher by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1167
### 📝 Documentation Updates
* Misc Documentation Fixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1136
* Document the need to install `nvidia-nat-test` prior to using `ToolTestRunner` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1150
* Update reasoning diagrams by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1153
* Update Quick Start UI documentation by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1156
* Add `security-considerations.md` document by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1168
* docs: 1.3.1 changelog by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1166

### 🙌 New Contributors
* @antoniomtz made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1120


## [1.3.0] - 2025-10-24

### 🚀 Notable Features and Improvements
* [ADK Support](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/reference/frameworks-overview.md): Supports Google Agent Development Kit (ADK). Adds tool calling, core observability, and LLM integration in this release.
* [Control-Flow Agents](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/workflows/about/index.md): [Sequential Executor](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/workflows/about/sequential-executor.md) (Linear Agent) and [Router Agent](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/workflows/about/router-agent.md) now control flow patterns of tool calls and sub-agents.
* [Function Groups](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/workflows/function-groups.md): Packages multiple related functions together so they share configuration, context, and resources.
* [Hyperparameter Agent Optimizer](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/reference/optimizer.md): Automates hyperparameter tuning and prompt engineering for workflows.
* [Introductory Notebook Improvements](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/examples/notebooks/README.md): Reorganizes getting started notebooks and adds Open in Colab links.
* [LLM Improvements](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/workflows/llms/index.md)
  - Adds LiteLLM Provider
  - Supports GPT-5 (`/chat/completions` endpoint only)
  - Adds Nemotron thinking configuration
* [MCP Improvements](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.3/docs/source/workflows/mcp/index.md)
  - Supports `streamable-http` - `sse` is no longer the default transport type.
  - Supports initial authorization - Enables connecting to MCP servers that require authentication.
  - Supports multiple MCP tools from a single configuration - Pulls in entire tool sets published by MCP servers or filters them based on user configuration.
  - Enhances CLI utilities for MCP servers and clients - Improves the `nat mcp` sub command for querying, calling, and listing tools.
* Python 3.13 support

### 🚨 Breaking Changes
* Redis Configuration Changes in @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/649
* MCP enhancements: improves server config and adds support for all transport types (stdio, streamable-http) by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/718
* Move MCP client to a separate sub-package by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/768
* Signature change for `BaseAgent` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/757
* Builtin GitHub tools switched to Function Groups by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/684
* Fix chat history support in tool_calling_agent by @gfreeman-nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/837
* Change `nat mcp` to a command group with `serve` and `client` subcommands by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/811
* Builder `get_*` functions should be marked `async` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/834
* MCP Client Auth Support (part-2) by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/854
* ReWOO Agent Workflow Refactoring (Dependency DAG for async Executor). by @billxbf in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/861
* Reduce phoenix dependencies by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/985
* Remove example with poor performance by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1011
* Deprecate the `WeaveTelemetryExporter.entity` field by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1016
* Syncing UI submodule to bring secure proxy server updates by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1044

### ✨ New Features
* Add features `nat workflow create` a versioned dependency and `data` and symlinks folder by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/639
* Feature: Azure OpenAI LLM provider and client by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/643
* Timezone Support for `datetime` Tool and Normalize Response Time Handling by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/660
* Feature: GPT-5 Support by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/664
* Customize Log Truncation in Config by @RohanAdwankar in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/723
* feat: Support for Nemotron thinking configuration by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/717
* Track agent system prompt in config and add config to skip maintenance check by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/724
* Add `nvidia-nat-data-flywheel` subpackage with NeMo Data Flywheel integrations by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/716
* Enhance `ProcessingExporter` system to support redaction of content in telemetry traces by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/751
* feat: Python 3.13 support by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/761
* Add test LLM provider to support testing by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/764
* Support additional provider parameters in LLM and Embedder config by @YosiElias in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/749
* Add return_direct option to tool_calling_agent for direct tool responses by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/775
* Enable MCP auth for NAT MCP clients by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/752
* Add function group filtering by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/807
* Implement `Sequential Executor` tool by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/806
* Add a /debug route to NAT MCP frontend to expose MCP tools by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/813
* MCP OAuth2 Token Introspection Validator by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/809
* [Synopsys] Feature: Google ADK Integration by @saglave in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/726
* Add a blueprint for Haystack Deep Research Agent by @oryx1729 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/461
* fix: re-add litellm after accidental removal by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/852
* Add `mcp/client/tool/list` endpoint by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/853
* feat: LiteLLM support for LangChain/LangGraph, Agno, CrewAI, LlamaIndex by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/881
* Add configurable token storage to MCP auth by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/883
* feat: Improve the developer journey for example notebooks by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/912
* feat: Add .env loading support to NAT cli by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/952
* feat: make built-in agents input adaptable by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/959
* UI submodule update 1.3 by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1002
* feat: switch to nemotron reasoning models by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1036

### 🔧 Improvements
* Collapse the `docs` dependency group into the `dev` dependencies group by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/591
* Forward-merge release/1.2 into develop by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/679
* Forward-merge release/1.2 into develop by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/690
* Weave: Group workflow traces under the parent evaluation call by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/663
* Misc release script improvements by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/692
* Fix `pytest` fixture deprecation warning by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/698
* Adopt ruff in CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/694
* Upload test results to codecov by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/699
* Add Coderabbit config by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/710
* Allow custom post-processing of EvalInput after the workflow is run by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/701
* Adding a Needs Triage label to issues which are created externally by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/700
* Add fixtures allowing e2e tests to be optionally skipped upon missing environment variables by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/720
* Enable running e2e tests for nightly CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/727
* Enable the forward merger plugin of the rapids ops bot by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/728
* Ensure error reporting and propagating in a consistent pattern by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/722
* Improve input normalization of `ReAct` agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/730
* Update version of numpy to be more recent by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/746
* chore: update LangChain and LangGraph versions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/780
* Refactor OTLPSpanHeaderRedactionAdapterExporter to support multiple headers and Span tags by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/767
* Require approval from the `nat-dep-approvers` group for dependency changes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/782
* Add `tool_call_max_retries` option to ReWOO agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/785
* Add NAT Agent Hyperparameter Optimizer by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/650
* Deprecating `use_uvloop` from general section of the config. by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/794
* Report nightly test results by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/797
* Expanding nightly E2E tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/812
* Move MCP Client functionality to function groups by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/814
* Add `raise_tool_call_error` option to `ReWOO` agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/819
* Improved Dask shutdown by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/825
* fix: improve Google ADK structure and fix callback handlers for tools and LLMs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/848
* Skip some tests in `test_mcp_client_base.py` to avoid blocking CI by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/850
* Implement OAuth2 security test coverage by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/862
* Console Auth Flow Exception Improvement by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/867
* Simplify simple-calculator MCP example by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/874
* ReWOO typing enhancements; more ruff checks; prefer `langchain-tavily` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/872
* Mandate user id for MCP oauth2 authentication by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/873
* chore: bump nat-ui submodule by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/876
* Add additional E2E tests for examples by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/849
* Include branch name in nightly test report by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/879
* Improve new workflow template by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/851
* Enhance OpenAI Chat API Compatibility by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/889
* chore: additional workflow template cleanup by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/899
* Add hierarchical IDs for consistent telemetry and reporting by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/863
* Perform vale spelling checks on notebooks by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/896
* Implement deprecated decorator for deprecation notices by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/904
* Implement session aware MCP client routing by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/898
* feat: Improve the developer journey for example notebooks (part 2) by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/913
* Set the title warning to an error by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/918
* Improve multi-user MCP client handling by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/922
* Avoid Pydantic serialization warning triggered by tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/925
* fix: haystack deep research agent must be part of examples by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/927
* Silence several warnings being emitted by the tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/928
* UI submodule update by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/932
* Add ADK to TestLLM by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/937
* Add opensearch service to CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/944
* Add an integration test for the custom route front-end example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/945
* fix: move Google ADK agent example back to ADK example by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/943
* Add a docker compose yaml for running integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/946
* Clean up MCP logs by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/957
* Limit when we upload to artifactory by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/965
* Add security related warnings to MCP auth documentation by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/979
* Add E2E test for the simple calculator HITL example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/984
* Add additional E2E tests for examples  by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/986
* Add an E2E test for the simple calculator MCP example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/990
* Add E2E test for Redis Memory example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/994
* Enable Chat History for WebSocket Messages by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/999
* fix: explicitly add `tool.uv.managed = true` to pyproject.toml files by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1003
* fix: address coderabbit feedback given from forward merge PR by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1007
* Fix string concatenation by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/995
* Update backend corresponding to the MCP UI changes by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/988
* Add E2E tests for Simple Calculator Observability example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1019
* fix: update authlib by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1017
* feat: unify wording for agent docs; clarify local LLMs; update telemetry package by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1042
* Always perform wheel builds in nightly CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1046
* docs: getting started notebook no. 1-5 cleanup by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1039
* fix: reintroduce `--all-files` to pre-commit CI by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1048
* Add E2E test for Langfuse observability example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1047
* Refactor Optimizer Documentation for Clarity by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1026
* Move pareto visualzation section to docs from example by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1064
* Add location for prompt optimization functions by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1077
* Fix WebSocket HITL Response Schema and Update UI Submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1079
* Add E2E test for Simple Calculator LangSmith observability example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1083
* feat(mcp): allow MCP Server `--tool_name` filter to reference function groups by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1093
* Add gRPC Protocol Support to OTLP Span Exporters by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1102

### 🐛 Bug Fixes
* Toolcalling prompt by @gfreeman-nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/617
* Fix missing f-string prefixes in error messages by @YosiElias in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/686
* Configure `setuptools_scm` to use the `--first-parent` flag by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/693
* Persist User Message ID For HTTP Connections by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/696
* fix(pytest): suppress upstream pydantic warning from mem0 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/709
* fix(`ModelGatedFieldMixin`): support multiple and indirect inheritance; rename to `GatedFieldMixin` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/707
* Configure coderabbit not to apply conflicting labels by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/714
* Add missing implementation of abstract methods of `ToolTestRunner` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/729
* fix: Improved model detection/rules for `ThinkingMixin` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/733
* Set `StreamHandler` to use `sys.stdout` in `console` registered logging method by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/742
* Add observability support when using MCP front end by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/741
* Fix issues in GPU Sizing Launchable Notebook by @nv-edwli in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/747
* fix(llm): resolve patch order to apply retry before thinking by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/750
* Remove conflicting/redundant `langchain-milvus` deps by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/754
* Update weave to 0.52 to handle incompat with gql 4.0.0 by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/755
* fix: include `thinking` in model_dump for `serve` config serialization by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/771
* Update MCP client readme to use the streamable-http example by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/777
* Fix async endpoints when using multiple workers by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/725
* fix: ensure `model_dump` excludes `None` fields when appropriate by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/772
* Fix workflow create documentation and command by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/790
* Fix `run_ci_local.sh` to not prompt for username/password by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/792
* Fix NAT FastAPI front end with Stdio-MCP server fails to initialize by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/788
* Enable agent optimizer and refine LangChain callback handling. by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/796
* fix(cli): nat workflow create should validate workflow name by @Akshat8510 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/787
* Fix issue where optimizable params are in model dump by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/801
* Prevent retry storms in nested method calls by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/803
* Fix the `test_unified_api_server` integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/804
* Fixes `chat_completion` returning wrong type and substitute `.content` with `.text()` by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/802
* Move visualization import into method for Optimizer by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/810
* fix: ensure workflows set a `FunctionGroup`s `instance_name` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/815
* Make workflow name and description configurable as MCP tools by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/816
* fix: ensure `ContextVars` are all properly initialized by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/822
* Update RedisEditor to retrieve full document data from Redis when using get_memory tool by @thepatrickchin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/823
* fix: correct logic for `test_unified_api_server.py` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/826
* Fix `TraceAdapterRegistry` lookup errors in `SpanToDFWRecordProcessor` by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/831
* Fix `test_azure_openai_minimal_agent` test by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/832
* Avoid calling 'git lfs install' as CI already performs this by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/833
* Add missing dependencies by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/835
* Enable running tests for examples by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/838
* fix: Ensure console front-end validation is called by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/844
* Fix tests under `examples/`, remove all pytest `skip` markers by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/846
* Fix `chat_history` processing logic in ReAct agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/847
* Improve robustness of MCP client remote tool calling  by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/840
* Fix swallowing client errors bug by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/841
* Declare `pip` as a direct dependency  by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/871
* Improve the re-connect handling mechanism for MCP with auth by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/875
* fix: ensure registration of adk demo functions; reduce warnings by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/885
* Fix problem with displaying MCP tools via the client CLI commands by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/888
* Revert "mcp-client-cli: Note that client and server transports must match." by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/892
* Fix Google ADK Demo registration by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/901
* fix: haystack deep research example test failure by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/910
* fix: Improve version detection for prerelease workflow creation by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/911
* fix: TTC must await get_function from builder by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/914
* fix: Docker must redeclare args in multi-stage builds; fix path in docs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/916
* fix: pin uvicorn to prevent nest_asyncio patch error by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/929
* Resolve cancel scope error in MCP session cleanup with lifetime task by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/931
* fix: import error for weave sanitize by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/934
* fix: add missing awaits for get_memory_client by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/935
* Update package metadata by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/938
* fix: ensure console logging is configurable by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/947
* Enable the upload step for the release branches in nightly builds by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/953
* fix: custom plot charts function should error on invalid chart types by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/949
* Attempt to fix wheel metadata by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/958
* fix: ensure mcp client can load exported function group functions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/960
* fix: Dockerfiles must not use any arg expansion on `COPY --from` lines by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/962
* fix: tracing in configs, clarify directions for simple web query by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/968
* Fix profiler agent tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/969
* Fix the simple calc hitl example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/970
* Fix the profiler agent E2E test by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/975
* fix: small changes to improve reliability of getting started notebooks by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/989
* Fix reasoning models ending with v1 to use detailed thinking format by @jiayin-nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/980
* fix: Update system message (if exists) for thinking injection by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/987
* fix: improve agent-to-agent calling by simplifying pydantic model by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/993
* fix: langchain web ingest script must not always add CUDA documents by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1018
* Suppress error log generated when terminating NAT MCP server with `ctrl + C` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1022
* docs: prevent coderabbit from applying common labels by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1029
* Fix MCP auth redirect handling for remote-ssh and update docs by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1023
* Fix broken E2E tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1033
* Fixing the repeated step id bug by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1032
* fix: update mcp test to not patch multiple times by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1045
* Keep original `NaN` or `null` scores from LLM judge in eval output  by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1058
* fix: eval integration test should inspect Ragas evaluators by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1067
* fix: pin langchain to prevent upgrade by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1074
* fix: strip rc package from notebook by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1081
* fix: apply coderabbit suggestions from forward merge by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1089
* fix: generalize eval test by reducing assumptions by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1090
* fix(mcp-client): support anyOf and oneOf when constructing schemas by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1094
* fix(rewoo): replace placeholder IFF type is `str` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1105
* fix(examples-hitl): `RetryReactAgent` must work with function groups by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1106

### 📝 Documentation Updates
* fix(docs): Update Phoenix URL by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/721
* Add Dynatrace as otel export destination by @robertjahn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/736
* Add GPU Sizing Launchable Notebook to ``notebooks`` directory by @nv-edwli in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/738
* Adjust GPU Sizing Launchable Notebook by @nv-edwli in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/739
* docs: use https GitHub URL for easier installation and contribution by @mengdig-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/743
* docs: add notes on `nat eval` requiring `[profiling]` sub-package by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/769
* docs: add supported platforms to README and Installing Guide by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/766
* Add cursor rules for `test_llm` from `nvidia-nat-test` package by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/774
* Remove issue #72 from list of known issues by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/779
* Add 'LangGraph' in locations where 'LangChain' appears by @zhongxuanwang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/778
* Document async endpoint functionality by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/786
* Document the NeMo-Agent-Toolkit-Examples repo by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/793
* Add GitHub Release Notes Template by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/808
* Move router agent to `control_flow` category by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/817
* docs: update example README to match current examples; move `haystack_deep_research_agent` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/866
* Add Tracing Exporters configuration guide for Dynatrace by @robertjahn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/856
* MCP authentication Overview Doc by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/877
* Optimizer doc fix by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/884
* PyPi package install README updates by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/886
* mcp-client-cli: Note that client and server transports must match. by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/887
* Fix notebook link to install instructions by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/890
* Add a note that the transport on the MCP client andMCP  server need to match by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/893
* fix: documentation CLI tree update by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/900
* Update MCP related CLI commands in `cli.md` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/903
* Update CLI Docs for Optimizer by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/902
* docs: add note about increasing file descriptor limit by @nouraellm in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/897
* Add sizing calc summary in the main CLI docs by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/908
* Add missing plugins to list in `installing.md` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/906
* Include plugins in the staged API tree for documentation builds by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/909
* docs: Add nat object-store documentation to CLI docs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/907
* fix: ReWOO example must properly escape quotes in string by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/915
* docs: Clarify MinIO directions for simple_web_query_eval by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/917
* fix: Prefer OpenAI schema for ReAct and Tool Calling Agents by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/923
* feat: Enable GFM-style Mermaid code blocks in Sphinx by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/924
* docs: update top-level README with libraries; remove outdated uvloop by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/926
* Update UI Submodule and Reference Docs by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/939
* Update sizing calc with pre-requisites by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/942
* docs: update Using Local LLMs (model name and directions) by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/941
* docs: clarify the need for a virtual environment in setup by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/948
* docs: clarify the need for a separate venv for local vLLM by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/950
* docs: improve automated description example; hoist Milvus to top-level by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/963
* Document running integration tests locally by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/966
* Update MCP documentation for consistency and clarity  by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/977
* docs: update create workflow guide by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/983
* docs: remove duplicate line in MCP authentication documentation by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/982
* ReWOO doc and test example fix by @billxbf in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/997
* fix: update notebook cells to remove unnecessary comments by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1008
* Update Migration Guide with Guidance on API data model changes by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1012
* Resolve Doc Build Issues by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1015
* Fix misplaced sample output in the MCP client doc by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1021
* fix: correct file paths in evaluate documentation by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1024
* docs: update migration guide for 1.3 by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1027
* docs: update the automated function description example by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1028
* docs: Fix missing await in memory documentation examples by @jackaldenryan in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1035
* docs: update ADK demo example; add framework documentation by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1040
* Added documentation for the data flywheel observability plugin by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1031
* Document clearly that auth is not supported on the MCP server side by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1043
* docs: update function groups documentation by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1025
* docs: add google colab links by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1051
* Added a note in the MCP doc for directly referencing a MCP tool within a client by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1052
* Update `evaluate.md` to add options to avoid `[429] Too Many Requests` errors by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1056
* docs: document observability provider support by providers by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1060
* Document writing E2E integration tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1062
* docs: document observability provider requirements by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1059
* docs: improve documentation for `nat eval` output files by @bbednarski9 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1061
* docs: update function group documentation and object store example by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1065
* docs: update Ragas docs; remove RAG references from Ragas by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1066
* docs: fix dynatrace OTLP link by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1069
* docs: clarify evaluators output files by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1068
* docs: add documentation for ThinkingMixin by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1071
* Minor documentation for LangSmith tracing by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1075
* docs: use github and sphinx flavored admonitions where appropriate by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1078
* Added summary and made doc changes to align with standards by @lvojtku in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1085
* docs: clarify that function groups can be used as part of `tool_name` list by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1092
* Improve Readme for 1.3 Release by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1100
* docs: 1.3 changelog by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1070

### 🙌 New Contributors
* @zhongxuanwang-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/639
* @YosiElias made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/686
* @RohanAdwankar made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/723
* @robertjahn made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/736
* @nv-edwli made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/738
* @mengdig-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/743
* @Akshat8510 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/787
* @saglave made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/726
* @oryx1729 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/461
* @billxbf made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/861
* @nouraellm made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/897
* @jiayin-nvidia made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/980
* @bbednarski9 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/989
* @jackaldenryan made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/1035

## [1.2.1] - 2025-08-20
### 📦 Overview
This is a documentation only release, there are no code changes in this release.

### 📜 Full Change Log
* Add a version switcher to the documentation builds https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/681

## [1.2.0] - 2025-08-20
### 📦 Overview
The NeMo Agent Toolkit, formerly known as Agent Intelligence (AIQ) toolkit, has been renamed to align with the NVIDIA NeMo family of products. This release brings significant new capabilities and improvements across authentication, resource management, observability, and developer experience. The toolkit continues to offer backwards compatibility, making the transition seamless for existing users.

While NeMo Agent Toolkit is designed to be compatible with the previous version, users are encouraged to update their code to follow the latest conventions and best practices. Migration instructions are provided in the [migration guide](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/docs/source/resources/migration-guide.md).

### 🚨 Breaking Changes
* Remove outdated/unsupported devcontainer by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/626
* Rename `aiq` namespace to `nat` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/618
* Update `AIQ` to `NAT` in documentation and comments by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/614
* Remove `AIQ` prefix from class and function names by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/606
* Rename aiqtoolkit packages to nvidia-nat by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/598
* Observability redesign to reduce dependencies and improve flexibility by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/379

### 🚀 Notable Features and Improvements
* [Authentication for Tool Calling](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/docs/source/reference/api-authentication.md): Implement robust authentication mechanisms that enable secure and configurable access management for tool invocation within agent workflows.
* [Test Time Compute](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/docs/source/reference/test-time-compute.md): Dynamically reallocate compute resources after model training, allowing agents to optimize reasoning, factual accuracy, and system robustness without retraining the base model.
* [Sizing Calculator](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/docs/source/workflows/sizing-calc.md): Estimate GPU cluster requirements to support your target number of users and desired response times, simplifying deployment planning and scaling.
* [Object Store Integration](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/docs/source/extend/object-store.md): Connect and manage data through supported object stores, improving agent extensibility and enabling advanced data workflows.
* [Enhanced Cursor Rules](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/docs/source/tutorials/build-a-demo-agent-workflow-using-cursor-rules.md): Build new workflows or extend existing ones by leveraging cursor rules, making agent development faster and more flexible.
* [Interactive Notebooks](https://github.com/NVIDIA/NeMo-Agent-Toolkit/tree/release/1.2/examples/notebooks): Access a suite of onboarding and example notebooks to accelerate agent workflow development, testing, and experimentation.
* [Observability Refactor](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/docs/source/workflows/observe/index.md): Onboard new observability and monitoring platforms more easily, and take advantage of improved plug-in architecture for workflow inspection and analysis.
* [Examples Reorganization](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.2/examples/README.md): Organize examples by functionality, making it easier to find and use the examples.

### 📜 Full Change Log
* Use consistent casing for ReAct agent by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/293
* Update alert triage agent's prompt by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/297
* Move Wikipedia search to separate file by @jkornblum-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/237
* Release documentation fixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/300
* Add a `pyproject.toml` to `simple_rag` example allowing for declared dependencies by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/284
* Update version in develop, in prep for the next release by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/294
* Add field validation for the evaluate API by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/311
* Intermediate steps: evaluation fix by @titericz in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/312
* Fix or silence warnings emitted by tests by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/305
* Add documentation for `load_workflow()` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/306
* Adding pytest-pretty for nice test outputs by @benomahony in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/194
* feat(telemetry): add langfuse and langsmith telemetry exporters #233 by @briancaffey in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/235
* Check links in markdown files by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/323
* Eval doc updates by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/322
* Add unit tests for the alert triage agent example by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/252
* Add support for AWS Bedrock LLM Provider by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/238
* Add missing import in `load_workflow` documentation by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/329
* propose another solution to problem[copy] by @LunaticMaestro in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/298
* Support additional_instructions by @gfreeman-nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/302
* Update installing.md by @manny-pi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/316
* Add an async version of the /generate endpoint by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/315
* Update trajectory eval documentation by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/338
* Rename test mode to offline mode by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/343
* Simplify offline mode with `aiq eval` by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/344
* fix mcp client schema creation in flat lists by @slopp in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/346
* Refactor for better prompt and tool description organization by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/350
* Extend `IntermediateStep` to support tool schemas in tool calling LLM requests by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/357
* Fix AttributeError bug for otel_telemetry_exporter by @ZhongxuanWang in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/335
* Update `OpenAIModelConfig` to support `stream_usage` option by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/328
* Rename to NeMo Agent Toolkit by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/359
* fix(phoenix): set project name when using phoenix telemetry exporter (#337) by @briancaffey in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/347
* Account for the "required fields" list in the mcp_input_schema by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/360
* Provide a config to pass the complete dataset entry as an EvalInputItem field to evaluators by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/355
* Simplify custom evaluator definition by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/358
* Add Patronus OTEL Exporter by @hersheybar in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/341
* Expand Alert Triage Agent Offline Dataset by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/369
* Add Custom Classification Accuracy Evaluator for the Alert Triage Agent by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/373
* Add `Cursor rules` to improve Cursor support for development by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/319
* Added LLM retry logic to handle rate limiting LLM without frequent Exception by @liamy-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/368
* Fixes Function and LambdaFunction classes to push active function instance names by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/374
* TunableRagEvaluator: Re-enable inheriting from the base abc by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/375
* Add Job ID Appending to Output Directories and Maximum Folders Threshold by @ZhongxuanWang in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/331
* Add support for custom functions in bottleneck analysis by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/380
* Persist chat conversation ID for workflow tool usage by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/326
* Add support for Weave evaluation by @ayulockin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/264
* Update the information displayed in the Weave Eval dashboard by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/390
* Allow non-json string outputs for workflows that use unstructured datasets by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/396
* Add aws region config for s3 eval uploads by @munjalp6 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/397
* add support for union types in mcp client by @cheese-head in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/372
* Add percentile computation (p90, p95, p99) to profiling by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/398
* Ragas custom evaluation field in evaluator by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/400
* Reorganize the examples into categories and improve re-use of example components by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/411
* Improve descriptions in top level examples README.md by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/415
* Add ragaai catalyst exporters by @vishalk-06 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/395
* Update MCP version by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/417
* feature request: Add galileo tracing workflow by @franz101 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/404
* Update index.md by @sugsharma in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/420
* Windows compatibility for temp file handling by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/423
* Sizing calculator to estimate the number of GPU for a target number of users by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/399
* Update and move W&B Weave Redact PII example by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/424
* Refactor IntermediateStep `parent_id` for clarification by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/330
* Add Cursor rules for latinisms by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/426
* Resolve examples organization drift by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/429
* NeMo Agent rename by @lvojtku in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/422
* Removes redundant config variable from Retry Agent Function. by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/447
* Add otelcollector doc and example by @slopp in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/451
* Improve error logging during workflow initialization failure by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/464
* Added an AIQToolkit function that can be invoked to perform a simple completions task, given a natural language prompt. by @sayalinvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/460
* Improve MCP error logging with connection failures by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/470
* Enable testing tools in isolation by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/391
* Refactor examples to improve discoverability and improve uniformity by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/476
* Add Inference Time Scaling Module by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/381
* Refactor Agno Personal Finance Function and Update Configuration by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/477
* Add object store by @balvisio in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/299
* Observability redesign to reduce dependencies and improve flexibility by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/379
* Adding OpenAI Chat Completions API compatibility by @dfagnou in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/421
* Enhance code execution sandbox with improved error handling and debugging by @vikalluru in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/409
* Fixing inheritance on the OTel collector exporter and adding project name by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/481
* Refactor retry mechanism and update retry mixin field config by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/480
* Integrate latest `RetryMixin` fixes with `aiqtoolkit_agno` subpackage by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/483
* Fix incorrect file paths in simple calculator example by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/482
* Documentation edits for sizing calculator by @lvojtku in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/436
* feat(redis): add redis memory backend and redis memory example #376 by @briancaffey in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/377
* Improve error handling and recovery mechanisms in agents by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/418
* Update `git clone` under `/doc` folder to point to `main` branch by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/484
* Pin `datasets` version in toplevel `pyproject.toml` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/487
* Fix `otelcollector` to ensure project name is added to `OtelSpan` resource + added weave cleanup logic by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/488
* Fix shared field reference bug in `TypedBaseModel` inheritance by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/489
* Streamlining API Authentication by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/251
* Add experimental decorator to auth and ITS strategy methods by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/493
* Unify examples README structure by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/485
* Cleanup authorization settings to remove unnecessary options by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/495
* Move `WeaveMixin._weave_calls` to `IsolatedAttribute` to avoid cleanup race conditions by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/499
* Set SCM versioning for `text_file_ingest` allowing it to be built in CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/501
* Update PII example to improve user experience and `WeaveExporter` robustness by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/502
* Fix `pyproject.toml` for `text_file_ingest` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/505
* Update `ci/checks.sh` to run all of the same checks performed by CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/506
* Suppress stack trace in error message in `ReActOutputParserException` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/507
* Clarify intermediate output formatting in agent tool_calling example by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/504
* Fix fastapi endpoint for plot_charts by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/508
* Fix UI docs to launch the simple calculator by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/511
* Update prerequisite and system prompt of `redis` memory example by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/510
* Fix HITL `por_to_jiratickets` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/515
* Relax overly restrictive constraints on AIQChatRequest model by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/512
* Fix file paths for simple_calculator_eval by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/517
* Fix: getting_started docker containers build with added compiler dependency by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/518
* Documentation: Specify minimum uv version by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/520
* Fix Simple Calculator HITL Example. by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/519
* Fix outdated path in `pyproject.toml` in `text_file_ingest` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/524
* Fix issue where aiq fails for certain log levels by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/523
* Update catalyst readme document by @vishalk-06 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/492
* Fix outdated file references under `/examples` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/526
* Misc Documentation cleanups by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/527
* Misc cleanups/fixes for `installing.md` document by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/528
* Fix: file path references in examples and docs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/536
* Resolve batch flushing failure during `SpanExporter` cleanup by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/532
* Fix typos in the observability info commands by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/529
* Publish the linear fit data in the CalcRunner Output by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/498
* Restructure example README to fully align with reorganization by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/539
* Add example for Vulnerability Analysis for Container Security Blueprint by @ashsong-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/530
* Misc cleanups for `docs/source/quick-start/launching-ui.md` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/537
* Fix grammar error in uninstall help string by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/540
* Fix: custom routing example typos and output clarification by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/541
* Update the UI submodule to adopt fixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/543
* Fix: Examples README output clarifications; installation command by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/542
* Ensure type system and functional behavior are consistent for `to_type` specifications by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/513
* Documentation: update memory section to include redis; fix code references by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/544
* Update the dataset in the swe-bench README by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/546
* Fix alert triage agent documentation on system output by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/545
* Fix several dependency and documentation issues under `/examples` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/547
* Fixes to the `add-tools-to-a-workflow.md` tutorial by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/548
* Example: update `swe_bench` README to reflect output changes by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/550
* Update Cursor rules and documentations to remove unnecessary installation checks by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/549
* Update `object_store` example to use NVIDIA key instead of missing OPENAI key by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/552
* Remove deprecated code usage in the `por_to_jiratickets` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/557
* Fix `simple_auth` link to UI repository by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/553
* Update the LangSmith environment variable names in `simple_calculator_observability` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/558
* Improvements to extending telemetry exporters docs by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/554
* Misc cleanups for `create-a-new-workflow.md` document by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/556
* Reduce the number of warnings logged while running the `getting_started` examples by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/563
* Update observability system documentation to reflect modern architecture and remove snippets by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/562
* Add docker container for oauth server to fix configuration issues by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/561
* Ensure imports are lazily loaded in plugins improving startup time by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/564
* General improvements to `observe-workflow-with-catalyst.md` to improve experience by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/555
* Update Simple Auth Example Config File Path by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/566
* Convert `cursor_rules_demo` GIF files to Git LFS by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/567
* UI Submodule Update by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/568
* Restructure agents documentation by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/569
* Increase package/distro resolution in `DiscoveryMetadata` to improve utility of `aiq info components` by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/574
* Minor cleanups for the `run-workflows.md` document by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/572
* Add CI check for path validation within repository by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/573
* Improvements to observability plugin documentation by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/578
* Fixes for `adding-an-authentication-provider.md` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/579
* Minor cleanups for `sizing-calc.md` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/577
* minor doc update to pass lint by @gfreeman-nvidia in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/582
* Fixing missing space preventing proper render of snippet in markdown by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/581
* Fixing wrong override usage to make it compatible with py 3.11 by @vikalluru in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/585
* Updating UI submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/588
* Fixes for `api-authentication.md` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/583
* Object Store code, documentation, and example improvements by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/587
* Fix module discovery errors when publishing with registry handlers by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/592
* Update logging levels in `ProcessingExporter`and `BatchingProcessor` to reduce shutdown noise by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/589
* Update template to use `logger` instead of `print` by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/590
* Fix fence indenting, remove ignore pattern by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/594
* Remove Unused Authentication Components from Refactor by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/596
* Minor cleanup to `using-local-llms.md` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/595
* Merge Post VDR changes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/597
* Rename aiqtoolkit packages to nvidia-nat by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/598
* Rename Inference Time Scaling to Test Time Compute by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/600
* CI: upload script updated to set the artifactory path's top level dir by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/602
* Rename ITS tool functions to TTC tool functions by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/605
* Fix the artifactory component name to aiqtoolkit for all packages by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/603
* Fix Pylint in CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/609
* Remove `AIQ` prefix from class and function names by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/606
* Add support for synchronous LangChain tool calling by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/612
* Send Conversation ID with WebSocket Messages by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/613
* Adds support for MCP server /health endpoint, custom routes and a client `mcp ping` command  by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/576
* Updating UI submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/622
* Rename `aiq` namespace to `nat` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/618
* Remove outdated/unsupported devcontainer by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/626
* Use issue types instead of title prefixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/619
* Fixes to `weave` telemetry exporter to ensure traces are properly sent to Weave by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/627
* Apply work-around for #621 to the gitlab ci scripts by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/630
* Revert unintended change to `artifactory_upload.sh` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/631
* Bugfix (Object Store): remove unnecessary S3 refs in config; fix mysql upload script by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/628
* Refactor embedder client structure for LangChain and Llama Index. by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/634
* Documentation: Update Using Local LLMs by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/623
* Align WebSocket Workflow Output with HTTP Output by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/635
* Update `AIQ` to `NAT` in documentation and comments by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/614
* Documentation(Providers): Surface LLM; add Embedders and Retrievers by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/625
* CI: improve path-check utility; fix broken links; add more path check rules by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/601
* Fix broken `additional_instructions` options for `ReWOO` agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/640
* Updating ui submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/641
* Fix symlink structure to be consistent across all examples by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/642
* Fix: add missing uv.source for `simple_calculator_hitl` by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/638
* Enable datasets with custom formats by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/615
* Update uv.lock by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/644
* Run CI for commits to the release branch by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/645
* Add a note that the dataset needs to be uploaded to the S3 bucket by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/646
* Add UI documentation links and installation instructions by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/647
* Consolidate CI pipelines by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/632
* Install git-lfs in docs CI stage by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/648
* Fix `aiq` compatibility by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/651
* Bugfix: Align Python Version Ranges by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/655
* Docs: Add Migration Guide by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/653
* Update third-party-license files for v1.2 by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/657
* Add notebooks to show users how to get started with the toolkit and build agents by @cdgamarose-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/656
* Remove redundant prefix from directory names by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/665
* Docs: Add Upgrade Fix to Troubleshooting by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/659
* Enhance README with badges, installation, instructions, and a roadmap by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/654
* Adding `.nspect-allowlist.toml` to remediate false positives found by scanner by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/668
* Fix: Remove `pickle` from MySQL-based Object Store by @willkill07 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/669
* Enable `BUILD_NAT_COMPAT` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/670
* Fix paths for compatibility packages by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/672
* Add missing compatibility package for `aiqtoolkit-weave` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/674
* Add chat_history to the context of ReAct and ReWOO agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/673

### 🙌 New Contributors
* @titericz made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/312
* @benomahony made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/194
* @briancaffey made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/235
* @LunaticMaestro made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/298
* @gfreeman-nvidia made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/302
* @manny-pi made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/316
* @slopp made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/346
* @ZhongxuanWang made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/335
* @hersheybar made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/341
* @munjalp6 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/397
* @cheese-head made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/372
* @vishalk-06 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/395
* @franz101 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/404
* @sugsharma made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/420
* @lvojtku made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/422
* @sayalinvidia made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/460
* @dfagnou made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/421
* @vikalluru made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/409
* @ashsong-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/530

## [1.1.0] - 2025-05-16
### Key Features
- Full MCP (Model Context Protocol) support
- Weave tracing
- Agno integration
- ReWOO Agent
- Alert Triage Agent Example

### What's Changed
* Have the examples README point to the absolute path by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/4
* Set initial version will be 1.0.0 by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/7
* Update `examples/simple_rag/README.md` to verify the installation of `lxml` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/9
* Use a separate README for pypi by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/10
* Document the need to install from source to run examples by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/8
* Fixing broken links by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/14
* Cleanup readmes by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/15
* Pypi readme updates by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/16
* Final 1.0.0 cleanup by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/18
* Add subpackage readmes redirecting to the main package by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/20
* Update README.md by @gzitzlsb-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/25
* Fix #27 Documentation fix by @atalhens in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/28
* Fix #29 - Simple_calculator example throws error - list index out of range when given subtraction by @atalhens in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/31
* Fix: #32 Recursion Issue by @atalhens in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/33
* "Sharing NVIDIA AgentIQ Components" docs typo fix by @avoroshilov in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/42
* First pass at setting up issue templates by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/6
* Provide a cleaner progress bar when running evaluators in parallel by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/38
* Setup GHA CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/46
* Switch UI submodule to https by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/53
* gitlab ci pipeline cleanup by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/54
* Allow str or None for retriever description by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/55
* Fix case where res['categories'] = None by @balvisio in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/22
* Misc CI improvements by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/56
* CI Documentation improvements by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/24
* Add missing `platformdirs` dependency by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/62
* Fix `aiq` command error when the parent directory of `AIQ_CONFIG_DIR` does not exist by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/63
* Fix broken image link in multi_frameworks documentation by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/61
* Updating doc string for AIQSessionManager class. by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/64
* Fix ragas evaluate unit tests by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/68
* Normalize Gannt Chart Timestamps in Profiler Nested Stack Analysis by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/70
* Scripts for running CI locally by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/59
* Update types for `topic` and `description` attributes in  `AIQRetrieverConfig` to allow `None` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/76
* Add support for customizing output and uploading it to remote storage (S3 bucket) by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/71
* Support ARM in CI by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/73
* Allow overriding configuration values not set in the YAML by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/85
* Fix bug where `--workers` flag was being ignored by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/88
* Adding Cors config for api server by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/89
* Update changelog for 1.1.0a1 alpha release by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/90
* Updated changelog with another bug fix by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/93
* Adjust how the base_sha is passed into the workflow by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/81
* Changes for evaluating remote workflows by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/57
* Fix a bug in our pytest plugin causing test coverage to be under-reported by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/105
* Docker container for AgentIQ by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/87
* Modify JSON serialization to handle non-serializable objects by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/106
* Upload nightly builds and release builds to pypi by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/112
* Ensure the nightly builds have a unique alpha version number by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/115
* Ensure tags are fetched prior to determining the version by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/116
* Fix CI variable value by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/117
* Use setuptools_scm environment variables to set the version by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/118
* Only set the setuptools_scm variable when performing a nightly build by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/119
* Add a release PR template by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/123
* Add an async /evaluate endpoint to trigger evaluation jobs on a remote cluster by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/109
* Update /evaluate endpoint doc by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/126
* Add function tracking decorator and update IntermediateStep by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/98
* Fix typo in aiq.profiler.decorators by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/132
* Update the start command to use `validate_schema` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/82
* Document using local/self-hosted models by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/101
* added Agno integration by @wenqiglantz in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/36
* MCP Front-End Implementation by @VictorYudin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/133
* Make kwargs optional to the eval output customizer scripts by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/139
* Add an example that shows simple_calculator running with a MCP service. by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/131
* add `gitdiagram` to README by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/141
* Updating HITL reference guide to instruct users to toggle ws mode and… by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/142
* Add override option to the eval CLI command by @Hritik003 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/129
* Implement ReWOO Agent by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/75
* Fix type hints and docstrings for `ModelTrainer` by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/107
* Delete workflow confirmation check in CLI - #114 by @atalhens in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/137
* Improve Agent logging by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/136
* Add nicer error message for agents without tools by @jkornblum-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/146
* Add `colorama` to core dependency by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/149
* Rename packages  agentiq -> aiqtoolkit by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/152
* Rename AIQ_COMPONENT_NAME, remove unused COMPONENT_NAME by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/153
* Group wheels under a common `aiqtoolkit` directory by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/154
* Fix wheel upload wildcards by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/155
* Support Python `3.11` for AgentIQ by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/148
* fix pydantic version incompatibility, closes #74 by @zac-wang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/159
* Rename AgentIQ to Agent Intelligence Toolkit by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/160
* Create config file symlink with `aiq workflow create` command by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/166
* Rename generate/stream/full to generate/full and add filter_steps parameter by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/164
* Add support for environment variable interpolation in config files by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/157
* UI submodule rename by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/168
* Consistent Trace Nesting in Parallel Function Calling  by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/162
* Fix broken links in examples documentation by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/177
* Remove support for Python `3.13` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/178
* Add transitional packages by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/181
* Add a tunable RAG evaluator by @liamy-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/110
* CLI Documentation fixes in remote registry configuration section by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/184
* Fix uploading of transitional packages by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/187
* Update `AIQChatRequest` to support image and audio input by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/182
* Fix hyperlink ins the simple_calculator README by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/188
* Add support for fine-grained tracing using W&B Weave by @ayulockin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/170
* Fix typo in CPR detected by co-pilot by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/190
* Note the name change in the top-level documentation and README.md by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/163
* fix typo in evaluate documentation for max_concurrency by @soumilinandi in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/191
* Fix a typo in the weave README by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/195
* Update simple example `eval` dataset by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/200
* Config option to specify the intermediate step types in workflow_output.json by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/198
* Update the Judge LLM settings in the examples to avoid retries by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/204
* Make `opentelemetry` and `phoenix` as optional dependencies by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/167
* Support user-defined HTTP request metadata in workflow tools. by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/130
* Check if request is present before setting attributes by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/209
* Add the alert triage agent example by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/193
* Updating ui submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/211
* Fix plugin dependencies by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/208
* [FEA]add profiler agent to the examples folder by @zac-wang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/120
* Regenerate `uv.lock`, cleaned up `pyproject.toml` for profiler agent example and fixed broken link in `README` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/210
* Removed `disable=unused-argument` from pylint checks by @Hritik003 in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/186
* Exception handling for discovery_metadata.py by @VictorYudin in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/215
* Fix incorrect eval output config access by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/219
* Treat a tagged commit the same as a nightly build by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/217
* Feature/add aiqtoolkit UI submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/214
* Add a CLI command to list all tools available via the MCP server by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/221
* For remote evaluation, workflow config is not needed by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/225
* Move configurable parameters from env vars to config file by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/222
* Fix vulnerabilities in the alert triage agent example by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/227
* Add e2e test for the alert triage agent by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/226
* Fix remaining nSpect vulnerabilities for `1.1.0` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/229
* Remove redundant span stack handling and error logging by @dnandakumar-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/231
* Feature/add aiqtoolkit UI submodule by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/234
* Fix `Dockerfile` build failure for `v1.1.0-rc3` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/240
* Bugfix for alert triage agent to run in python 3.11 by @hsin-c in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/244
* Misc example readme fixes by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/242
* Fix multiple documentation and logging bugs for `v1.1.0-rc3` by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/245
* Consolidate MCP client and server docs, examples by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/246
* Update version of llama-index to 0.12.21 by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/257
* Fix environment variable interpolation with console frontend by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/255
* [AIQ][25.05][RC3] Example to showcase Metadata support by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/256
* mem: If conversation is not provided build it from memory by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/253
* Documentation restructure by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/189
* Prompt engineering to force `ReAct` agent to use memory for `simple_rag` example by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/260
* simple-calculator: Additional input validation by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/259
* Removed simple_mcp example by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/266
* Adding reference links to examples in README. by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/265
* mcp-client.md: Add a note to check that the MCP time-service is running by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/267
* Remove username from `README` log by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/271
* Enhance error handling in MCP tool invocation by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/263
* Resolves a linting error in MCP tool by @mpenn in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/274
* Fix long-term memory issues of `semantic_kernel` example by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/270
* Update to reflect new naming guidelines by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/258
* Updating submodule that fixes UI broken links by @ericevans-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/273
* Change the example input for `Multi Frameworks` example by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/277
* Fix intermediate steps parents when the parent is a Tool by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/269
* Set mcp-proxy version in the sample Dockerfile to 0.5 by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/278
* Add an FAQ document by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/275
* Fix missing tool issue with `profiler_agent` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/279
* Add missing `telemetry` dependency to `profiler_agent` example by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/281
* eval-readme: Add instruction to copy the workflow output before re-runs by @AnuradhaKaruppiah in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/280
* Add additional notes for intermittent long-term memory issues in examples by @yczhang-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/282
* Run tests on all supported versions of Python by @dagardner-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/283
* Fix the intermediate steps span logic to work better with nested coroutines and tasks by @mdemoret-nv in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/285

### New Contributors
* @dagardner-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/7
* @yczhang-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/9
* @gzitzlsb-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/25
* @atalhens made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/28
* @avoroshilov made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/42
* @balvisio made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/22
* @ericevans-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/64
* @dnandakumar-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/70
* @wenqiglantz made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/36
* @VictorYudin made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/133
* @Hritik003 made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/129
* @jkornblum-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/146
* @zac-wang-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/159
* @mpenn made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/166
* @liamy-nv made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/110
* @ayulockin made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/170
* @soumilinandi made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/191
* @hsin-c made their first contribution in https://github.com/NVIDIA/NeMo-Agent-Toolkit/pull/193

## [1.1.0a1] - 2025-04-05

### Added
- Added CORS configuration for the FastAPI server
- Added support for customizing evaluation outputs and uploading results to remote storage

### Fixed
- Fixed `aiq serve` when running the `simple_rag` workflow example
- Added missing `platformdirs` dependency to `aiqtoolkit` package

## [1.0.0] - 2024-12-04

### Added

- First release.
