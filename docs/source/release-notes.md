<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# NVIDIA NeMo Agent Toolkit Release Notes

:::{attention}

**End-of-Life Notice**

NVIDIA NeMo Agent Toolkit has reached end of life. The project no longer accepts contributions or receives updates.
See the [Migration Guide](./resources/migration-guide.md#nemo-agent-toolkit-deprecation) for alternatives.

:::

This section contains the release notes for [NeMo Agent Toolkit](./index.md).

## Release v1.10.0

### Summary

* Export OpenTelemetry traces to Weave and use the example configuration to get started.
* Limit FastAPI step payload sizes and improve token streaming efficiency.
* Trace middleware, guardrails, and the LLM calls made by guardrails.
* Resume an interrupted `nat eval` run using completed items saved on disk.
* Respect the provider's `Retry-After` header when retrying requests.

Refer to the [changelog](https://github.com/NVIDIA/NeMo-Agent-Toolkit/blob/release/1.10/CHANGELOG.md) for the complete list of changes.

## Known Issues
- Refer to [https://github.com/NVIDIA/NeMo-Agent-Toolkit/issues](https://github.com/NVIDIA/NeMo-Agent-Toolkit/issues) for an up to date list of current issues.
