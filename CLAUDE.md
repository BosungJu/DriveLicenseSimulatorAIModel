# Development collaboration

This project builds AI that analyzes user driving and gives feedback for the Unity simulator at `C:\WorkSpace\DriverLicenseSimulator`.

Communicate in Korean. Inspect the simulator's AGENTS.md before working there. Preserve existing changes. Do not commit unless requested.

Use the `cross-review` MCP server only for development collaboration. Codex calls `review_with_claude`, and Claude calls `review_with_codex`. Pass the changed files and verification evidence. The server collects the scoped Git diff, and the reviewer reports findings in Korean. The author evaluates findings and implements justified changes.
