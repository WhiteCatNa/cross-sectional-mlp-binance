# Codex CLI 调用失败记录（2026-11-14 22:44）

命令（在项目根目录执行，只读、ephemeral）：

```
codex exec --sandbox read-only --ephemeral -C . "<look-ahead review prompt>"
```

结果：

- 会话启动正常（`model: gpt-6.1-sol`，`approval: never`，`sandbox: read-only`）。
- 请求返回 400：`{"type":"invalid_request_error","message":"The 'gpt-6.1-sol' model is not supported when using Codex with a ChatGPT account.","code":"model_not_found"}`。
- 结论：这是本机 Codex CLI 默认模型与 ChatGPT 账号授权不匹配，不是 prompt 或仓库的问题。

处置：不重试（避免消耗额度与产生大段无关输出）。同一 prompt 留给 Codex 用账号支持的模型补做，
要求写在 `collab/codex/HANDOFF.md` 第 3 项，结论写到 `collab/codex/lookahead_review.md`。

在原会话里，`roles/forward_oos_20261114/codex_review_lookahead.md` 保留了当时的失败摘要。
