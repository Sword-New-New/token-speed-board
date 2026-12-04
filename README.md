# Token 测速台

查看 Claude Code、Codex、Antigravity 和 DeepSeek Harness 的本地会话记录，了解输出速度与 Token 用量。它有悬浮窗和浏览器看板，不调用模型接口。

## 使用

把这个仓库交给你的编程 Agent，让它按 [AGENTS.md](AGENTS.md) 检查环境、安装依赖并启动测速台。启动后双击悬浮窗打开完整看板；也可以让 Agent 直接打开网页。

## 统计口径

每次请求的输出速度为输出 Token 数除以从请求发出到生成结束的时间，包含首 Token 等待，不包含工具执行时间。输出包含思考、正文和工具调用参数。首 Token 时间取决于客户端记录：Codex 和 DeepSeek Harness 可以得到精确值，Claude Code 和 Antigravity 的首块时间是上限。不同客户端记录格式变化可能影响统计结果。

这个独立版从原有本地工具整理而来；各客户端的会话记录格式可能随版本变化。
