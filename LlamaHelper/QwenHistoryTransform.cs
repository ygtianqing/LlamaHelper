using LLama;
using LLama.Abstractions;
using LLama.Common;

namespace LlamaHelper
{
    /// <summary>
    /// 使用模型自带的 chat template（Qwen 格式）把对话历史转换为 prompt。
    /// 默认的 "User:/Assistant:" 前缀不是 Qwen 期望的会话格式，
    /// 会导致模型无法正常结束（不输出 <|im_end|>）且回复里出现 Assistant: 前缀。
    /// </summary>
    internal sealed class QwenHistoryTransform : IHistoryTransform
    {
        private readonly LLamaWeights _model;
        private readonly ChatOptions _options;

        public QwenHistoryTransform(LLamaWeights model, ChatOptions options)
        {
            _model = model;
            _options = options;
        }

        public string HistoryToText(ChatHistory history)
        {
            var template = new LLamaTemplate(_model, strict: true)
            {
                // 最后追加 <|im_start|>assistant\n，让模型从 assistant 位置开始续写
                AddAssistant = true
            };

            foreach (ChatHistory.Message message in history.Messages)
            {
                string role = message.AuthorRole switch
                {
                    AuthorRole.System => "system",
                    AuthorRole.User => "user",
                    AuthorRole.Assistant => "assistant",
                    _ => message.AuthorRole.ToString().ToLowerInvariant()
                };
                template.Add(role, message.Content);
            }

            // 0.27.0 的 Apply() 返回 UTF-8 字节 span，必须用 Encoding 解码，
            // 直接 ToString() 会得到 "System.ReadOnlySpan<Byte>[...]" 这类垃圾文本。
            string prompt = LLamaTemplate.Encoding.GetString(template.Apply());

            // 深度思考开关在这里真正生效：
            // - 开启：在 prompt 末尾强制打开 <think> 块，模型必须真正思考（否则它可能偷懒输出空思考块）；
            // - 关闭：在 prompt 末尾追加“空思考块” <think>\n\n</think>\n\n，
            //   这是 Qwen3 系列官方关闭思考的写法，模型会直接回答、不再输出思考过程。
            if (!_options.ThinkingEnabled)
                prompt = ForceNoThinking(prompt);
            else
                prompt = ForceThinking(prompt);

            return prompt;
        }

        /// <summary>
        /// 把 prompt 的结尾改成“已打开思考块”形式，确保模型真的思考：
        /// 让 prompt 以 &lt;|im_start|&gt;assistant\n&lt;think&gt;\n 结尾。
        /// </summary>
        private static string ForceThinking(string prompt)
        {
            const string emptyThink = "<think>\n\n</think>\n\n";
            if (prompt.EndsWith(emptyThink, StringComparison.Ordinal))
                return prompt[..^emptyThink.Length] + "<think>\n";

            // 已经以 <think>\n 结尾（渲染器已打开思考块）→ 保持不变
            if (prompt.EndsWith("<think>\n", StringComparison.Ordinal))
                return prompt;

            const string assistantStart = "<|im_start|>assistant";
            if (prompt.EndsWith(assistantStart, StringComparison.Ordinal))
                return prompt + (prompt.EndsWith("\n", StringComparison.Ordinal) ? "" : "\n") + "<think>\n";

            return prompt + "\n<think>\n";
        }

        /// <summary>
        /// 把 prompt 的结尾改成“空思考块”形式，兼容几种不同的模板渲染结果：
        /// 1) 已以空思考块结尾 → 保持不变；
        /// 2) 以 &lt;think&gt;\n 结尾（渲染器已经打开了思考块）→ 替换成空思考块；
        /// 3) 以 &lt;|im_start|&gt;assistant 结尾（最常见）→ 直接追加空思考块。
        /// </summary>
        private static string ForceNoThinking(string prompt)
        {
            const string emptyThink = "<think>\n\n</think>\n\n";
            if (prompt.EndsWith(emptyThink, StringComparison.Ordinal))
                return prompt;

            const string openThink = "<think>\n";
            if (prompt.EndsWith(openThink, StringComparison.Ordinal))
                return prompt[..^openThink.Length] + emptyThink;

            const string assistantStart = "<|im_start|>assistant";
            if (prompt.EndsWith(assistantStart, StringComparison.Ordinal))
                return prompt + (prompt.EndsWith("\n", StringComparison.Ordinal) ? "" : "\n") + emptyThink;

            return prompt + "\n" + emptyThink;
        }

        public ChatHistory TextToHistory(AuthorRole role, string text)
        {
            var history = new ChatHistory();
            history.AddMessage(role, text);
            return history;
        }

        public IHistoryTransform Clone() => new QwenHistoryTransform(_model, _options);
    }
}
