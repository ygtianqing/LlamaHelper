using System.ComponentModel;
using System.Runtime.CompilerServices;
using System.Windows;
using System.Windows.Media;

namespace LlamaHelper;

/// <summary>
/// 一条聊天气泡的数据（角色、文本、对齐与配色）。
/// 模型输出可能包含 <see langword="&lt;think&gt;"/>…<see langword="&lt;/think&gt;"/> 思考过程，
/// 这里把它拆成 ThinkingText（界面用淡色显示）和 AnswerText（正式回答）两部分。
/// </summary>
internal sealed class ChatMessageViewModel : INotifyPropertyChanged
{
    private const string ThinkStart = "<think>";
    private const string ThinkEnd = "</think>";

    private string _text;
    private readonly bool _thinkingForced;

    /// <param name="thinkingForced">
    /// 深度思考开启时，<see langword="&lt;think&gt;"/> 已经写在 prompt 里（模型不会再输出它），
    /// 输出里只有 <see langword="&lt;/think&gt;"/> 作为思考结束的标记，解析时需要特殊处理。
    /// </param>
    public ChatMessageViewModel(string role, string text, bool thinkingForced = false)
    {
        Role = role;
        _text = text;
        _thinkingForced = thinkingForced;
        ParseThinking();
    }

    public string Role { get; }

    /// <summary>整条消息的原始文本（含思考过程，复制到剪贴板时使用）。</summary>
    public string Text
    {
        get => _text;
        set
        {
            if (_text == value) return;
            _text = value;
            OnPropertyChanged();
            ParseThinking();
        }
    }

    /// <summary>思考过程（&lt;think&gt; 标签内的内容），界面用淡色斜体显示。</summary>
    public string ThinkingText { get; private set; } = "";

    /// <summary>正式回答（思考过程之后的内容）。</summary>
    public string AnswerText { get; private set; } = "";

    /// <summary>没有思考过程时，思考区整体隐藏。</summary>
    public Visibility ThinkingVisibility =>
        string.IsNullOrEmpty(ThinkingText) ? Visibility.Collapsed : Visibility.Visible;

    /// <summary>
    /// 复制到剪贴板时使用的文本。
    /// 模型偶尔会输出一个空的思考块（&lt;think&gt;&lt;/think&gt; 里只有换行/空格），
    /// 里面没有实际思考内容，复制时把它整个去掉；有实际思考内容时原样保留。
    /// </summary>
    public string CopyText
    {
        get
        {
            string text = _text;
            int start = text.IndexOf(ThinkStart, StringComparison.Ordinal);
            if (start >= 0)
            {
                int contentStart = start + ThinkStart.Length;
                int end = text.IndexOf(ThinkEnd, contentStart, StringComparison.Ordinal);
                if (end >= 0 && string.IsNullOrWhiteSpace(text[contentStart..end]))
                {
                    // 把 <think>...</think> 整段删掉，并清掉前面残留的空行
                    text = text.Remove(start, end + ThinkEnd.Length - start);
                    text = text.TrimStart('\r', '\n', ' ');
                }
            }
            else if (_thinkingForced && !string.IsNullOrEmpty(ThinkingText))
            {
                // 深度思考开启时输出里没有 <think>（它在 prompt 里），
                // 复制时补上标签，保持“含思考过程”的复制格式。
                text = ThinkStart + "\n" + ThinkingText + "\n" + ThinkEnd + "\n\n" + AnswerText;
            }
            return text;
        }
    }

    public string RoleLabel => Role switch
    {
        "user" => "你",
        "assistant" => "助手",
        _ => "系统"
    };

    public HorizontalAlignment Align => Role == "user" ? HorizontalAlignment.Right : HorizontalAlignment.Left;

    public SolidColorBrush BubbleBrush => Role switch
    {
        "user" => new SolidColorBrush(Color.FromRgb(0x2F, 0x6F, 0xED)),
        "assistant" => new SolidColorBrush(Color.FromRgb(0xFF, 0xFF, 0xFF)),
        _ => new SolidColorBrush(Color.FromRgb(0xF0, 0xF0, 0xF2))
    };

    public SolidColorBrush TextBrush => Role == "user"
        ? new SolidColorBrush(Color.FromRgb(0xFF, 0xFF, 0xFF))
        : new SolidColorBrush(Color.FromRgb(0x1F, 0x23, 0x2B));

    public Thickness BorderThickness => Role == "user" ? new Thickness(0) : new Thickness(1);

    /// <summary>把原始文本拆成“思考过程”和“正式回答”两部分。</summary>
    private void ParseThinking()
    {
        string thinking = "";
        string answer = _text;

        int start = _text.IndexOf(ThinkStart, StringComparison.Ordinal);
        if (start >= 0)
        {
            int contentStart = start + ThinkStart.Length;
            int end = _text.IndexOf(ThinkEnd, contentStart, StringComparison.Ordinal);
            if (end >= 0)
            {
                thinking = _text[contentStart..end];
                answer = _text[(end + ThinkEnd.Length)..];
            }
            else
            {
                // 流式输出中 </think> 还没出现：<think> 之后的内容都算思考过程
                thinking = _text[contentStart..];
                answer = "";
            }
        }
        else if (_thinkingForced)
        {
            // 深度思考开启：<think> 在 prompt 里，输出中只有 </think> 结束标记。
            int end = _text.IndexOf(ThinkEnd, StringComparison.Ordinal);
            if (end >= 0)
            {
                thinking = _text[..end];
                answer = _text[(end + ThinkEnd.Length)..];
            }
            else
            {
                // 流式输出中 </think> 还没出现：当前输出全部算思考过程
                thinking = _text;
                answer = "";
            }
        }

        ThinkingText = thinking.Trim('\r', '\n', ' ');
        AnswerText = answer.TrimStart('\r', '\n', ' ');
        OnPropertyChanged(nameof(ThinkingText));
        OnPropertyChanged(nameof(AnswerText));
        OnPropertyChanged(nameof(ThinkingVisibility));
    }

    public event PropertyChangedEventHandler? PropertyChanged;

    private void OnPropertyChanged([CallerMemberName] string? name = null)
        => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));
}
