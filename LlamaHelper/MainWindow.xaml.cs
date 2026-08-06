using System.Collections.ObjectModel;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;
using LLama.Common;
using LLama.Sampling;
using Microsoft.Win32;

namespace LlamaHelper
{
    /// <summary>
    /// 主窗口：只负责“界面”的事（显示消息、接收输入、展示日志和状态）。
    /// 所有和模型打交道的逻辑都在 ChatService 里。
    /// </summary>
    public partial class MainWindow : Window
    {
        // ---- 数据源 ----
        private readonly ChatService _chat = new();
        private readonly ObservableCollection<ChatMessageViewModel> _messages = new();
        private readonly ObservableCollection<string> _logLines = new();

        // ---- 界面状态 ----
        private CancellationTokenSource? _generationCts;
        private Task? _generationTask;
        private bool _isGenerating;
        private bool _isLoading;
        private bool _modelLoaded;
        private bool _loadedOnce;
        private string? _modelPathOverride;

        // ---- 流式输出状态 ----
        private ChatMessageViewModel? _streamingBubble;
        private readonly StringBuilder _streamBuffer = new();
        private DateTime _lastStreamFlush = DateTime.MinValue;
        private Stopwatch? _genWatch;
        private long _genChars;
        private long _selftestFirstChunkMs = -1;

        // ---- 日志批量刷新状态 ----
        private readonly object _logLock = new();
        private readonly List<string> _logPending = new();
        private bool _logFlushScheduled;

        public MainWindow()
        {
            InitializeComponent();
            ChatList.ItemsSource = _messages;
            LogList.ItemsSource = _logLines;

            // 聊天服务的日志直接进界面日志面板
            _chat.Log += AddLog;

            // 原生库日志：CUDA 初始化、层卸载等关键信息都会出现在这里。
            // 回调在 App.OnStartup 里（提前初始化之前）注册，这里只订阅事件拿日志。
            App.NativeLogLine += AddLog;

            App.UnhandledUiError += message =>
            {
                AddLog($"UI 线程未处理异常：{message}");
                ShowError($"发生未处理的界面错误：{message}\n详细信息见 crash.log。");
            };
        }

        private async void Window_Loaded(object sender, RoutedEventArgs e)
        {
            if (_loadedOnce) return;
            _loadedOnce = true;
            // 启动时若通过命令行 --model 指定了模型，优先加载它
            _modelPathOverride ??= App.ModelPathOverride;
            await LoadModelAsync();

            if (Environment.GetCommandLineArgs()
                .Any(a => a.Equals("--selftest", StringComparison.OrdinalIgnoreCase)))
            {
                await RunSelfTestAsync();
            }
        }

        /// <summary>
        /// 隐藏的自测模式（--selftest）：模型加载完成后自动发送一条消息并写 selftest.log，
        /// 用于从外部测量真实聊天过程中的 CPU / GPU 占用。
        /// </summary>
        private async Task RunSelfTestAsync()
        {
            try
            {
                string log = Path.Combine(AppContext.BaseDirectory, "selftest.log");
                File.WriteAllText(log, $"[{DateTime.Now:HH:mm:ss}] selftest start\n");

                InputBox.Text = "用一句话介绍你自己。";
                _selftestFirstChunkMs = -1;
                var swSelf = Stopwatch.StartNew();
                await SendAsync();
                swSelf.Stop();

                File.AppendAllText(log,
                    $"[{DateTime.Now:HH:mm:ss}] selftest first chunk at " +
                    $"{(_selftestFirstChunkMs >= 0 ? _selftestFirstChunkMs / 1000.0 : -1):F1}s, " +
                    $"total {swSelf.Elapsed.TotalSeconds:F1}s\n");
                File.AppendAllText(log, $"[{DateTime.Now:HH:mm:ss}] selftest done\n");
            }
            catch (Exception ex)
            {
                try
                {
                    File.AppendAllText(
                        Path.Combine(AppContext.BaseDirectory, "selftest.log"),
                        $"[{DateTime.Now:HH:mm:ss}] selftest error: {ex}\n");
                }
                catch
                {
                    // 日志写入失败时忽略
                }
            }
        }

        private void Window_Closing(object? sender, System.ComponentModel.CancelEventArgs e)
        {
            _generationCts?.Cancel();
            _chat.Dispose();
        }

        // ---------------------------------------------------------------- 模型加载

        /// <summary>
        /// 加载模型。真正的加载逻辑在 ChatService.LoadAsync 里，
        /// 这里只负责：显示进度 / 状态、出错时展示错误横幅。
        /// </summary>
        private async Task LoadModelAsync()
        {
            if (_isLoading || _isGenerating) return;
            _isLoading = true;
            SetBusyForLoading(true);
            HideError();

            try
            {
                var result = await _chat.LoadAsync(
                    _modelPathOverride,
                    ContextSize,
                    IsFullGpuMode,
                    new Progress<float>(p => SetStatus($"正在加载模型 {p:P0}…", "#F59E0B")),
                    status => SetStatus(status, "#F59E0B"));

                if (!result.Success)
                {
                    ShowError(result.ErrorMessage);
                    return;
                }

                _modelLoaded = true;
                _selftestFirstChunkMs = -1;
                GpuStatusText.Text = result.GpuSummary;
                SetStatus($"模型已就绪 · GPU 卸载 {result.GpuLayerCount}/{result.BlockCount} 层", "#16A34A");
                AddLog("模型加载完成，可以开始对话。");

                if (_messages.Count == 0)
                {
                    _messages.Add(new ChatMessageViewModel("assistant",
                        "你好！我是运行在你本机的 AI 助手。有什么我可以帮你的吗？"));
                }
            }
            catch (DllNotFoundException ex)
            {
                ShowError($"无法加载 CUDA 原生库：{ex.Message}\n请确认已安装 CUDA 12 运行时，并将依赖 DLL 放到程序目录。");
            }
            catch (Exception ex)
            {
                ShowError($"模型加载失败：{ex.Message}");
                AddLog(ex.ToString());
            }
            finally
            {
                _isLoading = false;
                SetBusyForLoading(false);
                UpdateEmptyHint();
            }
        }

        // ---------------------------------------------------------------- 聊天

        private async void SendButton_Click(object sender, RoutedEventArgs e) => await SendAsync();

        private void InputBox_KeyDown(object sender, KeyEventArgs e)
        {
            if (e.Key == Key.Enter && e.ImeProcessedKey == Key.None && Keyboard.Modifiers != ModifierKeys.Shift)
            {
                e.Handled = true;
                _ = SendAsync();
            }
        }

        private Task SendAsync()
        {
            if (_isGenerating || _isLoading || !_chat.IsLoaded) return Task.CompletedTask;

            string text = InputBox.Text.Trim();
            if (text.Length == 0) return Task.CompletedTask;

            InputBox.Clear();
            _messages.Add(new ChatMessageViewModel("user", text));
            UpdateEmptyHint();
            ScrollToEnd();

            _generationTask = GenerateAsync(text);
            return _generationTask;
        }

        /// <summary>
        /// 发起一轮生成：添加一个空的助手气泡，然后一边接收模型的流式输出、
        /// 一边定时把文字刷到气泡上。
        /// </summary>
        private async Task GenerateAsync(string userText)
        {
            _isGenerating = true;
            _generationCts = new CancellationTokenSource();
            var ct = _generationCts.Token;

            SendButton.IsEnabled = false;
            StopButton.Visibility = Visibility.Visible;
            ReloadButton.IsEnabled = false;
            SetStatus("助手正在回复…", "#2F6FED");

            // thinkingForced：深度思考开启时 <think> 已写在 prompt 里，
            // 输出里只有 </think> 标记，解析时需要知道这个模式。
            _streamingBubble = new ChatMessageViewModel("assistant", "", thinkingForced: _chat.ThinkingEnabled);
            _messages.Add(_streamingBubble);
            _streamBuffer.Clear();
            _lastStreamFlush = DateTime.MinValue;
            _genChars = 0;
            _genWatch = Stopwatch.StartNew();

            try
            {
                var inferenceParams = new InferenceParams
                {
                    MaxTokens = MaxTokens,
                    AntiPrompts = new List<string> { "<|im_end|>" },
                    SamplingPipeline = new DefaultSamplingPipeline
                    {
                        Temperature = (float)TempSlider.Value,
                        TopP = 0.9f,
                        TopK = 40
                    }
                };

                // 生成在后台线程执行，避免卡住界面
                await Task.Run(async () =>
                {
                    await foreach (string chunk in _chat.ChatAsync(userText, inferenceParams, ct))
                        AppendStreamChunk(chunk);
                });

                FlushStreamToUi();
                if (_streamingBubble!.Text.Length == 0)
                    _streamingBubble.Text = "（模型没有返回内容）";
            }
            catch (OperationCanceledException)
            {
                FlushStreamToUi();
                if (_streamingBubble is not null)
                {
                    _streamingBubble.Text = _streamingBubble.Text.Length == 0
                        ? "（已停止）"
                        : _streamingBubble.Text + "\n\n（已停止）";
                }
                AddLog("生成已由用户停止。");
            }
            catch (Exception ex)
            {
                FlushStreamToUi();
                if (_streamingBubble is not null)
                {
                    _streamingBubble.Text = _streamingBubble.Text.Length == 0
                        ? $"（生成失败：{ex.Message}）"
                        : _streamingBubble.Text + $"\n\n（生成失败：{ex.Message}）";
                }
                AddLog(ex.ToString());
            }
            finally
            {
                _genWatch?.Stop();
                _streamingBubble = null;
                _isGenerating = false;
                SendButton.IsEnabled = _modelLoaded;
                StopButton.Visibility = Visibility.Collapsed;
                ReloadButton.IsEnabled = true;
                SetStatus(_modelLoaded ? "模型已就绪" : "未加载", _modelLoaded ? "#16A34A" : "#F59E0B");
                InputBox.Focus();
            }
        }

        /// <summary>收到模型的一小段文字：先攒进缓冲区，满 120ms 再刷一次界面。</summary>
        private void AppendStreamChunk(string chunk)
        {
            lock (_streamBuffer)
            {
                _streamBuffer.Append(chunk);
            }

            DateTime now = DateTime.UtcNow;
            if ((now - _lastStreamFlush).TotalMilliseconds >= 120)
            {
                _lastStreamFlush = now;
                FlushStreamToUi();
            }
        }

        /// <summary>把缓冲区里攒下的文字一次性追加到正在生成的助手气泡上。</summary>
        private void FlushStreamToUi()
        {
            string text;
            lock (_streamBuffer)
            {
                if (_streamBuffer.Length == 0) return;
                text = _streamBuffer.ToString();
                _streamBuffer.Clear();
            }

            _genChars += text.Length;
            Dispatcher.InvokeAsync(() =>
            {
                if (_streamingBubble is null) return;
                _streamingBubble.Text += text;

                if (_selftestFirstChunkMs < 0 && _streamingBubble.Text.Length > 0)
                    _selftestFirstChunkMs = (long)(_genWatch?.Elapsed.TotalMilliseconds ?? 0);

                double seconds = _genWatch?.Elapsed.TotalSeconds ?? 0;
                double speed = seconds > 1 ? _genChars / seconds : 0;
                SetStatus($"助手正在回复… {speed:F0} 字符/秒", "#2F6FED");
                ScrollToEnd();
            });
        }

        /// <summary>把一条消息复制到剪贴板（用户消息和助手消息都支持，空的思考块会自动去掉）。</summary>
        private void CopyMessage_Click(object sender, RoutedEventArgs e)
        {
            if ((sender as FrameworkElement)?.DataContext is not ChatMessageViewModel vm) return;

            try
            {
                Clipboard.SetText(vm.CopyText);
            }
            catch (Exception ex)
            {
                AddLog($"复制失败：{ex.Message}");
                return;
            }

            // 按钮文字短暂变成“已复制”，给用户一个反馈
            if (sender is Button button)
            {
                string original = button.Content as string ?? "复制";
                button.Content = "已复制";
                var timer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1.5) };
                timer.Tick += (_, _) =>
                {
                    timer.Stop();
                    button.Content = original;
                };
                timer.Start();
            }
        }

        private void StopButton_Click(object sender, RoutedEventArgs e) => _generationCts?.Cancel();

        /// <summary>
        /// “清空对话”按钮：先弹窗确认，再开启一段全新的对话。
        /// 全新对话 = 丢弃所有历史消息 + 释放旧会话占用的上下文 / KV 缓存（模型本身不重新加载）。
        /// </summary>
        private async void ClearButton_Click(object sender, RoutedEventArgs e)
        {
            var result = MessageBox.Show(
                this,
                "确定要开启一段全新的对话吗？\n\n" +
                "当前所有聊天记录将被清空，旧会话占用的上下文 / KV 缓存会被释放（模型无需重新加载）。",
                "开启新对话",
                MessageBoxButton.YesNo,
                MessageBoxImage.Question);
            if (result != MessageBoxResult.Yes)
                return;

            _generationCts?.Cancel();

            // 等待当前这轮生成真正结束（它会自己捕获取消异常），
            // 避免释放上下文时后台还在解码导致原生层崩溃。
            _isLoading = true;
            Task? gen = _generationTask;
            if (gen is not null)
            {
                try { await gen; }
                catch { /* 取消/异常都已在 GenerateAsync 内部处理 */ }
            }

            _messages.Clear();
            UpdateEmptyHint();

            string gpuStatus = GpuStatusText.Text;
            SetStatus("正在开启新对话…", "#2F6FED");
            SetBusyForLoading(true);
            try
            {
                await _chat.StartNewConversationAsync();
            }
            finally
            {
                _isLoading = false;
                SetBusyForLoading(false);
            }
            GpuStatusText.Text = gpuStatus;
            SetStatus(_modelLoaded ? "模型已就绪" : "未加载", _modelLoaded ? "#16A34A" : "#F59E0B");

            AddLog("已开启全新对话：历史已清空，上下文 / KV 缓存已重置。");
        }

        private void ReloadButton_Click(object sender, RoutedEventArgs e) => _ = LoadModelAsync();

        private void RetryButton_Click(object sender, RoutedEventArgs e) => _ = LoadModelAsync();

        private void PickModelButton_Click(object sender, RoutedEventArgs e)
        {
            var dialog = new OpenFileDialog
            {
                Title = "选择 GGUF 模型文件",
                Filter = "GGUF 模型 (*.gguf)|*.gguf|所有文件 (*.*)|*.*"
            };
            if (dialog.ShowDialog(this) == true)
            {
                _modelPathOverride = dialog.FileName;
                _ = LoadModelAsync();
            }
        }

        private void TempSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
        {
            if (TempValue is not null)
                TempValue.Text = TempSlider.Value.ToString("0.0");
        }

        /// <summary>
        /// “深度思考”开关：开启时让模型先输出思考块再回答，关闭时直接回答。
        /// 注意这个开关只影响“下一次回复”，不会追溯修改之前的对话。
        /// </summary>
        private void DeepThinkToggle_Changed(object sender, RoutedEventArgs e)
        {
            if (DeepThinkState is null) return;

            bool enabled = DeepThinkToggle.IsChecked == true;
            _chat.ThinkingEnabled = enabled;
            DeepThinkState.Text = enabled ? "开" : "关";
            AddLog(enabled ? "深度思考：已开启（回复前会先思考）" : "深度思考：已关闭（直接回答）");
        }

        // ---------------------------------------------------------------- 状态与辅助

        private int ContextSize
        {
            get
            {
                string? s = (ContextBox.SelectedItem as ComboBoxItem)?.Content?.ToString();
                return int.TryParse(s, out int v) ? v : 2048;
            }
        }

        private int MaxTokens
        {
            get
            {
                string? s = (MaxTokensBox.SelectedItem as ComboBoxItem)?.Content?.ToString();
                return int.TryParse(s, out int v) ? v : 512;
            }
        }

        private bool IsFullGpuMode => GpuLayersBox.SelectedIndex == 1;

        private void SetStatus(string text, string colorHex)
        {
            StatusText.Text = text;
            StatusDot.Fill = (SolidColorBrush)new BrushConverter().ConvertFromString(colorHex)!;
        }

        private void ShowError(string message)
        {
            ErrorText.Text = message;
            ErrorBanner.Visibility = Visibility.Visible;
            SetStatus("出错", "#DC2626");
        }

        private void HideError() => ErrorBanner.Visibility = Visibility.Collapsed;

        private void SetBusyForLoading(bool busy)
        {
            InputBox.IsEnabled = busy ? false : _modelLoaded;
            SendButton.IsEnabled = busy ? false : _modelLoaded;
            ReloadButton.IsEnabled = !busy;
            if (busy)
            {
                StopButton.Visibility = Visibility.Collapsed;
                GpuStatusText.Text = "";
            }
        }

        private void UpdateEmptyHint()
        {
            EmptyHint.Visibility = _messages.Count == 0 ? Visibility.Visible : Visibility.Collapsed;
            EmptyHint.Text = _modelLoaded ? "输入消息开始和 AI 对话" : "正在加载本地模型，请稍候…";
        }

        private void ScrollToEnd()
        {
            Dispatcher.InvokeAsync(() => ChatScroll.ScrollToEnd(), DispatcherPriority.Background);
        }

        /// <summary>
        /// 往日志面板加一行。可能从后台线程调用（如原生库日志），
        /// 所以先攒进队列，再合并成一批交给 UI 线程刷新，避免刷屏卡顿。
        /// </summary>
        private void AddLog(string line)
        {
            try
            {
                lock (_logLock)
                {
                    _logPending.Add(line);
                    if (_logFlushScheduled) return;
                    _logFlushScheduled = true;
                }

                Dispatcher.BeginInvoke(() =>
                {
                    List<string> batch;
                    lock (_logLock)
                    {
                        batch = _logPending.ToList();
                        _logPending.Clear();
                        _logFlushScheduled = false;
                    }

                    foreach (string part in batch.SelectMany(l => l.Split('\n')))
                    {
                        _logLines.Add(part);
                        if (_logLines.Count > 400)
                            _logLines.RemoveAt(0);
                    }
                    if (LogList.Items.Count > 0)
                        LogList.ScrollIntoView(LogList.Items[^1]);
                });
            }
            catch
            {
                // 窗口关闭时 Dispatcher 可能已停止，忽略
            }
        }
    }
}
