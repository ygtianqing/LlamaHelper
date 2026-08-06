using System.Diagnostics;
using System.IO;
using LLama;
using LLama.Common;
using LLama.Sampling;

namespace LlamaHelper;

/// <summary>
/// 跨会话共享的可变选项（聊天开关等）。
/// QwenHistoryTransform 被 ChatSession 克隆时共享同一个实例，因此界面上切换开关能立即生效。
/// </summary>
internal sealed class ChatOptions
{
    /// <summary>深度思考开关：true = 让模型先输出 &lt;think&gt; 思考块再回答；false = 直接回答。</summary>
    public bool ThinkingEnabled { get; set; } = true;
}

/// <summary>
/// 缓存 llama.cpp 原生日志的最后若干行，供模型加载失败时分析真实原因。
/// （llama.cpp 的报错细节只出现在原生日志里，托管异常信息往往只有一句话。）
/// </summary>
internal static class NativeLogBuffer
{
    private static readonly object Lock = new();
    private static readonly List<string> Lines = new();
    private const int MaxLines = 500;

    public static void Add(string line)
    {
        lock (Lock)
        {
            Lines.Add(line);
            if (Lines.Count > MaxLines)
                Lines.RemoveRange(0, Lines.Count - MaxLines);
        }
    }

    public static void Clear()
    {
        lock (Lock)
            Lines.Clear();
    }

    /// <summary>从最近的原生日志里找一条最可能说明失败原因的行。</summary>
    public static string FindHint()
    {
        lock (Lock)
        {
            string? hit = null;
            foreach (string line in Lines)
            {
                if (line.Contains("error", StringComparison.OrdinalIgnoreCase) ||
                    line.Contains("missing tensor", StringComparison.OrdinalIgnoreCase) ||
                    line.Contains("check_tensor_dims", StringComparison.OrdinalIgnoreCase) ||
                    line.Contains("unknown", StringComparison.OrdinalIgnoreCase) ||
                    line.Contains("failed", StringComparison.OrdinalIgnoreCase))
                {
                    hit = line;
                }
            }
            return hit?.Trim() ?? "";
        }
    }
}

/// <summary>
/// 聊天服务：封装所有“和本地大模型打交道”的逻辑。
/// 界面层（MainWindow）只负责显示和交互，不直接接触 LLamaSharp。
///
/// 学习提示（LLamaSharp 的三个核心对象）：
/// - LLamaWeights ：模型本身（权重），加载一次可反复使用；
/// - LLamaContext ：一次推理的“工作区”（上下文、KV 缓存等）；
/// - ChatSession  ：聊天会话，负责把多轮对话串起来、按模板格式化。
/// </summary>
internal sealed class ChatService : IDisposable
{
    /// <summary>系统提示词：告诉模型它是谁、该怎么回答。</summary>
    public const string DefaultSystemPrompt =
        "你是一个运行在用户电脑上的本地 AI 助手（LlamaHelper），由 LLamaSharp 驱动。" +
        "请用简体中文清晰、准确地回答问题，语气友好自然。";

    /// <summary>一个足够大的层数：llama.cpp 会把所有层、输出层都卸载到 GPU。</summary>
    private const int GpuLayersAll = 999;

    /// <summary>
    /// 一次模型加载的结果。
    /// Success 为 false 时，ErrorMessage 是可直接显示给用户的失败原因。
    /// </summary>
    public sealed record LoadResult(
        bool Success,
        string ErrorMessage = "",
        int GpuLayerCount = 0,
        int BlockCount = 0,
        string GpuSummary = "")
    {
        /// <summary>构造一个失败结果。</summary>
        public static LoadResult Failed(string message) => new(false, ErrorMessage: message);
    }

    // ---- 模型与会话（加载成功后才会被赋值）----
    private LLamaWeights? _model;
    private LLamaContext? _context;
    private InteractiveExecutor? _executor;
    private ChatSession? _session;
    private ModelParams? _contextParams;
    private readonly ChatOptions _options = new();

    /// <summary>
    /// 日志事件：界面订阅后显示到日志面板。
    /// 可能从后台线程触发，订阅方需要自己处理跨线程。
    /// </summary>
    public event Action<string>? Log;

    /// <summary>模型是否已加载完成、可以对话。</summary>
    public bool IsLoaded => _model is not null && _context is not null;

    /// <summary>
    /// 深度思考开关。界面上的“深度思考”切换按钮会修改这个值，
    /// 下一次回复时 QwenHistoryTransform 会据此决定是否在 prompt 里追加空思考块。
    /// </summary>
    public bool ThinkingEnabled
    {
        get => _options.ThinkingEnabled;
        set => _options.ThinkingEnabled = value;
    }

    /// <summary>
    /// 加载模型并准备好聊天会话。
    /// 整个流程：找模型文件 → 检测 GPU / CUDA → 规划 GPU 层数 → 加载权重 →
    /// GPU 预热（一次性初始化）→ 创建上下文和会话。
    /// </summary>
    /// <param name="modelPathOverride">手动指定的模型文件路径；为 null 时自动在 model 目录里找。</param>
    /// <param name="contextSize">上下文长度（上下文越大越吃显存）。</param>
    /// <param name="fullGpuMode">true 表示强制所有层进 GPU，放不下直接失败。</param>
    /// <param name="loadProgress">加载进度（0~1），由界面用来更新进度文字。</param>
    /// <param name="onStatus">阶段状态文字（如“正在预热 GPU”），由界面显示。</param>
    public async Task<LoadResult> LoadAsync(
        string? modelPathOverride,
        int contextSize,
        bool fullGpuMode,
        IProgress<float>? loadProgress,
        Action<string>? onStatus)
    {
        // 1. 找到模型文件
        string? modelPath = modelPathOverride ?? FindModelPath();
        if (modelPath is null)
            return LoadResult.Failed(
                "未找到模型文件。请在程序目录下创建 model 文件夹并放入 .gguf 模型，\n" +
                "或点击“选择模型文件…”手动指定。");
        Log?.Invoke($"模型文件：{modelPath}（{FormatSize(new FileInfo(modelPath).Length)}）");

        // 2. 检测 NVIDIA GPU（本程序只允许 GPU 运行，绝不回退 CPU）
        GpuStatus gpu = GpuPlanner.DetectNvidiaGpu();
        if (!gpu.HasNvidiaGpu)
            return LoadResult.Failed("未检测到 NVIDIA GPU。本程序仅支持 GPU(CUDA) 运行，不会回退到 CPU。");
        Log?.Invoke($"检测到 GPU：{gpu.GpuName}，空闲显存 {gpu.FreeVramMiB} MiB / 共 {gpu.TotalVramMiB} MiB");

        // 3. 检查 CUDA 运行时 DLL 是否齐全（ggml-cuda 依赖它们）
        IReadOnlyList<string> missing = GpuPlanner.FindMissingCudaRuntimeDlls();
        if (missing.Count > 0)
            return LoadResult.Failed(
                "未找到 CUDA 12 运行时：\n" +
                string.Join("\n", missing.Select(m => "  · " + m)) +
                "\n\n请安装 CUDA Toolkit 12.x，或把上述 DLL 放到程序目录后点击“重新检测”。");

        // 4. 读取模型结构（层数、词表大小等），规划卸载多少层到 GPU
        GgufInfo info = GgufInfo.Read(modelPath);
        Log?.Invoke($"模型结构：{info.BlockCount} 层，词表 {info.VocabSize:N0}，权重共 {FormatSize(info.TotalWeightBytes)}");

        // MTP（多 token 预测）模型需要新版 llama.cpp 支持，当前内置版本无法加载。
        // 提前在托管层识别出来，避免进入原生加载导致崩溃或模糊的报错。
        if (info.HasMtpTensors)
        {
            return LoadResult.Failed(
                "该模型包含 MTP（多 token 预测）模块，当前 LLamaSharp 0.27.0 内置的 llama.cpp 不支持，无法加载。\n\n" +
                "请换用同型号的“非 MTP”版本（例如 Qwen3.5-4B-Q4_K_M.gguf）。\n" +
                "两者的回答质量相同，MTP 只是新版 llama.cpp 的加速模块，不影响输出。");
        }

        int gpuLayers = ResolveGpuLayers(info, gpu.FreeVramMiB, contextSize, fullGpuMode);
        if (gpuLayers <= 0)
            return LoadResult.Failed(
                "当前 GPU 显存不足，无法卸载任何层到 GPU。\n" +
                "本程序仅支持 GPU 运行；请关闭占用显存的其他程序，或换用显存更大的 GPU。");

        // 5. 创建加载参数并加载模型（耗时较长，放到后台线程执行）。
        //    new ModelParams 会触发原生库（CUDA 后端）初始化；如果启动时提前初始化失败，
        //    这里会拿到明确的托管异常（TypeInitializationException），不能让它直接崩掉界面。
        ModelParams parameters;
        try
        {
            parameters = new ModelParams(modelPath)
            {
                ContextSize = (uint)contextSize,
                GpuLayerCount = gpuLayers
            };
        }
        catch (Exception ex)
        {
            Log?.Invoke(ex.ToString());
            return LoadResult.Failed(BuildInitErrorMessage(ex));
        }
        _contextParams = parameters;
        Log?.Invoke($"开始加载：GPU 卸载 {gpuLayers}/{info.BlockCount} 层，上下文 {contextSize}，仅 CUDA 后端");
        onStatus?.Invoke("正在加载模型…");

        // 加载前清空原生日志缓冲，这样失败时拿到的都是本次加载的日志
        NativeLogBuffer.Clear();
        LLamaWeights newModel;
        try
        {
            newModel = await Task.Run(
                () => LLamaWeights.LoadFromFileAsync(parameters, CancellationToken.None, loadProgress));
        }
        catch (Exception ex)
        {
            Log?.Invoke(ex.ToString());
            return LoadResult.Failed(BuildLoadErrorMessage(ex));
        }

        // 6. GPU 预热：首次 CUDA 推理有约 30-40 秒的一次性初始化（内核编译/驱动热身）。
        //    提前在这里消化掉，否则用户的第一轮对话会长时间“CPU 满载、GPU 空转”。
        onStatus?.Invoke("正在预热 GPU 推理（首次约需 30-40 秒，仅此一次）…");
        Log?.Invoke("GPU 预热：首次推理需要初始化 CUDA 内核，约 30-40 秒…");
        try
        {
            var warmSw = Stopwatch.StartNew();
            await Task.Run(() => WarmUpGpu(newModel, parameters));
            warmSw.Stop();
            Log?.Invoke($"GPU 预热完成（{warmSw.Elapsed.TotalSeconds:F1}s），首轮对话将即时响应。");
        }
        catch (Exception ex)
        {
            Log?.Invoke($"GPU 预热未完成（不影响使用，但首轮对话可能需要等待）：{ex.Message}");
        }

        // 7. 创建聊天用的上下文（KV 缓存、计算缓冲都在这里）
        var newContext = await Task.Run(() => newModel.CreateContext(parameters));

        // 8. 换掉旧模型，创建新会话
        try { _context?.Dispose(); } catch { }
        try { _model?.Dispose(); } catch { }
        _model = newModel;
        _context = newContext;
        CreateSession();

        string gpuSummary = $"{gpu.GpuName} · 显存 {gpu.FreeVramMiB / 1024.0:F2} / " +
                            $"{gpu.TotalVramMiB / 1024.0:F1} GB 空闲 · CUDA 后端";
        return new LoadResult(true, GpuLayerCount: gpuLayers, BlockCount: info.BlockCount, GpuSummary: gpuSummary);
    }

    /// <summary>
    /// 发送一条用户消息并返回模型的流式回答（一个字一个字往外蹦）。
    /// </summary>
    /// <param name="userText">用户输入的文字。</param>
    /// <param name="inferenceParams">生成参数（最大 token 数、温度、采样方式等）。</param>
    /// <param name="ct">取消令牌：点“停止”时用来中断生成。</param>
    public IAsyncEnumerable<string> ChatAsync(string userText, InferenceParams inferenceParams, CancellationToken ct)
    {
        if (_session is null)
            throw new InvalidOperationException("模型尚未加载，请先点击“重新加载模型”。");

        var message = new ChatHistory.Message(AuthorRole.User, userText);
        return _session.ChatAsync(message, inferenceParams, ct);
    }

    /// <summary>清空对话历史，重新开始一个新会话（模型不重新加载）。</summary>
    /// <summary>
    /// 开启一段全新的对话：丢弃所有历史消息，并释放旧会话占用的上下文 / KV 缓存，
    /// 然后创建一个全新的上下文（模型权重保留在内存里，不需要重新加载）。
    /// </summary>
    public async Task StartNewConversationAsync()
    {
        if (_model is null || _contextParams is null)
            return;

        _session = null;
        _executor = null;

        // 释放旧上下文（KV 缓存、计算缓冲等 GPU/内存资源随之回收）
        LLamaContext? oldContext = _context;
        _context = null;
        try { oldContext?.Dispose(); }
        catch { /* 释放失败不阻塞新会话 */ }

        // 用同样的参数重建一个全新的上下文（几秒内完成）
        _context = await Task.Run(() => _model.CreateContext(_contextParams));
        CreateSession();

        Log?.Invoke("全新对话已就绪：旧上下文 / KV 缓存已释放，模型保持加载状态。");
    }

    /// <summary>释放模型和上下文占用的资源。</summary>
    public void Dispose()
    {
        _session = null;
        _executor = null;
        try { _context?.Dispose(); } catch { }
        try { _model?.Dispose(); } catch { }
        _context = null;
        _model = null;
    }

    // ---------------------------------------------------------------- 内部方法

    /// <summary>在 model 目录（或程序目录）里找第一个 .gguf 模型文件。</summary>
    private static string? FindModelPath()
    {
        string dir = Path.Combine(AppContext.BaseDirectory, "model");
        if (Directory.Exists(dir))
            return Directory.EnumerateFiles(dir, "*.gguf").FirstOrDefault();

        return Directory.EnumerateFiles(AppContext.BaseDirectory, "*.gguf").FirstOrDefault();
    }

    /// <summary>
    /// 决定卸载多少层到 GPU。
    /// “自动适配”用内置估算器按空闲显存计算；“全部层”要求整个模型都进显存。
    /// </summary>
    private int ResolveGpuLayers(GgufInfo info, long freeVramMiB, int contextSize, bool fullGpuMode)
    {
        if (fullGpuMode)
        {
            double needMiB = GpuPlanner.EstimateFullGpuVramMiB(info, contextSize);
            if (needMiB > freeVramMiB)
            {
                Log?.Invoke($"“全部层（强制仅 GPU）”模式需要约 {needMiB / 1024.0:F2} GB 显存，" +
                            $"但当前空闲只有 {freeVramMiB / 1024.0:F2} GB。");
                return 0;
            }
            return GpuLayersAll;
        }

        // 注意：llama_params_fit 的 P/Invoke 在 0.27.0 下会直接崩溃进程，所以用内置估算器。
        int estimated = GpuPlanner.EstimateMaxGpuLayers(info, freeVramMiB, contextSize);
        Log?.Invoke($"估算结果：GPU 卸载 {estimated}/{info.BlockCount} 层");
        return estimated;
    }

    /// <summary>
    /// GPU 预热：用一次性上下文做一次接近真实对话的短推理，
    /// 把首次 CUDA 推理的一次性初始化开销提前消化掉。
    /// </summary>
    private static void WarmUpGpu(LLamaWeights model, ModelParams parameters)
    {
        using var warmContext = model.CreateContext(parameters);
        var executor = new InteractiveExecutor(warmContext);

        var template = new LLamaTemplate(model, strict: true) { AddAssistant = true };
        template.Add("system", DefaultSystemPrompt);
        template.Add("user", "你好，请简单介绍一下你自己。");
        string prompt = LLamaTemplate.Encoding.GetString(template.Apply());

        var inference = new InferenceParams
        {
            MaxTokens = 32,
            SamplingPipeline = new DefaultSamplingPipeline { Temperature = 0.1f }
        };

        foreach (var _ in executor.InferAsync(prompt, inference).ToBlockingEnumerable())
        {
        }
    }

    /// <summary>创建新的聊天会话（带 Qwen 聊天模板，历史从系统提示词开始）。</summary>
    private void CreateSession()
    {
        var history = new ChatHistory();
        history.AddMessage(AuthorRole.System, DefaultSystemPrompt);

        _executor = new InteractiveExecutor(_context!);
        _session = new ChatSession(_executor, history)
            .WithHistoryTransform(new QwenHistoryTransform(_model!, _options));
    }

    /// <summary>
    /// 根据托管异常和原生日志，拼出一句用户能看懂的错误提示。
    /// </summary>
    private static string BuildLoadErrorMessage(Exception ex)
    {
        string hint = NativeLogBuffer.FindHint();
        string reason = hint.Length > 0 ? hint : ex.Message;

        if (reason.Contains("missing tensor", StringComparison.OrdinalIgnoreCase) ||
            reason.Contains("check_tensor_dims", StringComparison.OrdinalIgnoreCase))
        {
            return "模型与当前内置的 llama.cpp 版本不兼容，无法加载。\n\n" +
                   $"原生日志：{reason}\n\n" +
                   "这通常表示该 GGUF 由更新的工具转换（例如 MTP 变体），需要新版 llama.cpp 支持。\n" +
                   "请换用同型号的标准（非 MTP）GGUF 模型。";
        }

        if (reason.Contains("unknown model architecture", StringComparison.OrdinalIgnoreCase))
        {
            return "未知的模型架构，当前内置的 llama.cpp 不支持该模型。\n请换用 llama.cpp 支持的 GGUF 模型。";
        }

        return $"模型加载失败：{ex.Message}\n\n（可展开下方“运行日志”查看 llama.cpp 的原生错误信息）";
    }

    /// <summary>
    /// new ModelParams 阶段失败（原生库 / CUDA 后端初始化失败）时的错误提示。
    /// </summary>
    private static string BuildInitErrorMessage(Exception ex)
    {
        string hint = NativeLogBuffer.FindHint();

        if (!App.NativeInitSucceeded)
        {
            return
                "CUDA 原生库初始化失败，无法加载模型。\n\n" +
                (hint.Length > 0 ? $"原生日志：{hint}\n\n" : "") +
                "详细原因已写入程序目录下的 startup.log，请打开查看。\n" +
                "常见原因：NVIDIA 驱动与 CUDA 12 运行时不匹配、显卡被其他程序占用，或显卡不支持 CUDA。\n" +
                "修复后重新启动本程序即可。";
        }

        if (ex is System.AccessViolationException)
        {
            return
                "初始化模型时发生内存访问错误（AccessViolationException）。\n\n" +
                "这通常是 CUDA 后端初始化时崩溃，详细信息已写入 crash.log 和 startup.log。\n" +
                "建议先重启电脑再试；若仍复现，请把 crash.log 的内容发给我。";
        }

        return $"初始化模型参数失败：{ex.Message}\n\n（可展开下方“运行日志”查看原生错误信息）";
    }

    /// <summary>把字节数格式化成人类可读的大小（如 2.55 GB）。</summary>
    private static string FormatSize(long bytes)
    {
        if (bytes >= 1024L * 1024 * 1024)
            return $"{bytes / 1024.0 / 1024 / 1024:F2} GB";
        if (bytes >= 1024L * 1024)
            return $"{bytes / 1024.0 / 1024:F1} MB";
        return $"{bytes / 1024.0:F1} KB";
    }
}
