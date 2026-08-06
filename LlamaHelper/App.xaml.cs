using System.IO;
using System.Windows;
using System.Windows.Threading;
using LLama.Native;

namespace LlamaHelper
{
    /// <summary>
    /// Interaction logic for App.xaml
    /// </summary>
    public partial class App : Application
    {
        /// <summary>UI 线程发生未处理异常时触发（主窗口会显示到错误横幅）。</summary>
        public static event Action<string>? UnhandledUiError;

        /// <summary>llama.cpp 原生日志行事件（可能在任意线程触发，订阅方需自行切线程）。</summary>
        public static event Action<string>? NativeLogLine;

        /// <summary>命令行 --model 参数指定的模型路径（供启动时直接加载指定模型）。</summary>
        public static string? ModelPathOverride { get; set; }

        /// <summary>原生库（CUDA 后端）是否已在启动时成功初始化。</summary>
        public static bool NativeInitSucceeded { get; private set; }

        protected override void OnStartup(StartupEventArgs e)
        {
            base.OnStartup(e);

            AppDomain.CurrentDomain.UnhandledException += (_, args) =>
                LogCrash(args.ExceptionObject?.ToString() ?? "unknown");
            DispatcherUnhandledException += (_, args) =>
            {
                LogCrash(args.Exception.ToString());
                UnhandledUiError?.Invoke(args.Exception.Message);
                args.Handled = true;
            };

            // 本程序强制 GPU(CUDA) 运行：
            ConfigureNativeLibrary();

            // 解析命令行参数：--model <路径>
            for (int i = 0; i < e.Args.Length - 1; i++)
            {
                if (e.Args[i].Equals("--model", StringComparison.OrdinalIgnoreCase))
                    ModelPathOverride = e.Args[i + 1];
            }

            // 提前初始化原生库（CUDA 后端）。
            // 正常情况下 llama_backend_init 会在第一次 new ModelParams 时才触发；
            // 若被推迟到“点击选择模型文件之后”才初始化，容易在运行较久的环境里崩溃
            // （表现为 new ModelParams 时的 System.AccessViolationException）。
            // 这里在启动早期主动触发一次：成功则后续加载秒过，失败则留下明确日志。
            try
            {
                NativeApi.llama_empty_call();
                NativeInitSucceeded = true;
                LogStartup("原生库已提前初始化（CUDA 后端就绪）。");
            }
            catch (Exception ex)
            {
                NativeInitSucceeded = false;
                LogStartup($"原生库提前初始化失败：{ex.GetType().Name}: {ex.Message}");
            }
        }

        /// <summary>
        /// 配置原生库加载：固定加载 CUDA 后端，绝不回退到 CPU。
        ///
        /// 两个必要处理：
        /// 1. LLamaSharp 0.27.0 自带的库选择策略存在缺陷（配置了 CUDA 仍可能选中 vulkan/CPU 候选），
        ///    因此用 WithLibrary 直接指定 cuda12 目录下的 llama.dll；
        /// 2. CUDA 版 ggml.dll 依赖 ggml-cpu.dll，但官方 Cuda12 包没有把该文件放进 cuda12 目录，
        ///    需要从相邻的 avx 变体目录复制一份，否则 CUDA 库加载失败。
        /// </summary>
        private static void ConfigureNativeLibrary()
        {
            // 日志回调必须在原生库初始化（NativeApi 静态构造）之前注册，
            // 否则 llama.cpp 的原生日志会丢失（回退到 stderr，界面收不到）。
            // 这里先把日志收进环形缓冲，再转发给界面订阅方。
            NativeLibraryConfig.All.WithLogCallback((level, message) =>
            {
                string line = $"[{level}] {message.Trim()}";
                NativeLogBuffer.Add(line);
                NativeLogLine?.Invoke(line);
            });

            try
            {
                string baseDir = AppContext.BaseDirectory;
                string runtimes = Path.Combine(baseDir, "runtimes");
                if (Directory.Exists(runtimes))
                {
                    string cudaDir = Directory.GetDirectories(runtimes, "cuda12", SearchOption.AllDirectories)
                        .FirstOrDefault(d => File.Exists(Path.Combine(d, "llama.dll")))
                        ?? throw new FileNotFoundException("未找到 CUDA 原生库目录 runtimes/*/native/cuda12");

                    string cpuDll = Path.Combine(cudaDir, "ggml-cpu.dll");
                    if (!File.Exists(cpuDll))
                    {
                        string nativeRoot = Path.GetDirectoryName(cudaDir)!;
                        string? src = new[] { "avx2", "avx", "avx512", "noavx" }
                            .Select(v => Path.Combine(nativeRoot, v, "ggml-cpu.dll"))
                            .FirstOrDefault(File.Exists);
                        if (src is not null)
                        {
                            File.Copy(src, cpuDll);
                            LogStartup($"已补齐 CUDA 目录缺少的 {Path.GetFileName(cpuDll)}（来源：{src}）");
                        }
                        else
                        {
                            LogStartup("警告：找不到可复制的 ggml-cpu.dll，CUDA 库可能加载失败");
                        }
                    }

                    NativeLibraryConfig.All
                        .WithCuda(true)
                        .WithVulkan(false)
                        .WithAutoFallback(false)
                        .WithLibrary(Path.Combine(cudaDir, "llama.dll"), null);
                    LogStartup($"已配置 CUDA 原生库：{Path.Combine(cudaDir, "llama.dll")}");
                    return;
                }
            }
            catch (Exception ex)
            {
                LogStartup($"CUDA 库配置失败：{ex.Message}");
            }

            // 兜底：找不到 cuda12 目录时仍强制 CUDA、禁止回退，让后续错误提示更明确
            NativeLibraryConfig.All
                .WithCuda(true)
                .WithVulkan(false)
                .WithAutoFallback(false);
        }

        private static void LogStartup(string message)
        {
            try
            {
                File.AppendAllText(
                    Path.Combine(AppContext.BaseDirectory, "startup.log"),
                    $"[{DateTime.Now:HH:mm:ss}] {message}\n");
            }
            catch
            {
                // 忽略日志写入失败
            }
        }

        private static void LogCrash(string detail)
        {
            try
            {
                File.WriteAllText(
                    Path.Combine(AppContext.BaseDirectory, "crash.log"),
                    $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}]\n{detail}");
            }
            catch
            {
                // 日志写入失败时忽略
            }
        }
    }
}
