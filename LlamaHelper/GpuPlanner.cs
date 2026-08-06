using System.Diagnostics;
using System.IO;

namespace LlamaHelper;

/// <summary>nvidia-smi 查询到的 GPU 状态。</summary>
internal sealed record GpuStatus(bool HasNvidiaGpu, string GpuName, long TotalVramMiB, long FreeVramMiB)
{
    public static GpuStatus None { get; } = new(false, "", 0, 0);
}

/// <summary>
/// GPU 检测与显存规划。
/// 本程序只允许 GPU(CUDA) 运行，因此这些检测结果直接决定能否启动。
/// </summary>
internal static class GpuPlanner
{
    private const long MiB = 1024 * 1024;

    /// <summary>估算中预留的 CUDA 计算缓冲 + 安全余量（与 llama.cpp 默认 margin 相当）。</summary>
    private const double OverheadMiB = 1024;

    /// <summary>“全部层（强制仅 GPU）”模式的预检余量：此模式直接尝试加载，实际分配由 llama.cpp 处理。</summary>
    private const double FullModeCheckOverheadMiB = 700;

    public static GpuStatus DetectNvidiaGpu()
    {
        try
        {
            using var p = new Process
            {
                StartInfo = new ProcessStartInfo
                {
                    FileName = "nvidia-smi",
                    Arguments = "--query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits",
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true
                }
            };

            if (!p.Start()) return GpuStatus.None;
            string output = p.StandardOutput.ReadToEnd();
            if (!p.WaitForExit(10_000)) return GpuStatus.None;

            string? line = output.Split('\n')
                .Select(l => l.Trim())
                .FirstOrDefault(l => l.Length > 0);
            if (line is null) return GpuStatus.None;

            // 格式: "NVIDIA GeForce GTX 1050 Ti, 4096, 3395"
            string[] parts = line.Split(',');
            if (parts.Length < 3) return GpuStatus.None;
            if (!long.TryParse(parts[^1].Trim(), out long freeMiB)) return GpuStatus.None;
            if (!long.TryParse(parts[^2].Trim(), out long totalMiB)) return GpuStatus.None;
            string name = string.Join(",", parts.Take(parts.Length - 2)).Trim();
            return new GpuStatus(true, name, totalMiB, freeMiB);
        }
        catch
        {
            return GpuStatus.None;
        }
    }

    /// <summary>
    /// 检查 CUDA 12 运行时是否可用（llama.cpp 的 CUDA 后端依赖这些 DLL）。
    /// 返回缺失的 DLL 文件名列表；为空表示齐全。
    /// </summary>
    public static IReadOnlyList<string> FindMissingCudaRuntimeDlls()
    {
        string[] required =
        {
            "cudart64_12.dll",
            "cublas64_12.dll",
            "cublasLt64_12.dll"
        };

        var candidates = new List<string> { AppContext.BaseDirectory };

        string? path = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrEmpty(path))
            candidates.AddRange(path.Split(Path.PathSeparator).Where(s => !string.IsNullOrWhiteSpace(s)));

        for (int v = 12; v <= 13; v++)
        {
            string? cudaPath = Environment.GetEnvironmentVariable($"CUDA_PATH_V{v}_0");
            if (!string.IsNullOrEmpty(cudaPath))
                candidates.Add(Path.Combine(cudaPath, "bin"));
        }

        string? cudaPathGeneric = Environment.GetEnvironmentVariable("CUDA_PATH");
        if (!string.IsNullOrEmpty(cudaPathGeneric))
            candidates.Add(Path.Combine(cudaPathGeneric, "bin"));

        try
        {
            string toolkitRoot = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                "NVIDIA GPU Computing Toolkit", "CUDA");
            if (Directory.Exists(toolkitRoot))
            {
                foreach (string dir in Directory.GetDirectories(toolkitRoot, "v12*"))
                    candidates.Add(Path.Combine(dir, "bin"));
            }
        }
        catch
        {
            // 忽略目录枚举失败
        }

        var found = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string dir in candidates.Where(Directory.Exists))
        {
            foreach (string dll in required)
            {
                if (File.Exists(Path.Combine(dir, dll)))
                    found.Add(dll);
            }
        }

        return required.Where(r => !found.Contains(r)).ToList();
    }

    /// <summary>
    /// 估算当前空闲显存最多能卸载多少层到 GPU。
    /// 返回 -1 表示任意层数都放不下；0 表示放不下任何一层。
    /// </summary>
    public static int EstimateMaxGpuLayers(GgufInfo info, long freeVramMiB, int contextSize)
    {
        double perLayerMiB = info.AvgLayerWeightBytes / MiB;
        double kvPerLayerMiB = info.KvCacheBytesPerLayer(contextSize) / MiB;

        for (int k = info.BlockCount; k >= 0; k--)
        {
            double needed = OverheadMiB + k * (perLayerMiB + kvPerLayerMiB);
            if (needed <= freeVramMiB)
                return k;
        }
        return -1;
    }

    /// <summary>整个模型（含输出层）全部放进显存所需的估算值（MiB）。</summary>
    public static double EstimateFullGpuVramMiB(GgufInfo info, int contextSize)
    {
        return info.TotalWeightBytes / MiB
               + info.KvCacheAllBytes(contextSize) / MiB
               + FullModeCheckOverheadMiB;
    }
}
