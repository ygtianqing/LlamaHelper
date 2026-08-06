# LlamaHelper

基于 [LLamaSharp](https://github.com/SciSharp/LLamaSharp) 的本地大模型聊天应用（WPF / .NET 8）。

## 功能

- 开箱即用的聊天界面：气泡式消息、流式输出、停止生成
- “清空对话”会弹窗确认，然后开启一段全新的对话：清空所有历史，并释放旧会话的上下文 / KV 缓存（模型无需重新加载）
- 每条消息（你的输入和 AI 的输出）下方都有“复制”按钮，一键复制整条聊天记录
- 模型的思考过程（`<think>` 块）自动用淡色斜体显示，与正式回答区分开
- “深度思考”开关：开启时在 prompt 里强制打开 `<think>` 块，模型一定会先输出思考过程再回答；
  关闭时改为空思考块，模型直接回答、不再输出 `<think>` 块
- **仅 GPU(CUDA) 运行**：
  - 只引用 `LLamaSharp.Backend.Cuda12.Windows` 后端包（不引用 CPU 后端）
  - 启动时通过 `NativeLibraryConfig.WithLibrary(...)` 直接指定 `cuda12/llama.dll` 并禁止回退到 CPU
    （LLamaSharp 0.27.0 自带的库选择策略即使 `WithCuda(true)` 也可能选到 avx2/CPU 库，必须显式指定路径）
  - 启动时自动补齐 CUDA12 包缺失的 `ggml-cpu.dll`（官方 `Cuda12` 包漏了该文件，不补会加载失败）
  - 自动检测 NVIDIA 显卡、空闲显存和 CUDA 12 运行时，缺失时给出明确提示
- GPU 层数两种模式：
  - **自动适配显存（推荐）**：读取 GGUF 头部估算每层权重与 KV/SSM 缓存，按当前空闲显存计算可卸载的层数
    （注：0.27.0 的 `llama_params_fit` P/Invoke 会直接崩溃进程，已改用内置估算器）
  - **全部层（强制仅 GPU）**：要求整个模型（含输出层）都放入显存，放不下会直接报错而不是偷偷用 CPU
- 自动套用模型自带的 chat template（Qwen 等格式），避免出现 `User:/Assistant:` 前缀、回复无法正常结束
- 启动时自动做一次 GPU 预热推理：首次 CUDA 推理有约 30-40 秒的一次性初始化（内核编译/驱动热身），
  提前在加载阶段消化掉，保证第一轮对话立即出字而不是“CPU 满载、GPU 空转”等上半天
- 参数可调：上下文长度、最大生成 Token、温度、深度思考开关
- 运行日志面板：可查看 CUDA 初始化、模型加载、层卸载情况
- 模型加载进度、生成速度（字符/秒）显示

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 操作系统 | Windows x64 |
| GPU | NVIDIA 显卡（CUDA 12 驱动） |
| CUDA 运行时 | `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`（安装 CUDA Toolkit 12.x 即可） |
| .NET SDK | 8.0 或更高 |
| 模型文件 | 放在 `LlamaHelper/model/` 下的 `.gguf` 文件 |

> 注意：整个模型全部放入显存所需空间约为「模型文件大小 + KV 缓存 + 约 1 GB 计算缓冲」。
> 例如本仓库自带的 `Qwen3.5-4B-Q4_K_M.gguf`（2.55 GB）全部放入显存约需 **3.6 GB** 以上。
> 显存不足时会自动卸载尽可能多的层（部分层仍会占用少量 CPU 内存），并在界面上显示实际卸载层数。

## 运行

```powershell
dotnet build LlamaHelper/LlamaHelper.csproj
dotnet run --project LlamaHelper/LlamaHelper.csproj
```

或直接运行 `LlamaHelper/bin/Debug/net8.0-windows/LlamaHelper.exe`。

也可以用命令行直接指定要加载的模型（跳过文件选择）：

```powershell
LlamaHelper.exe --model "D:\path\to\model.gguf"
```

首次构建会把 `model/` 下的模型文件复制到输出目录。

## 换模型

把任意 llama.cpp 支持的 `.gguf` 模型放到 `LlamaHelper/model/` 目录后重新启动即可；
也可以点击界面错误横幅中的“选择模型文件…”手动指定。程序会自动读取 GGUF 头部信息来估算显存占用。

> 注意：带有 **MTP（多 token 预测）** 模块的模型（张量名含 `nextn`，例如 `DeepSeek-V4-Pro-Qwen3.5-4B-MTP-*`）
> 需要新版 llama.cpp 支持，而 LLamaSharp 0.27.0 内置的版本无法加载，程序会直接给出明确提示。
> 请换用同型号的“非 MTP”版本（回答质量相同，MTP 只是加速模块）。

> 该模型的思考过程较长（Qwen3.5 风格，先输出 `<think>` 块再回答），
> 因此“最大 Token”默认值为 1024；如果回复被截断，可在界面上调大该值。

> 首次启动比平时慢约 30-40 秒，是 GPU 预热阶段（界面会显示“正在预热 GPU 推理”），
> 只有第一次启动需要；预热完成后首轮对话的延迟会从几十秒降到 1 秒以内。

## 常见问题

### 提示缺少 CUDA 运行时

`ggml-cuda.dll` 依赖 `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`。
请安装 [CUDA Toolkit 12.x](https://developer.nvidia.com/cuda-downloads)，或把这三个 DLL 放到程序目录后点击“重新检测”。

### 点击“选择模型文件”时报 AccessViolationException

程序启动时会**提前初始化 CUDA 原生库**（`llama_backend_init`），成功或失败都会写入程序目录下的 `startup.log`。
正常启动时日志最后一行应为“原生库已提前初始化（CUDA 后端就绪）”。
如果初始化失败，请打开 `startup.log` 查看原因，通常是 NVIDIA 驱动与 CUDA 12 运行时不匹配、
显卡被其他程序占用，或显卡不支持 CUDA。修复后重新启动程序即可。

### 提示显存不足

选择“自动适配显存”模式，或换用更小的模型（量化等级更高 / 参数量更小的 GGUF）。

### 界面卡住 / 报错

展开“运行日志”面板查看 CUDA 与模型加载日志；程序异常会写入程序目录下的 `crash.log`。

## 代码结构

- `MainWindow.xaml(.cs)`：聊天界面与交互逻辑（只负责显示，不直接接触 LLamaSharp）
- `ChatService.cs`：聊天服务——模型加载、GPU 层数规划、GPU 预热、聊天会话、清空历史
- `App.xaml.cs`：启动时强制 CUDA 库加载、补齐缺失 DLL、崩溃日志
- `GgufInfo.cs`：GGUF 头部解析（层数、KV 头数、每层权重字节数等），用于显存估算
- `GpuPlanner.cs`：nvidia-smi 检测、CUDA 运行时检测、显存规划
- `QwenHistoryTransform.cs`：把对话历史转成模型自带的 chat template 格式
- `ChatMessageViewModel.cs`：聊天气泡视图模型（含思考过程 / 正式回答拆分）

> 学习提示：想看代码时从 `MainWindow.xaml.cs` 开始（界面流程），
> 再进入 `ChatService.cs` 看模型是怎么加载和聊天的。

## 排查技巧

- 生成时 CPU 高是正常的：llama.cpp 在 GPU 解码的同时还要做图调度、采样、词表查找等 CPU 工作，
  会占满 3-5 个核心；GPU 侧则稳定在 80-90% 利用率。
- 任务管理器的“GPU”图表默认显示 3D 引擎，CUDA 计算需要展开图表勾选“CUDA”引擎查看。
- 进程带 `--selftest` 启动会自动加载模型、发一条测试消息并写入 `selftest.log`，
  可用于验证“首 token 延迟”和 GPU 是否真的在工作。
