using System.IO;
using System.Text;

namespace LlamaHelper;

/// <summary>
/// 从 GGUF 文件头部读取模型结构信息，用于估算 GPU 显存占用。
/// 只读取头部和 tensor 信息区（几 MB），不读取模型权重数据。
/// </summary>
internal sealed class GgufInfo
{
    public int BlockCount { get; private set; } = 32;
    public int EmbeddingLength { get; private set; } = 4096;
    public int HeadCountKv { get; private set; } = 4;
    public int KeyLength { get; private set; } = 256;
    public int ValueLength { get; private set; } = 256;
    public int SsmStateSize { get; private set; } = 128;
    public int SsmGroupCount { get; private set; } = 16;
    public int SsmInnerSize { get; private set; } = 4096;
    public int FullAttentionInterval { get; private set; } = 1;
    public int VocabSize { get; private set; }

    public long FileSizeBytes { get; private set; }
    public long LayerWeightBytes { get; private set; }
    public long NonLayerWeightBytes { get; private set; }
    public long TotalWeightBytes => LayerWeightBytes + NonLayerWeightBytes;

    /// <summary>
    /// 是否包含 MTP（多 token 预测）模块张量（如 blk.N.nextn.*）。
    /// 这类模型需要新版 llama.cpp 支持，LLamaSharp 0.27.0 内置的版本无法加载。
    /// </summary>
    public bool HasMtpTensors { get; private set; }

    public double AvgLayerWeightBytes => BlockCount > 0 ? (double)LayerWeightBytes / BlockCount : 0;

    /// <summary>KV / SSM 状态缓存：卸载到 GPU 的每个块平均需要多少字节。</summary>
    public long KvCacheBytesPerLayer(int contextSize)
    {
        int attentionLayers = Math.Max(1, (BlockCount + FullAttentionInterval - 1) / FullAttentionInterval);
        int ssmLayers = Math.Max(0, BlockCount - attentionLayers);

        // 注意力层 KV 缓存：K、V 各一份，f16(2 字节)，随上下文增长
        long attnBytes = (long)attentionLayers * 2 * contextSize * HeadCountKv * Math.Max(KeyLength, ValueLength) * 2;
        // Mamba/SSM 状态缓存：按层固定（不随上下文增长），约为 inner_size * state_size 个 f32
        long ssmBytes = (long)ssmLayers * (long)SsmInnerSize * SsmStateSize * 4;
        return (attnBytes + ssmBytes) / Math.Max(1, BlockCount);
    }

    public long KvCacheAllBytes(int contextSize) => KvCacheBytesPerLayer(contextSize) * BlockCount;

    public static GgufInfo Read(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var br = new BinaryReader(fs, Encoding.UTF8);

        if (br.ReadUInt32() != 0x46554747u) // "GGUF"
            throw new InvalidDataException("不是有效的 GGUF 文件");

        _ = br.ReadUInt32();               // version
        ulong tensorCount = br.ReadUInt64();
        ulong metadataCount = br.ReadUInt64();

        var info = new GgufInfo { FileSizeBytes = fs.Length };
        string arch = "";

        for (ulong i = 0; i < metadataCount; i++)
        {
            string key = ReadString(br);
            uint vtype = br.ReadUInt32();

            if (key == "general.architecture")
            {
                arch = ReadValue(br, vtype, skipStringPayload: false) as string ?? "";
                continue;
            }

            object? value = ReadValue(br, vtype, skipStringPayload: key == "tokenizer.ggml.tokens");
            ApplyMetadata(info, arch, key, value);
        }

        // ---- tensor 信息区：名称、维度、类型、数据偏移 ----
        long dataSectionStart = fs.Position;
        long layerBytes = 0;
        long nonLayerBytes = 0;
        ulong? previousOffset = null;
        string? previousName = null;
        string? lastName = null;

        for (ulong i = 0; i < tensorCount; i++)
        {
            string name = ReadString(br);
            uint nDims = br.ReadUInt32();
            for (int d = 0; d < nDims; d++)
                _ = br.ReadUInt64();
            _ = br.ReadUInt32();   // ggml type
            ulong offset = br.ReadUInt64();

            // MTP 模块张量以 nextn 或 mtp 命名（例如 blk.32.nextn.eh_proj.weight）
            if (name.Contains("nextn", StringComparison.OrdinalIgnoreCase) ||
                name.Contains(".mtp.", StringComparison.OrdinalIgnoreCase))
            {
                info.HasMtpTensors = true;
            }

            // offset 差值属于“前一个”张量
            if (previousOffset.HasValue && previousName is not null)
            {
                long size = (long)(offset - previousOffset.Value);
                if (previousName.StartsWith("blk.", StringComparison.Ordinal))
                    layerBytes += Math.Max(0, size);
                else
                    nonLayerBytes += Math.Max(0, size);
            }

            previousOffset = offset;
            previousName = name;
            lastName = name;
        }

        // 最后一个张量没有后继偏移，用 文件末尾 - 数据区起点 - 自身偏移 估算
        if (previousOffset.HasValue)
        {
            long lastSize = fs.Length - dataSectionStart - (long)previousOffset.Value;
            if (lastSize > 0)
            {
                if (lastName?.StartsWith("blk.", StringComparison.Ordinal) == true)
                    layerBytes += lastSize;
                else
                    nonLayerBytes += lastSize;
            }
        }

        info.LayerWeightBytes = layerBytes;
        info.NonLayerWeightBytes = nonLayerBytes;

        // 修正 BlockCount：优先用元数据；缺失时从 blk.* 张量推断
        if (info.BlockCount <= 0)
            info.BlockCount = 1;

        return info;
    }

    private static void ApplyMetadata(GgufInfo info, string arch, string key, object? value)
    {
        int i32 = ToInt(value);
        switch (key)
        {
            case string k when k == $"{arch}.block_count" || k == "llama.block_count":
                info.BlockCount = i32;
                break;
            case string k when k == $"{arch}.embedding_length" || k == "llama.embedding_length":
                info.EmbeddingLength = i32;
                break;
            case string k when k == $"{arch}.attention.head_count_kv" || k == "llama.attention.head_count_kv":
                info.HeadCountKv = i32;
                break;
            case string k when k == $"{arch}.attention.key_length" || k == "llama.attention.key_length":
                info.KeyLength = i32;
                break;
            case string k when k == $"{arch}.attention.value_length" || k == "llama.attention.value_length":
                info.ValueLength = i32;
                break;
            case string k when k == $"{arch}.ssm.state_size" || k == "llama.ssm.state_size":
                info.SsmStateSize = i32;
                break;
            case string k when k == $"{arch}.ssm.group_count" || k == "llama.ssm.group_count":
                info.SsmGroupCount = i32;
                break;
            case string k when k == $"{arch}.ssm.inner_size" || k == "llama.ssm.inner_size":
                info.SsmInnerSize = i32;
                break;
            case string k when k == $"{arch}.full_attention_interval" || k == "llama.full_attention_interval":
                info.FullAttentionInterval = i32;
                break;
            case "tokenizer.ggml.tokens":
                info.VocabSize = ToInt(value);
                break;
        }
    }

    private static int ToInt(object? value) => value switch
    {
        byte b => b,
        sbyte sb => sb,
        ushort us => us,
        short s => s,
        uint ui => (int)ui,
        int i => i,
        ulong ul => (int)Math.Min(ul, int.MaxValue),
        long l => (int)Math.Clamp(l, int.MinValue, int.MaxValue),
        _ => 0
    };

    private static string ReadString(BinaryReader br)
    {
        ulong len = br.ReadUInt64();
        if (len > int.MaxValue) throw new InvalidDataException("GGUF 字符串长度异常");
        byte[] bytes = br.ReadBytes((int)len);
        return Encoding.UTF8.GetString(bytes);
    }

    private static object? ReadValue(BinaryReader br, uint type, bool skipStringPayload)
    {
        switch (type)
        {
            case 0: return br.ReadByte();
            case 1: return br.ReadSByte();
            case 2: return br.ReadUInt16();
            case 3: return br.ReadInt16();
            case 4: return br.ReadUInt32();
            case 5: return br.ReadInt32();
            case 6: return br.ReadSingle();
            case 7: return br.ReadBoolean();
            case 8: return ReadString(br);
            case 9:
            {
                uint elemType = br.ReadUInt32();
                ulong count = br.ReadUInt64();

                if (elemType == 8 && skipStringPayload)
                {
                    // 只需要数组长度（例如 tokenizer.ggml.tokens），跳过所有字符串内容
                    for (ulong i = 0; i < count; i++)
                    {
                        ulong len = br.ReadUInt64();
                        if (len > int.MaxValue) throw new InvalidDataException("GGUF 字符串长度异常");
                        br.BaseStream.Seek((long)len, SeekOrigin.Current);
                    }
                    return (ulong)count;
                }

                var list = new List<object?>();
                for (ulong i = 0; i < count; i++)
                    list.Add(ReadValue(br, elemType, skipStringPayload));
                return list;
            }
            case 10: return br.ReadUInt64();
            case 11: return br.ReadInt64();
            case 12: return br.ReadDouble();
            default: throw new InvalidDataException($"未知的 GGUF 值类型 {type}");
        }
    }
}
