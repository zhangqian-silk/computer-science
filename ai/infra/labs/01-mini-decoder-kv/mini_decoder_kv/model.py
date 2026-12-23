"""最简经典 Decoder-only Transformer（基础版）与显式 KV Cache。

==============================================================================
一、阅读本文件前只需记住这 8 个维度字母（符号表）
==============================================================================
  B       : batch_size，一次并行处理几句话（例：推理单条请求时 B = 1）
  T       : 当前这一次 forward 输入的序列长度（Prefill 时 T = 提示词长度；Decode 时 T = 1）
  S_past  : 已经放进 KV Cache 里的历史 token 数（Prefill 时 S_past = 0）
  S_total : 拼接后的总历史长度，S_total = S_past + T
  d       : d_model，每个字用多少个浮点数表示（隐藏层宽度，例：d = 128）
  H       : n_heads，多头注意力的头数（例：H = 4）
  D       : head_dim，单个头的向量维度，满足 d = H * D（例：D = 128 / 4 = 32）
  V       : vocab_size，词表大小（候选集合有多大；本 Lab 按 UTF-8 单字节编码，V = 256，天然覆盖全部 Unicode）
            ※ 注意区分两个“维度”：
              - V（词表大小，本 Lab = 256）：候选 token 总数，决定入口 tok_emb 有几行、出口 logits 给多少个候选打分
              - d（隐藏维度，本 Lab = 128）：单个字在网络内部用多少个浮点数表示，决定中间张量 x 的最后一维

==============================================================================
二、整体前向传播数据流（刻意外置了 RoPE / GQA / SwiGLU / RMSNorm，保留最纯骨架）
    全程在网络中传递的都是张量（torch.Tensor），只是形状（shape）和含义在逐阶段变化：
==============================================================================
  input_ids: [B, T]  （2 维整数张量，字节 ID 0~255；例："hi!" -> [[104, 105, 33]]）
       │
       ├──► tok_emb(字节查表) + pos_emb(位置查表)
       │    ──►  x: [B, T, d]  （3 维浮点张量，称“隐藏状态”：每个字展开成 d 维特征向量）
       │
       ▼  重复 N 层 DecoderBlock（每层反复改写特征，但张量 x 的形状始终保持 [B, T, d]）
  ┌─────────────────────────────────────────────────────────────────────┐
  │  x = x + CausalSelfAttention( LayerNorm(x), past_kv )   # 词间通信   │
  │  x = x + FeedForward( LayerNorm(x) )                    # 单字加工   │
  └─────────────────────────────────────────────────────────────────────┘
       │
       ▼
  LayerNorm(x) -> lm_head(线性映射 d -> V)
       │    ──►  logits: [B, T, V]  （3 维浮点张量，未归一化打分；最后一维必等于词表大小 V，
       │                             本 Lab 为 V = 256；若换成词表 128k 的大模型这里就是 128k）
       │
       └──► 取最后一个位置 logits[:, -1, :]（形状 [B, V]），分最高（argmax）的索引即预测的下一个字节
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# 单层缓存类型：(K_cache, V_cache)，两个张量的形状都是 [B, H, S_past, D]
LayerKV = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256      # 词表大小：UTF-8 单字节 0~255，共 256 行
    d_model: int = 128         # 每个字的特征维度 d
    n_layers: int = 4          # Transformer 层数 L
    n_heads: int = 4           # 注意力头数 H（基础版采用标准 MHA：每头独享 1 份 Q/K/V）
    d_ff: int = 512            # 前馈网络中间层宽度（经典取 4 * d_model）
    max_seq_len: int = 1024    # 位置查表最大长度（超出则无法查 pos_emb）

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")

    @property
    def head_dim(self) -> int:
        # 多头注意力把 d 维切分给 H 个头并行算，因此单头维度 D = d / H
        return self.d_model // self.n_heads

    def theoretical_kv_bytes(self, batch_size: int, seq_len: int, dtype: torch.dtype) -> int:
        """KV Cache 理论占用字节数公式（标准 MHA）：

            M_KV = 2 * L * B * S * H * D * b

        各项含义：
          - 2 : 同时存 K 和 V 两份张量
          - L : 模型层数（每层各自维护一份历史缓存）
          - B : 批次大小（同时服务多少条序列）
          - S : 已缓存的序列长度
          - H : KV 头数（标准 MHA 中等于 n_heads；后续升级 GQA 时会缩减为 n_kv_heads）
          - D : 单头维度 head_dim（注意 H * D = d_model）
          - b : 单个浮点元素占多少字节（FP32=4, FP16/BF16=2, INT8/FP8=1）

        示例：L=1, B=1, S=3, H=2, D=4, FP32(b=4) -> 2 * 1 * 1 * 3 * 2 * 4 * 4 = 192 bytes。
        """
        element_size = torch.empty((), dtype=dtype).element_size()
        return 2 * self.n_layers * batch_size * seq_len * self.n_heads * self.head_dim * element_size


class KVCache:
    """只追加（Append-only）的历史状态缓存。

    每层保存一对 (K, V)，形状均为 [B, H, S_past, D]。
    每来 1 个新字，就在长度维 dim=2 末尾拼上新的 1 格：

        历史缓存 [B, H, 3, D]  +  新字 [B, H, 1, D]  ──►  更新后缓存 [B, H, 4, D]
    """

    def __init__(self, layers: list[LayerKV]) -> None:
        self.layers = layers

    @property
    def seq_len(self) -> int:
        """当前缓存里已经存了多少个历史 token（即 S_past）。"""
        return 0 if not self.layers else self.layers[0][0].shape[2]

    def actual_bytes(self) -> int:
        """统计所有层 K、V 张量实际占用的字节总数，用于和理论公式对账。"""
        return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in self.layers)


class CausalSelfAttention(nn.Module):
    """标准多头因果自注意力（Multi-Head Causal Self-Attention, MHA）。

    核心公式（Scaled Dot-Product Attention）：

        Attention(Q, K, V) = softmax( (Q @ K^T) / sqrt(D) + Mask ) @ V

    工程直觉（类似内存检索 + 加权汇总）：
      - Q (Query，查询)  : “我现在这个字，想从前面找什么信息？”
      - K (Key，索引键)  : “历史上的每个字，分别贴着什么检索标签？”
      - V (Value，内容值): “如果匹配上了，这个历史字要贡献出什么具体内容？”
      - Q @ K^T          : 把当前查询和所有历史标签两两算点积，得到“相关性分数”
      - / sqrt(D)        : 维度 D 越大，点积方差越大；除以 sqrt(D) 防止分数极端化导致 Softmax 梯度消失
      - + Mask           : 把“未来位置”的分数置为 -inf，保证 exp(-inf) = 0，不能偷看后面的字
      - softmax(...) @ V : 把分数归一化成和为 1 的概率权重，再对历史内容 V 做加权平均
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.scale = cfg.head_dim**-0.5  # 即 1 / sqrt(D)

        # 四个可学习的线性变换矩阵（不含偏置），形状都是 [d, d]：
        # 实际上一次算出所有 H 个头的 Q/K/V，再在 _split_heads 里按头切分
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """把最后一个维度 d 拆成 (H, D)，再把 H 维换到前面，方便按头并行做矩阵乘。

        形状演示（假设 B=1, T=3, d=8, H=2, D=4）：
          1. 输入 x          : [1, 3, 8]        （3 个字，每字 8 维）
          2. .view(1,3,2,4)  : [1, 3, 2, 4]     （把每字的 8 维拆成 2 个 4 维小向量）
          3. .transpose(1,2) : [1, 2, 3, 4]     （变成 2 个独立的头，每头都有完整的 [3, 4] 矩阵）
        """
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: LayerKV | None = None,
    ) -> tuple[torch.Tensor, LayerKV]:
        """执行单层多头注意力，并返回 (本层输出, 更新后的 (K, V) 缓存)。"""
        bsz, seq_len, _ = x.shape

        # 第 1 步：只对“本次新输入的 T 个字”算 Q、K、V
        #   - Prefill 阶段：T = 提示词长度（整段并行算，矩阵乘矩阵 GEMM）
        #   - Decode  阶段：T = 1（只算刚吐出的 1 个新字，矩阵乘向量 GEMV）
        q = self._split_heads(self.w_q(x))  # [B, H, T, D]
        k = self._split_heads(self.w_k(x))  # [B, H, T, D]
        v = self._split_heads(self.w_v(x))  # [B, H, T, D]

        # 第 2 步：KV Cache 追加（为什么历史 K、V 不用重算？）
        # 因为因果掩码保证了历史位置 0..S_past-1 永远看不到后续新字，
        # 所以它们的 K、V 一旦算出就终身不变，直接拼在前面复用即可。
        past_len = 0 if past_kv is None else past_kv[0].shape[2]
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)  # [B, H, S_past + T, D]
            v = torch.cat([past_kv[1], v], dim=2)  # [B, H, S_past + T, D]
        next_kv = (k, v)

        # 第 3 步：计算缩放点积分数 scores = (Q @ K^T) / sqrt(D)
        #   [B, H, T, D] @ [B, H, D, S_total] -> [B, H, T, S_total]
        #   含义：第 i 个新字（行）对第 j 个历史字（列）的注意力原始打分
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # 第 4 步：上三角因果掩码（Causal Mask）
        #   - 当 T == 1（单步 Decode）时：当前新字位于最末尾 S_past，所有历史 0..S_past 都在它之前，
        #     全部合法可见，因此无需构造掩码！
        #   - 当 T > 1（Prefill 或分块 Prefill）时：把 k_pos > q_pos（未来位置）填成 -inf。
        #
        #   图解 A（普通 Prefill：S_past=0, T=3，处理 "h", "i", "!"）：
        #     q_pos = [0, 1, 2]^T，k_pos = [0, 1, 2]
        #     掩码后（0 表示保留原分，-∞ 表示遮蔽）：
        #                k=0('h')  k=1('i')  k=2('!')
        #       q=0('h') [   ok      -∞        -∞    ]   <- 'h' 只能看自己
        #       q=1('i') [   ok      ok        -∞    ]   <- 'i' 能看 'h','i'
        #       q=2('!') [   ok      ok        ok    ]   <- '!' 能看全部 3 个字
        #
        #   图解 B（分块 Prefill：S_past=2, T=2，已有 2 个历史字，又新喂 2 个字）：
        #     q_pos = [2, 3]^T，k_pos = [0, 1, 2, 3]
        #                k=0   k=1   k=2   k=3
        #       q=2      [ ok   ok    ok    -∞ ]
        #       q=3      [ ok   ok    ok    ok ]
        if seq_len > 1:
            total_len = k.shape[2]
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device)[:, None]  # [T, 1]
            k_pos = torch.arange(total_len, device=x.device)[None, :]                     # [1, S_total]
            # 利用广播生成 [T, S_total] 布尔矩阵：True 表示“未来位置，禁止偷看”
            scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))

        # 第 5 步：按行做 Softmax，把原始分数转为和为 1 的权重：
        #   softmax(z_j) = exp(z_j) / sum_m exp(z_m)
        #   由于 exp(-inf) = 0，所有被遮蔽的未来位置权重严格等于 0.0
        weights = F.softmax(scores, dim=-1)  # [B, H, T, S_total]

        # 按权重对历史内容 V 加权求和：
        #   [B, H, T, S_total] @ [B, H, S_total, D] -> [B, H, T, D]
        out = torch.matmul(weights, v)

        # 第 6 步：合并多头（_split_heads 的逆操作），再过 W_O 融合各头信息：
        #   [B, H, T, D] --transpose(1,2)--> [B, T, H, D] --view--> [B, T, d]
        #   （transpose 后内存布局不再连续，view 前需调 .contiguous() 整理内存）
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.w_o(out), next_kv


class FeedForward(nn.Module):
    """经典两层前馈网络（Position-wise FFN）。

    公式：
        FFN(x) = GELU(x @ W_1 + b_1) @ W_2 + b_2

    工程直觉：
      - Attention 负责“横向社交”（让不同位置的字互相交换信息）；
      - FFN 负责“纵向消化”（对每个字自己的 d 维向量独立做非线性加工，字与字互不通信）：
          1. fc1 把维度从 d 放大到 4d（例：128 -> 512），在高维空间展开特征；
          2. GELU 做平滑非线性激活（类似柔和版 ReLU，过滤掉负向噪声，保留有效特征）；
          3. fc2 再把维度压回 d（512 -> 128），与残差主干维度对齐。
      - 注意：在大模型中，FFN 通常承载了单层约 2/3 到 4/5 的参数量。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class DecoderBlock(nn.Module):
    """单层 Transformer Decoder 块（Pre-LayerNorm 风格）。

    公式：
        x_1 = x   + Attention( LayerNorm(x) )
        x_2 = x_1 + FFN( LayerNorm(x_1) )

    为什么每一步都要“LayerNorm + 残差相加（x = x + ...）”？
      1. LayerNorm：对每个字自己的 d 个数做标准化：
             y = (x - mean(x)) / sqrt(var(x) + eps) * gamma + beta
         防止深层网络连乘几十层后，数值爆炸（NaN）或缩小到 0。
      2. 残差直通（x + sublayer(x)）：
         让每一层只学习“在原有表示上的增量修正”，同时在反向传播时为梯度保留一条无损直通高速路。
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: LayerKV | None = None,
    ) -> tuple[torch.Tensor, LayerKV]:
        attn_out, next_kv = self.attn(self.attn_norm(x), past_kv=past_kv)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, next_kv


class MiniDecoderLM(nn.Module):
    """完整最小自回归语言模型：输入字节 ID 序列，预测每个位置的下一个字节打分。

    首尾两张核心映射表互为镜像（V = vocab_size 为词表大小，本 Lab 为 256；d = d_model 为内部特征维度）：
      - 入口 tok_emb : 整数 ID (0 ~ V-1) ──查表──► d 维特征向量（[B, T] -> [B, T, d]）
      - 入口 pos_emb : 位置序号 (0 ~ max-1) ─查表─► d 维位置向量（与字向量相加，赋予模型顺序感）
      - 出口 lm_head : 最终 d 维特征向量 ──线性映射──► V 维词表打分 logits（[B, T, d] -> [B, T, V]，谁分高预测谁）
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)   # [V, d] 可学习字向量表（本 Lab: [256, d]）
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)  # [max_seq_len, d] 可学习位置向量表
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # 权重 [V, d]：把 d 维隐藏状态映射为 V 个候选打分

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        # 经典 GPT-2 初始化：权重服从均值 0、标准差 0.02 的正态分布，偏置清零。
        # 在随机初始化状态下，模型对 256 个字节的预测几乎均匀（各约 1/256），
        # 因此训练第 1 步的交叉熵损失理论上约等于 -ln(1/256) = ln(256) ≈ 5.545。
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kv: KVCache | None = None,
        use_cache: bool = False,
        pos_offset: int | None = None,
    ) -> tuple[torch.Tensor, KVCache | None]:
        """前向传播。

        Args:
            input_ids : [B, T] 2 维整数张量，每个元素是 0 ~ V-1 的词表 ID（本 Lab 为 0~255 字节 ID）。
            past_kv   : 可选的历史 KV Cache（Prefill 时传 None，Decode 时传入上一步返回的 cache）。
            use_cache : 是否返回更新后的 KVCache（训练时传 False 省显存，增量推理时传 True）。
            pos_offset: 仅用于反面测试（演示漏传位置偏移的后果）；正常调用留 None 即可，
                        会自动取 past_kv.seq_len 作为起始位置。

        Returns:
            logits : [B, T, V] 3 维浮点张量（最后一维必等于词表大小 V，本 Lab 为 256）；
                     logits[b, t, v] 表示“第 b 句话读到第 t 个字时，预测下一个字是词表第 v 项的原始打分”。
            cache  : 若 use_cache=True，返回包含全部 S_past + T 个位置的最新 KVCache；否则为 None。
        """
        _, seq_len = input_ids.shape
        start_pos = (0 if past_kv is None else past_kv.seq_len) if pos_offset is None else pos_offset
        if start_pos + seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {start_pos + seq_len} exceeds max_seq_len ({self.cfg.max_seq_len})")

        # 构造本次输入对应的绝对位置索引：
        #   - Prefill 输入 "hi!" (T=3, start_pos=0) -> positions = [0, 1, 2]
        #   - Decode  第 1 步    (T=1, start_pos=3) -> positions = [3]  （绝不能误查位置 0！）
        positions = torch.arange(start_pos, start_pos + seq_len, device=input_ids.device)

        # 构造初始隐藏状态张量 x: [B, T, d]（3 维浮点张量）
        #   - tok_emb(input_ids): [B, T, d]
        #   - pos_emb(positions)[None, :, :]: [1, T, d] -> 广播加到 batch 中每一句话的对应位置上
        x = self.tok_emb(input_ids) + self.pos_emb(positions)[None, :, :]

        # 依次流过 L 层 DecoderBlock（张量 x 形状始终保持 [B, T, d]）
        next_layers: list[LayerKV] = []
        for idx, block in enumerate(self.blocks):
            layer_past = None if past_kv is None else past_kv.layers[idx]
            x, layer_next = block(x, past_kv=layer_past)
            if use_cache:
                next_layers.append(layer_next)

        # 最终归一化 + 线性投影到词表打分张量 logits: [B, T, V]（本 Lab V = 256）
        logits = self.lm_head(self.final_norm(x))
        return logits, (KVCache(next_layers) if use_cache else None)

    @torch.no_grad()
    def generate_without_cache(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        return_step_logits: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """【对照基准】无缓存贪心生成：每步都把整段前缀重新送进网络从头算一遍。

        假设提示词长 3 ("hi!")，连续生成 3 个新字，每次 forward 的输入长度变化：
          Step 1: 输入长度 3  -> 吐出 y0（实际只用了最后 1 格输出）
          Step 2: 输入长度 4  -> 吐出 y1（前 3 格全白重算！）
          Step 3: 输入长度 5  -> 吐出 y2（前 4 格全白重算！）
        总计算量随生成长度 T 呈 O(T^2) 二次增长。
        """
        tokens = prompt_ids.clone()
        step_logits: list[torch.Tensor] = []

        for _ in range(max_new_tokens):
            logits, _ = self.forward(tokens, past_kv=None, use_cache=False)
            last_logits = logits[:, -1, :]  # 只取最末尾位置对下一个字的词表打分 [B, V]（本 Lab V=256）
            if return_step_logits:
                step_logits.append(last_logits.detach().clone())
            next_token = last_logits.argmax(dim=-1, keepdim=True)  # 贪心取分数最高者 [B, 1]
            tokens = torch.cat([tokens, next_token], dim=1)

        return tokens, step_logits

    @torch.no_grad()
    def generate_with_cache(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        return_step_logits: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], KVCache | None]:
        """【核心优化】带 KV Cache 贪心生成：Prefill 填满缓存 + Decode 每步只喂 1 个新字。

        同样假设提示词长 3 ("hi!")，连续生成 3 个新字，每次 forward 的输入长度变化：
          Step 1 (Prefill): 输入长度 3 -> 写入 3 格缓存，吐出 y0
          Step 2 (Decode) : 输入长度 1 -> 复用前 3 格并追加第 4 格，吐出 y1
          Step 3 (Decode) : 输入长度 1 -> 复用前 4 格并追加第 5 格，吐出 y2
        总计算量降为近似 O(T) 线性增长，且数学上与无缓存路径完全等价。
        """
        tokens = prompt_ids.clone()
        step_logits: list[torch.Tensor] = []

        if max_new_tokens <= 0:
            return tokens, step_logits, None

        # 阶段 1 · Prefill：一次性并行处理整段提示词，建立初始 KV Cache
        logits, cache = self.forward(prompt_ids, past_kv=None, use_cache=True)
        last_logits = logits[:, -1, :]
        if return_step_logits:
            step_logits.append(last_logits.detach().clone())
        next_token = last_logits.argmax(dim=-1, keepdim=True)
        tokens = torch.cat([tokens, next_token], dim=1)

        # 阶段 2 · Decode：后续每步只送入刚刚生成的 1 个新字，增量追加缓存
        for _ in range(max_new_tokens - 1):
            logits, cache = self.forward(next_token, past_kv=cache, use_cache=True)
            last_logits = logits[:, -1, :]
            if return_step_logits:
                step_logits.append(last_logits.detach().clone())
            next_token = last_logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, next_token], dim=1)

        return tokens, step_logits, cache


def select_device(requested: str = "auto") -> torch.device:
    """自动按优先级选择计算设备：NVIDIA CUDA > Apple Silicon MPS > CPU。"""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """等待 GPU/MPS 异步队列里的算子全部真正执行完，避免计时只量到“任务入队时间”。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
