# 编译器前端

编译器前端主要负责理解源代码。它不急着生成最终机器码，而是先把源代码从字符流转换为结构化的语法和语义表示。

典型流程如下：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 220" role="img" aria-labelledby="fe-pipe-t fe-pipe-d">
			<title id="fe-pipe-t">编译器前端五阶段与中间数据形态演变</title>
			<desc id="fe-pipe-d">源码字符流依次经词法分析切分为 Token 序列、经语法分析组织为 AST 语法树、经语义分析补全符号表与类型约束，最终降级输出前端 IR。</desc>
			<defs>
				<marker id="fe-pipe-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fe-pipe-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fe-pipe-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fe-pipe-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="r-user" x="16" y="28" width="136" height="156" rx="8"/>
			<text class="t-kicker t-user" x="84" y="48" text-anchor="middle">INPUT</text>
			<text class="t-b t-ink" x="84" y="70" text-anchor="middle">字符流</text>
			<rect class="tok" x="28" y="92" width="112" height="32" rx="4"/>
			<text class="t-xs t-mono t-ink" x="84" y="112" text-anchor="middle">a = x + 1;</text>
			<text class="t-xs t-m" x="84" y="156" text-anchor="middle">无结构纯文本</text>
			<path class="ln" d="M152 106L180 106" marker-end="url(#fe-pipe-ah-m)"/>
			<rect class="r-ctx" x="184" y="28" width="152" height="156" rx="8"/>
			<text class="t-kicker t-ctx" x="260" y="48" text-anchor="middle">LEXER</text>
			<text class="t-b t-ink" x="260" y="70" text-anchor="middle">词法分析</text>
			<rect class="tok-hi" x="196" y="92" width="28" height="24" rx="4"/>
			<text class="t-xs t-mono t-ctx" x="210" y="108" text-anchor="middle">a</text>
			<rect class="tok" x="228" y="92" width="20" height="24" rx="4"/>
			<text class="t-xs t-mono t-m" x="238" y="108" text-anchor="middle">=</text>
			<rect class="tok-hi" x="252" y="92" width="26" height="24" rx="4"/>
			<text class="t-xs t-mono t-ctx" x="265" y="108" text-anchor="middle">x</text>
			<rect class="tok" x="282" y="92" width="20" height="24" rx="4"/>
			<text class="t-xs t-mono t-m" x="292" y="108" text-anchor="middle">+</text>
			<rect class="tok-hi" x="306" y="92" width="20" height="24" rx="4"/>
			<text class="t-xs t-mono t-ctx" x="316" y="108" text-anchor="middle">1</text>
			<text class="t-xs t-m" x="260" y="156" text-anchor="middle">输出 Token 序列</text>
			<path class="ln" d="M336 106L364 106" marker-end="url(#fe-pipe-ah-m)"/>
			<rect class="r-obs" x="368" y="28" width="144" height="156" rx="8"/>
			<text class="t-kicker t-obs" x="440" y="48" text-anchor="middle">PARSER</text>
			<text class="t-b t-ink" x="440" y="70" text-anchor="middle">语法分析</text>
			<line class="ln-obs" x1="440" y1="98" x2="412" y2="122"/>
			<line class="ln-obs" x1="440" y1="98" x2="468" y2="122"/>
			<line class="ln-obs" x1="468" y1="122" x2="452" y2="144"/>
			<line class="ln-obs" x1="468" y1="122" x2="484" y2="144"/>
			<circle class="card" cx="440" cy="96" r="10"/><text class="t-xs t-mono" x="440" y="100" text-anchor="middle">=</text>
			<circle class="card" cx="412" cy="122" r="9"/><text class="t-xs t-mono" x="412" y="126" text-anchor="middle">a</text>
			<circle class="card" cx="468" cy="122" r="9"/><text class="t-xs t-mono" x="468" y="126" text-anchor="middle">+</text>
			<circle class="card" cx="452" cy="144" r="8"/><text class="t-xs t-mono" x="452" y="148" text-anchor="middle">x</text>
			<circle class="card" cx="484" cy="144" r="8"/><text class="t-xs t-mono" x="484" y="148" text-anchor="middle">1</text>
			<text class="t-xs t-m" x="440" y="172" text-anchor="middle">构建 AST 语法树</text>
			<path class="ln" d="M512 106L540 106" marker-end="url(#fe-pipe-ah-m)"/>
			<rect class="r-exec" x="544" y="28" width="152" height="156" rx="8"/>
			<text class="t-kicker t-exec" x="620" y="48" text-anchor="middle">SEMANTIC</text>
			<text class="t-b t-ink" x="620" y="70" text-anchor="middle">语义分析</text>
			<rect class="tok" x="558" y="88" width="124" height="24" rx="4"/>
			<text class="t-xs t-mono t-ink" x="620" y="104" text-anchor="middle">a: int · x: int</text>
			<rect class="tok-ok" x="558" y="118" width="124" height="24" rx="4"/>
			<text class="t-xs t-ok" x="620" y="134" text-anchor="middle">类型与作用域 ✓</text>
			<text class="t-xs t-m" x="620" y="166" text-anchor="middle">符号表 / 类型检查</text>
			<path class="ln-model" d="M696 106L724 106" marker-end="url(#fe-pipe-ah-model)"/>
			<rect class="r-model" x="728" y="28" width="136" height="156" rx="8"/>
			<text class="t-kicker t-model" x="796" y="48" text-anchor="middle">OUTPUT</text>
			<text class="t-b t-ink" x="796" y="70" text-anchor="middle">前端 IR</text>
			<rect class="tok-model" x="740" y="92" width="112" height="44" rx="4"/>
			<text class="t-xs t-mono t-model" x="796" y="110" text-anchor="middle">t1 = add x, 1</text>
			<text class="t-xs t-mono t-model" x="796" y="128" text-anchor="middle">store t1 → a</text>
			<text class="t-xs t-m" x="796" y="164" text-anchor="middle">移交中端优化</text>
		</svg>
	</div>
	<figcaption>编译器前端的实质是表示形态逐级结构化：字符流 → Token 序列 → 抽象语法树（AST）→ 带类型约束的前端 IR。</figcaption>
</figure>

---

## 词法分析

词法分析（Lexical Analysis）负责把连续字符切分成 token。它关心的是「这段字符能不能组成一个合法词」，而不是整句代码有没有意义。

例如：

```c
int age = 25;
```

可以切分为：

| Token 类型 | 值 |
|------------|----|
| 关键字 | `int` |
| 标识符 | `age` |
| 操作符 | `=` |
| 整数字面量 | `25` |
| 分隔符 | `;` |

空格、换行、注释通常会在词法阶段被过滤掉，除非语言语义需要保留它们。

### 词法分析的边界

词法分析器通常是「局部」的，它不负责判断完整程序逻辑。

例如：

```c
inr age = 25;
```

`inr` 很可能会被切成一个合法标识符，而不是立刻报「类型写错」。只有到了语法分析或语义分析阶段，编译器才会发现这里本应出现类型名或声明结构。

相反，如果出现非法字符，例如当前语言不支持的字符组合，词法分析阶段就可能直接报错。

---

## 有限状态机

词法分析器常用有限状态机（Finite State Machine, FSM）实现。它会不断读取字符，并根据当前状态和新字符决定下一步。

以一个简化 C 风格词法分析器为例：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 356" role="img" aria-labelledby="fe-fsm-t fe-fsm-d">
			<title id="fe-fsm-t">词法分析器的有限状态机（FSM）转移图</title>
			<desc id="fe-fsm-d">从 Start 初始状态按首字符分流至 Identifier、Number、Operator 与 String 四个状态，其中标识符、数字与字符串通过自环持续吞入字符，遇到分隔或闭合字符后转入各自 Emit 终态输出 Token。</desc>
			<defs>
				<marker id="fe-fsm-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fe-fsm-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fe-fsm-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fe-fsm-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="fe-fsm-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<circle class="f-mut" cx="32" cy="178" r="6"/>
			<path class="ln" d="M38 178L70 178" marker-end="url(#fe-fsm-ah-m)"/>
			<circle class="r-user" cx="114" cy="178" r="40"/>
			<text class="t-b t-ink" x="114" y="175" text-anchor="middle">Start</text>
			<text class="t-xs t-user" x="114" y="193" text-anchor="middle">初始态</text>
			<!-- 4 branches from Start -->
			<path class="ln-ctx" d="M148 154C204 100 228 60 318 60" marker-end="url(#fe-fsm-ah-ctx)"/>
			<rect class="lbl-bg" x="180" y="64" width="96" height="18" rx="3"/>
			<text class="t-xs t-sb t-ctx" x="228" y="77" text-anchor="middle">字母或 _</text>
			<path class="ln-model" d="M153 168C214 148 242 138 318 138" marker-end="url(#fe-fsm-ah-model)"/>
			<rect class="lbl-bg" x="198" y="136" width="60" height="18" rx="3"/>
			<text class="t-xs t-sb t-model" x="228" y="149" text-anchor="middle">数字 0-9</text>
			<path class="ln-exec" d="M153 188C214 208 242 218 318 218" marker-end="url(#fe-fsm-ah-exec)"/>
			<rect class="lbl-bg" x="176" y="206" width="108" height="18" rx="3"/>
			<text class="t-xs t-sb t-exec" x="230" y="219" text-anchor="middle">+ - * = &lt; &gt;</text>
			<path class="ln-ok" d="M148 202C204 256 228 298 318 298" marker-end="url(#fe-fsm-ah-ok)"/>
			<rect class="lbl-bg" x="192" y="268" width="76" height="18" rx="3"/>
			<text class="t-xs t-sb t-ok" x="230" y="281" text-anchor="middle">双引号 "</text>
			<!-- Middle states + self loops -->
			<rect class="r-ctx" x="322" y="38" width="144" height="44" rx="22"/>
			<text class="t-b t-ink" x="394" y="65" text-anchor="middle">Identifier</text>
			<path class="ln-ctx" d="M366 38C366 10 422 10 422 36" marker-end="url(#fe-fsm-ah-ctx)"/>
			<text class="t-xs t-ctx" x="394" y="14" text-anchor="middle">字母 / 数字 / _</text>
			<rect class="r-model" x="322" y="120" width="144" height="44" rx="22"/>
			<text class="t-b t-ink" x="394" y="147" text-anchor="middle">Number</text>
			<path class="ln-model" d="M366 120C366 96 422 96 422 118" marker-end="url(#fe-fsm-ah-model)"/>
			<text class="t-xs t-model" x="394" y="92" text-anchor="middle">数字 0-9</text>
			<rect class="r-exec" x="322" y="196" width="144" height="44" rx="22"/>
			<text class="t-b t-ink" x="394" y="223" text-anchor="middle">Operator</text>
			<rect class="r-ok" x="322" y="276" width="144" height="44" rx="22"/>
			<text class="t-b t-ink" x="394" y="303" text-anchor="middle">String</text>
			<path class="ln-ok" d="M366 320C366 346 422 346 422 322" marker-end="url(#fe-fsm-ah-ok)"/>
			<text class="t-xs t-ok" x="394" y="350" text-anchor="middle">普通字符（非 "）</text>
			<!-- Transitions to Emit states -->
			<path class="ln" d="M466 60L620 60" marker-end="url(#fe-fsm-ah-m)"/>
			<text class="t-xs t-m" x="543" y="52" text-anchor="middle">其他字符</text>
			<path class="ln" d="M466 138L620 138" marker-end="url(#fe-fsm-ah-m)"/>
			<text class="t-xs t-m" x="543" y="130" text-anchor="middle">其他字符</text>
			<path class="ln" d="M466 218L620 218" marker-end="url(#fe-fsm-ah-m)"/>
			<text class="t-xs t-m" x="543" y="210" text-anchor="middle">完成匹配</text>
			<path class="ln" d="M466 298L620 298" marker-end="url(#fe-fsm-ah-m)"/>
			<text class="t-xs t-m" x="543" y="290" text-anchor="middle">闭合引号 "</text>
			<!-- Emit terminal pills (double border feel) -->
			<rect class="card" x="624" y="38" width="204" height="44" rx="22"/>
			<rect class="r-ctx" x="629" y="43" width="194" height="34" rx="17"/>
			<text class="t-s t-sb t-ctx" x="726" y="65" text-anchor="middle">EmitIdentifier</text>
			<rect class="card" x="624" y="116" width="204" height="44" rx="22"/>
			<rect class="r-model" x="629" y="121" width="194" height="34" rx="17"/>
			<text class="t-s t-sb t-model" x="726" y="143" text-anchor="middle">EmitNumber</text>
			<rect class="card" x="624" y="196" width="204" height="44" rx="22"/>
			<rect class="r-exec" x="629" y="201" width="194" height="34" rx="17"/>
			<text class="t-s t-sb t-exec" x="726" y="223" text-anchor="middle">EmitOperator</text>
			<rect class="card" x="624" y="276" width="204" height="44" rx="22"/>
			<rect class="r-ok" x="629" y="281" width="194" height="34" rx="17"/>
			<text class="t-s t-sb t-ok" x="726" y="303" text-anchor="middle">EmitString</text>
		</svg>
	</div>
	<figcaption>词法扫描有限状态机：按首字符路由到对应状态并借自环吞入连续字符，遇边界字符即触发 Emit 产出 Token。</figcaption>
</figure>

真实编译器会更复杂，但基本思想一致：

- 当前处于什么状态。
- 读到什么字符。
- 是否继续收集。
- 是否输出一个 token。
- 是否回退一个字符给下一轮处理。

### 多字符操作符

词法分析器通常采用最长匹配原则。例如读取到 `=` 时，不能立刻输出 `=`，还要继续看下一个字符是不是 `=`。

```text
=  →  赋值操作符
== →  相等比较操作符
```

类似地，`/` 也需要区分：

- `/`：除法操作符。
- `//`：单行注释。
- `/* ... */`：多行注释。

这类判断说明词法分析虽然看起来只是切词，但仍然需要精确处理语言规则。

---

## 语法分析

语法分析（Syntax Analysis）负责检查 token 序列是否符合语言文法，并构造抽象语法树（AST）。

例如：

```c
int total = 5 * 3 + 1;
```

可以形成类似 AST：

```text
VariableDecl
  Type: int
  Name: total
  Init:
    BinaryExpr(+)
      BinaryExpr(*)
        Literal(5)
        Literal(3)
      Literal(1)
```

AST 的价值在于表达层级关系。`5 * 3 + 1` 不是平铺的四个 token，而是先乘法、后加法的表达式树。

### 语法错误

如果写成：

```c
int total = 5 * 3 + ;
```

词法分析仍然可以切出合法 token，但语法分析无法在 `+` 后面找到合法表达式，因此会报语法错误。

这说明：

- 词法分析解决「词是否合法」。
- 语法分析解决「句子结构是否合法」。

---

## 语义分析

语义分析（Semantic Analysis）负责检查代码在语言规则下是否「有意义」。

常见检查包括：

- 变量是否声明。
- 名字是否在当前作用域可见。
- 类型是否匹配。
- 函数参数数量和类型是否正确。
- 返回值是否符合函数签名。
- `break`、`continue` 是否出现在合法位置。

例如：

```c
int total = "apple" * 3 + 1;
```

语法结构没有问题，但语义上字符串不能直接参与整数乘法，因此会在语义分析时报类型错误。

### 符号表

语义分析离不开符号表。符号表记录了名字和其属性之间的关系，例如：

| 名字 | 类别 | 类型 | 作用域 |
|------|------|------|--------|
| `total` | 变量 | `int` | 当前函数 |
| `printf` | 函数 | `int(const char *, ...)` | 外部声明 |
| `PI` | 宏或常量 | 取决于语言阶段 | 翻译单元 |

当编译器看到 `total + 1` 时，它会先查符号表，确认 `total` 是否存在，以及它是什么类型。

---

## 运行时错误不一定是编译错误

并不是所有错误都能在编译期被拦住。

例如：

```c
int a = 10;
int b = a / 0;
```

从类型角度看，整数除以整数是合法表达式。基础语义分析未必把它作为编译错误处理。真正执行到除法指令时，CPU 或运行时环境才可能触发除零异常。

现代编译器可能通过常量传播、数据流分析等发现明显问题，并给出警告。但这仍然不等于所有运行时错误都能静态消除。

---

## 前端的核心价值

可以把编译器前端理解为三层过滤：

| 阶段 | 关注单位 | 典型问题 |
|------|----------|----------|
| 词法分析 | 字符与 token | 这个字符序列能否组成合法词 |
| 语法分析 | token 与语法树 | 这些词能否组成合法句子 |
| 语义分析 | AST 与语言规则 | 这句话在程序语义上是否成立 |

只有通过这三层检查，后端才有足够稳定的结构信息去生成 IR、优化和机器码。

