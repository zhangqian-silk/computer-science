# 编译与链接学习路线

高级语言代码从文本文件变成正在运行的程序，并不是单个「编译」动作完成的，而是由编译器、汇编器、链接器、装载器、操作系统、语言运行时和 CPU 共同完成的一条链路。

本文是编译、链接与运行机制的总览页，用来建立学习路径。具体阶段拆分到 `compiler/` 子目录中展开。

---

## 总览图

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 880 304" role="img" aria-labelledby="cp-overview-t cp-overview-d">
			<title id="cp-overview-t">从源代码到进程装载的完整编译与链接流水线</title>
			<desc id="cp-overview-d">上行展示编译期前中端：源代码经预处理、前端分析、IR 生成与优化；右端折返下行进入后端代码生成、汇编目标文件、链接器合成可执行文件，最后由操作系统装载到内存运行。</desc>
			<defs>
				<marker id="cp-overview-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cp-overview-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cp-overview-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cp-overview-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="cp-overview-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="zone-subtle" x="16" y="16" width="848" height="122" rx="10"/>
			<text class="t-kicker t-ctx" x="28" y="34">COMPILE TIME · 前端解析与中端优化</text>
			<rect class="zone-subtle" x="16" y="156" width="528" height="124" rx="10"/>
			<text class="t-kicker t-exec" x="28" y="174">BACKEND &amp; LINK TIME · 目标代码与符号链接</text>
			<rect class="zone-subtle" x="560" y="156" width="304" height="124" rx="10"/>
			<text class="t-kicker t-ok" x="572" y="174">LOAD &amp; RUN TIME · 装载运行</text>
			<rect class="r-user" x="28" y="48" width="136" height="72" rx="8"/>
			<text class="t-b t-ink" x="96" y="74" text-anchor="middle">源代码</text>
			<text class="t-xs t-user" x="96" y="96" text-anchor="middle">C / Go / Java / Py</text>
			<path class="ln" d="M164 84L192 84" marker-end="url(#cp-overview-ah-m)"/>
			<rect class="r-ctx" x="196" y="48" width="132" height="72" rx="8"/>
			<text class="t-b t-ink" x="262" y="74" text-anchor="middle">预处理</text>
			<text class="t-xs t-ctx" x="262" y="96" text-anchor="middle">宏展开 / 头文件</text>
			<path class="ln" d="M328 84L356 84" marker-end="url(#cp-overview-ah-m)"/>
			<rect class="r-ctx" x="360" y="48" width="144" height="72" rx="8"/>
			<text class="t-b t-ink" x="432" y="74" text-anchor="middle">编译器前端</text>
			<text class="t-xs t-ctx" x="432" y="96" text-anchor="middle">词法 / 语法 / 语义</text>
			<path class="ln-model" d="M504 84L532 84" marker-end="url(#cp-overview-ah-model)"/>
			<rect class="r-model" x="536" y="48" width="136" height="72" rx="8"/>
			<text class="t-b t-ink" x="604" y="74" text-anchor="middle">中间表示</text>
			<text class="t-xs t-model" x="604" y="96" text-anchor="middle">IR / SSA / 字节码</text>
			<path class="ln-model" d="M672 84L700 84" marker-end="url(#cp-overview-ah-model)"/>
			<rect class="r-model" x="704" y="48" width="144" height="72" rx="8"/>
			<text class="t-b t-ink" x="776" y="74" text-anchor="middle">中端优化</text>
			<text class="t-xs t-model" x="776" y="96" text-anchor="middle">常量折叠 / 内联 / DCE</text>
			<path class="ln-exec" d="M776 120L776 146Q776 148 770 148L102 148Q96 148 96 154L96 184" marker-end="url(#cp-overview-ah-exec)"/>
			<rect class="r-exec" x="28" y="188" width="148" height="72" rx="8"/>
			<text class="t-b t-ink" x="102" y="214" text-anchor="middle">编译器后端</text>
			<text class="t-xs t-exec" x="102" y="236" text-anchor="middle">指令选择 / 寄存器分配</text>
			<path class="ln" d="M176 224L204 224" marker-end="url(#cp-overview-ah-m)"/>
			<rect class="r-exec" x="208" y="188" width="140" height="72" rx="8"/>
			<text class="t-b t-ink" x="278" y="214" text-anchor="middle">汇编 / 目标代码</text>
			<text class="t-xs t-exec" x="278" y="236" text-anchor="middle">.s / .o 目标文件</text>
			<path class="ln" d="M348 224L376 224" marker-end="url(#cp-overview-ah-m)"/>
			<rect class="r-obs" x="380" y="188" width="148" height="72" rx="8"/>
			<text class="t-b t-ink" x="454" y="214" text-anchor="middle">链接</text>
			<text class="t-xs t-obs" x="454" y="236" text-anchor="middle">符号解析 / 重定位 / 合并</text>
			<path class="ln-ok" d="M528 224L572 224" marker-end="url(#cp-overview-ah-ok)"/>
			<rect class="r-ok" x="576" y="188" width="124" height="72" rx="8"/>
			<text class="t-b t-ink" x="638" y="214" text-anchor="middle">可执行产物</text>
			<text class="t-xs t-ok" x="638" y="236" text-anchor="middle">ELF / 字节码</text>
			<path class="ln-ok" d="M700 224L724 224" marker-end="url(#cp-overview-ah-ok)"/>
			<rect class="r-ok" x="728" y="188" width="124" height="72" rx="8"/>
			<text class="t-b t-ink" x="790" y="214" text-anchor="middle">装载与运行</text>
			<text class="t-xs t-ok" x="790" y="236" text-anchor="middle">地址空间 / Runtime</text>
		</svg>
	</div>
	<figcaption>编译、链接与装载全链路：上行完成语言无关化与优化，下行完成目标平台代码生成、符号链接与进程装载。</figcaption>
</figure>

这条链路可以分成三层：

| 层次 | 主要问题 | 典型产物 |
|------|----------|----------|
| 编译期 | 源代码是否合法，如何翻译为更低层表示 | Token、AST、IR、汇编、目标文件 |
| 链接与装载期 | 多个模块和库如何组合成可运行程序 | 可执行文件、共享库、进程地址空间 |
| 运行期 | 程序如何被执行、优化和管理 | 机器码执行、JIT、GC、调度器 |

---

## 学习顺序

建议按下面顺序阅读：

1. [`classic-pipeline.md`](./compiler/classic-pipeline.md)：先建立 C/C++ 这类 AOT 语言的经典流水线。
2. [`frontend.md`](./compiler/frontend.md)：细看词法分析、语法分析、语义分析分别负责什么。
3. [`intermediate-and-backend.md`](./compiler/intermediate-and-backend.md)：理解 IR、优化、汇编与机器码生成。
4. [`linking.md`](./compiler/linking.md)：重点掌握符号表、重定位、静态链接、动态链接、PLT/GOT。
5. [`vm-jit-runtime.md`](./compiler/vm-jit-runtime.md)：理解解释器、字节码、虚拟机、JIT 和 GC 的取舍。
6. [`language-runtime-tradeoffs.md`](./compiler/language-runtime-tradeoffs.md)：对比 C/C++、Java、Go、Rust 等语言在编译运行方向上的设计选择。

---

## 一句话主线

如果只抓最核心的逻辑，可以记住这句话：

> 编译器负责把源代码翻译成目标代码，链接器负责把分散的目标代码和库补齐成完整程序，装载器和运行时负责把这个程序放进进程地址空间并真正执行起来。

这也是为什么学习编译和链接时，不能只看「语法怎么变成机器码」，还必须继续追到：

- 函数和变量的地址何时确定。
- 多个源文件如何互相调用。
- 标准库和动态库如何被找到。
- `main` 之前为什么还有启动代码和动态链接器。
- VM/JIT 语言为什么能先发字节码，再在运行时生成机器码。

---

## 和其他文档的关系

- 进程被装载后如何进入 `main`，参考 [`os/process_startup_to_main.md`](./os/process_startup_to_main.md)。
- 可执行文件中的段如何映射到进程内存，参考 [`os/memory_layout.md`](./os/memory_layout.md)。
- Go 编译器源码级流程，参考 [`language/golang/others/compile.md`](../language/golang/others/compile.md)。

