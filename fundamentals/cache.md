# Cache

## 缓存架构设计

缓存一般使用内存来进行存储，性能会远优于从硬盘进行读写，所以天然具备高性能和高并发两大优势，一般常用于加速读写和降低存储层负载。

在设计缓存方案时，同样需要从高性能、高并发、高可用三个角度进行衡量，结合业务特性进行设计，并在此基础上额外考虑成本问题。

针对于各项衡量指标，其主要影响因素如下所示：

<table style="width:100%; text-align:center;">
    <tr>
        <th></th>
        <th>衡量指标</th>
        <th>影响因素</th>
    </tr>
    <tr>
        <th rowspan="3">高性能</th>
        <td>读写性能</td>
        <td>读取速率、数据结构、序列化</td>
    </tr>
    <tr>
        <td>命中率</td>
        <td>缓存大小、淘汰策略</td>
    </tr>
    <tr>
        <td>网络延迟</td>
        <td>集群分布</td>
    </tr>
    <tr>
        <th rowspan="3">高并发</th>
        <td>一致性</td>
        <td>缓存策略、分布式一致性</td>
    </tr>
    <tr>
        <td>负载均衡</td>
        <td>负载均衡算法、分布式架构</td>
    </tr>
    <tr>
        <td>并发控制</td>
        <td>事务</td>
    </tr>
    <tr>
        <th rowspan="3">高可用</th>
        <td>容错机制</td>
        <td>持久化、防雪崩、防击穿、防穿透</td>
    </tr>
    <tr>
        <td>故障转移</td>
        <td>主从架构、哨兵机制</td>
    </tr>
    <tr>
        <td>监控</td>
        <td>实时监控与报警</td>
    </tr>
</table>

## 缓存策略

缓存策略，也被称作缓存模式，即 Cache Pattern，定义了应用层、缓存层、存储层之间的交互方式，包括读写顺序与更新策略。

### Cache Aside

Cache Aside 是最常用的一种缓存策略，其核心思想是应用层来维护存储层与缓存层的数据，缓存层本身不参与任何业务逻辑，其要点如下：

1. 数据的读写全部由应用层处理，缓存层与存储层完全解耦
2. 数据流的主要路径是**应用层 <-> 存储层**
3. 当缓存命中时，走缓存，当未命中时，回归主要路径，读存储层

主要流程如下

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 596" role="img" aria-labelledby="ca-aside-t ca-aside-d">
			<title id="ca-aside-t">Cache Aside 读未命中、读命中与更新失效三阶段时序</title>
			<desc id="ca-aside-d">应用侧同时协调缓存与数据库：读未命中时回源数据库并回填缓存，后续读直接命中缓存返回，写操作先更新数据库再删除缓存以触发懒加载。</desc>
			<defs>
				<marker id="ca-aside-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-aside-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-aside-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-aside-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-aside-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-aside-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-aside-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-aside-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="174" rx="8"/>
			<text class="t-kicker t-wn" x="28" y="110">PHASE 1 · 读未命中（CACHE MISS → 回源并回填）</text>
			<rect class="ln-soft" x="16" y="278" width="828" height="88" rx="8"/>
			<text class="t-kicker t-ok" x="28" y="296">PHASE 2 · 读命中（CACHE HIT → 直接返回）</text>
			<rect class="ln-soft" x="16" y="378" width="828" height="148" rx="8"/>
			<text class="t-kicker t-exec" x="28" y="396">PHASE 3 · 数据更新（先更新 DB，再删除缓存）</text>
			<line class="ln-soft dash" x1="140" y1="76" x2="140" y2="540"/>
			<line class="ln-soft dash" x1="430" y1="76" x2="430" y2="540"/>
			<line class="ln-soft dash" x1="720" y1="76" x2="720" y2="540"/>
			<rect class="r-user" x="66" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="83" cy="41" r="4"/>
			<path class="ico ico-user" d="M77 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="148" y="45" text-anchor="middle">应用程序</text>
			<text class="t-xs t-user" x="148" y="63" text-anchor="middle">App</text>
			<rect class="r-ctx" x="356" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="368" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M372 42h6M372 47h4"/>
			<text class="t-b t-ink" x="438" y="45" text-anchor="middle">缓存层</text>
			<text class="t-xs t-ctx" x="438" y="63" text-anchor="middle">Cache</text>
			<rect class="r-exec" x="646" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="662" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M655 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="728" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="728" y="63" text-anchor="middle">DB</text>
			<path class="ln-ctx" d="M146 132L424 132" marker-end="url(#ca-aside-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="285" y="124" text-anchor="middle">1. GET key</text>
			<path class="ln-wn dash" d="M424 164L146 164" marker-end="url(#ca-aside-ah-wn)"/>
			<text class="t-xs t-sb t-wn" x="285" y="156" text-anchor="middle">2. Miss（未命中）</text>
			<path class="ln-exec" d="M146 196L714 196" marker-end="url(#ca-aside-ah-exec)"/>
			<rect class="lbl-bg" x="339" y="175" width="182" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="430" y="188" text-anchor="middle">3. SELECT key（回源查询）</text>
			<path class="ln dash" d="M714 224L146 224" marker-end="url(#ca-aside-ah-m)"/>
			<rect class="lbl-bg" x="353" y="203" width="154" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="430" y="216" text-anchor="middle">4. 返回最新数据 value</text>
			<path class="ln-ctx" d="M146 252L424 252" marker-end="url(#ca-aside-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="285" y="244" text-anchor="middle">5. SET key value（回填缓存）</text>
			<path class="ln-ctx" d="M146 318L424 318" marker-end="url(#ca-aside-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="285" y="310" text-anchor="middle">6. GET key</text>
			<path class="ln-ok dash" d="M424 350L146 350" marker-end="url(#ca-aside-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="285" y="342" text-anchor="middle">7. Hit · 直接返回 value</text>
			<path class="ln-exec" d="M146 420L714 420" marker-end="url(#ca-aside-ah-exec)"/>
			<rect class="lbl-bg" x="343" y="399" width="175" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="430" y="412" text-anchor="middle">8. UPDATE DB（写入新值）</text>
			<path class="ln dash" d="M714 450L146 450" marker-end="url(#ca-aside-ah-m)"/>
			<rect class="lbl-bg" x="373" y="429" width="115" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="430" y="442" text-anchor="middle">9. ACK 更新成功</text>
			<path class="ln-bd" d="M146 482L424 482" marker-end="url(#ca-aside-ah-bd)"/>
			<text class="t-xs t-sb t-bd" x="285" y="474" text-anchor="middle">10. DEL key（删除旧缓存，避免写覆盖与无效更新）</text>
			<path class="ln dash" d="M424 512L146 512" marker-end="url(#ca-aside-ah-m)"/>
			<text class="t-xs t-sb t-ink" x="285" y="504" text-anchor="middle">11. ACK 删除成功</text>
			<text class="t-xs t-m" x="430" y="584" text-anchor="middle">删除缓存而非原地更新：可规避并发写乱序覆盖，同时对冷数据实现懒加载</text>
		</svg>
	</div>
	<figcaption>Cache Aside 三阶段流程：读未命中回源并回填，读命中直返，写操作采用「先更新数据库、再删除缓存」。</figcaption>
</figure>

其中较为重点的是更新策略，先更新存储层数据，再删除缓存层数据，其优势如下：

- **懒加载**：在下次真正需要读取这个数据时，才会从数据库加载并写入缓存，避免资源浪费
- **避免脏数据**：降低数据不一致的风险
- **逻辑简单**：删除操作代码逻辑更加简单

#### 更新存储层，再更新缓存层

在“更新存储层，再更新缓存层”的策略下，对于如下场景，会存在数据不一致的情况：

1. `[写A]`：更新数据库。
2. `[写B]`：更新数据库。
3. `[写B]`：更新缓存。
4. `[写A]`：更新缓存 (A 的旧值覆盖了 B 的新值)。

其时间窗口要求为：

- **请求 B 的完整流程（写DB + 写Cache）**，必须精确地发生在请求 A 的**步骤1（写DB**）和**步骤4（写Cache）**之间。

- $T_{写A(更新DB)} < T_{写B(完整流程)} < T_{写A(更新Cache)}$

通常情况下，有两种优化策略：

**1. 将“更新缓存层”的操作替换为“删除缓存层”**

- 对于“删除”操作来说，无论是 `[删A]` 还是 `[删B]` 的执行顺序如何，最终结果一定是缓存中的数据被删除了，不会存在时序问题
- 当下个读请求触发时，会以懒加载的方式，自动构建新的缓存

**2. 引入“分布式锁”**

- 特定场景下，希望写操作后一定要更新缓存，则可以使用分布式锁，来保障写操作的原子性，避免并发冲突
- 在“写多读少”的场景，此方案可以更好的保障缓存的命中率，但是对写操作的性能影响较大
- 保障缓存数据最新，还可以解决数据层“主从延迟”导致的脏数据问题，使得在“主从同步”间，所有读请求仅会访问缓存层

典型场景的时序图如下所示：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 552" role="img" aria-labelledby="ca-race-upd-t ca-race-upd-d">
			<title id="ca-race-upd-t">先更新数据库再更新缓存的并发写乱序竞态</title>
			<desc id="ca-race-upd-d">请求 A 先把数据库更新为 Value A 但缓存更新被延迟，期间请求 B 顺序完成数据库与缓存更新为 Value B，随后延迟的 A 将旧值 Value A 覆盖写入缓存，导致数据库为 B 而缓存为 A。</desc>
			<defs>
				<marker id="ca-race-upd-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="132" rx="8"/>
			<text class="t-kicker t-user" x="28" y="110">1 · 请求 A 写库完成，写缓存因调度/网络延迟挂起</text>
			<rect class="ln-soft" x="16" y="236" width="828" height="130" rx="8"/>
			<text class="t-kicker t-ok" x="28" y="254">2 · 请求 B 后发先至，顺序写库并写缓存为 Value B</text>
			<rect class="r-bd-soft" x="16" y="378" width="828" height="88" rx="8"/>
			<text class="t-kicker t-bd" x="28" y="396">3 · 请求 A 延迟恢复，用旧值 Value A 覆写缓存</text>
			<line class="ln-soft dash" x1="112" y1="76" x2="112" y2="524"/>
			<line class="ln-soft dash" x1="292" y1="76" x2="292" y2="524"/>
			<line class="ln-soft dash" x1="472" y1="76" x2="472" y2="524"/>
			<line class="ln-soft dash" x1="624" y1="76" x2="624" y2="524"/>
			<line class="ln-soft dash" x1="764" y1="76" x2="764" y2="524"/>
			<rect class="r-user" x="38" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="55" cy="41" r="4"/>
			<path class="ico ico-user" d="M49 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="120" y="45" text-anchor="middle">写请求 A</text>
			<text class="t-xs t-user" x="120" y="63" text-anchor="middle">Value A</text>
			<rect class="r-model" x="218" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-model" cx="235" cy="41" r="4"/>
			<path class="ico ico-model" d="M229 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="300" y="45" text-anchor="middle">写请求 B</text>
			<text class="t-xs t-model" x="300" y="63" text-anchor="middle">Value B</text>
			<rect class="r-obs" x="398" y="20" width="148" height="56" rx="8"/>
			<text class="t-b t-ink" x="472" y="45" text-anchor="middle">服务端</text>
			<text class="t-xs t-obs" x="472" y="63" text-anchor="middle">Server</text>
			<rect class="r-exec" x="550" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="566" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M559 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="632" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="632" y="63" text-anchor="middle">DB</text>
			<rect class="r-ctx" x="690" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="702" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M706 42h6M706 47h4"/>
			<text class="t-b t-ink" x="772" y="45" text-anchor="middle">缓存层</text>
			<text class="t-xs t-ctx" x="772" y="63" text-anchor="middle">Cache</text>
			<path class="ln" d="M118 132L466 132" marker-end="url(#ca-race-upd-ah-m)"/>
			<rect class="lbl-bg" x="202" y="111" width="181" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="292" y="124" text-anchor="middle">1. UPDATE(key, Value A)</text>
			<path class="ln-exec" d="M478 164L618 164" marker-end="url(#ca-race-upd-ah-exec)"/>
			<text class="t-xs t-sb t-ink" x="548" y="156" text-anchor="middle">2. DB ← Value A</text>
			<rect class="r-wn" x="357" y="187" width="230" height="26" rx="5"/>
			<text class="t-xs t-sb t-wn" x="472" y="204" text-anchor="middle">A 的缓存更新因网络/GC 延迟暂停</text>
			<path class="ln-model" d="M298 276L466 276" marker-end="url(#ca-race-upd-ah-model)"/>
			<text class="t-xs t-sb t-ink" x="382" y="268" text-anchor="middle">3. UPDATE(key, Value B)</text>
			<path class="ln-exec" d="M478 308L618 308" marker-end="url(#ca-race-upd-ah-exec)"/>
			<text class="t-xs t-sb t-ink" x="548" y="300" text-anchor="middle">4. DB ← Value B</text>
			<path class="ln-ok" d="M478 342L758 342" marker-end="url(#ca-race-upd-ah-ok)"/>
			<rect class="lbl-bg" x="481" y="321" width="274" height="17" rx="3"/>
			<text class="t-xs t-sb t-ok" x="618" y="334" text-anchor="middle">5. Cache ← Value B（此时 DB=Cache=B）</text>
			<path class="ln-bd" d="M478 420L758 420" marker-end="url(#ca-race-upd-ah-bd)"/>
			<text class="t-xs t-sb t-bd" x="618" y="412" text-anchor="middle">6. 延迟到达：Cache ← Value A（覆盖 B）</text>
			<rect class="r-bd" x="28" y="480" width="804" height="32" rx="6"/>
			<text class="t-s t-sb t-bd" x="430" y="501" text-anchor="middle">最终状态不一致：数据库 = Value B（新），缓存 = Value A（旧）</text>
		</svg>
	</div>
	<figcaption>并发写竞态：请求 A 与请求 B 在数据库与缓存两步的执行顺序交叉，导致缓存被旧值 Value A 覆盖。</figcaption>
</figure>

#### 先更新存储层，再删除缓存层

在“先更新存储层，再删除缓存层”的策略下，对于如下场景，会存在数据不一致的情况：

1. `[读]` 发现缓存未命中 (Miss)。
2. `[读]` 从数据库读取**旧数据 (Old Value)**。
3. `[写]` 更新数据库为**新数据 (New Value)**。
4. `[写]` 删除缓存。
5. `[读]` 将 `步骤2` 中读到的**旧数据**写入缓存。

其**时间窗口**要求为：

- **一个完整的写请求**，必须精确地发生在**一个读请求**的 `步骤2（读DB）` 和 `步骤5（写Cache）` 之间。

- $T_{读(读DB)} < T_{写(完整流程)} < T_{读(写Cache)}$

典型场景的时序图如下所示：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 544" role="img" aria-labelledby="ca-race-upd-del-t ca-race-upd-del-d">
			<title id="ca-race-upd-del-t">先更新数据库再删除缓存的读写并发竞态</title>
			<desc id="ca-race-upd-del-d">读请求 A 在缓存失效时查库拿到旧值但回填缓存前发生长延迟；期间写请求 B 完成更新数据库并删除缓存；随后 A 将旧值写回已清空的缓存，产生脏数据。</desc>
			<defs>
				<marker id="ca-race-upd-del-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-del-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-del-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-del-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-del-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-del-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-del-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-upd-del-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="154" rx="8"/>
			<text class="t-kicker t-wn" x="28" y="110">1 · 缓存恰好失效，读请求 A 回源读到 Old Value 后卡顿</text>
			<rect class="ln-soft" x="16" y="258" width="828" height="108" rx="8"/>
			<text class="t-kicker t-ok" x="28" y="276">2 · 写请求 B 趁间隙写库 New Value 并删除缓存</text>
			<rect class="r-bd-soft" x="16" y="378" width="828" height="78" rx="8"/>
			<text class="t-kicker t-bd" x="28" y="396">3 · 读请求 A 恢复，把旧值写回刚清空的缓存</text>
			<line class="ln-soft dash" x1="112" y1="76" x2="112" y2="516"/>
			<line class="ln-soft dash" x1="292" y1="76" x2="292" y2="516"/>
			<line class="ln-soft dash" x1="472" y1="76" x2="472" y2="516"/>
			<line class="ln-soft dash" x1="624" y1="76" x2="624" y2="516"/>
			<line class="ln-soft dash" x1="764" y1="76" x2="764" y2="516"/>
			<rect class="r-user" x="38" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="55" cy="41" r="4"/>
			<path class="ico ico-user" d="M49 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="120" y="45" text-anchor="middle">读请求 A</text>
			<text class="t-xs t-user" x="120" y="63" text-anchor="middle">Read</text>
			<rect class="r-model" x="218" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-model" cx="235" cy="41" r="4"/>
			<path class="ico ico-model" d="M229 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="300" y="45" text-anchor="middle">写请求 B</text>
			<text class="t-xs t-model" x="300" y="63" text-anchor="middle">Write New</text>
			<rect class="r-obs" x="398" y="20" width="148" height="56" rx="8"/>
			<text class="t-b t-ink" x="472" y="45" text-anchor="middle">服务端</text>
			<text class="t-xs t-obs" x="472" y="63" text-anchor="middle">Server</text>
			<rect class="r-ctx" x="550" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="562" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M566 42h6M566 47h4"/>
			<text class="t-b t-ink" x="632" y="45" text-anchor="middle">缓存层</text>
			<text class="t-xs t-ctx" x="632" y="63" text-anchor="middle">Cache</text>
			<rect class="r-exec" x="690" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="706" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M699 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="772" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="772" y="63" text-anchor="middle">DB</text>
			<path class="ln-wn" d="M118 130L618 130" marker-end="url(#ca-race-upd-del-ah-wn)"/>
			<rect class="lbl-bg" x="297" y="109" width="143" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="368" y="122" text-anchor="middle">1. GET key → Miss</text>
			<path class="ln-exec" d="M478 162L758 162" marker-end="url(#ca-race-upd-del-ah-exec)"/>
			<rect class="lbl-bg" x="502" y="141" width="232" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="618" y="154" text-anchor="middle">2. SELECT key → 返回 Old Value</text>
			<rect class="r-wn" x="357" y="201" width="230" height="26" rx="5"/>
			<text class="t-xs t-sb t-wn" x="472" y="218" text-anchor="middle">A 写回缓存前出现异常长延迟</text>
			<path class="ln-model" d="M298 298L758 298" marker-end="url(#ca-race-upd-del-ah-model)"/>
			<rect class="lbl-bg" x="432" y="277" width="193" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="528" y="290" text-anchor="middle">3. UPDATE DB ← New Value</text>
			<path class="ln-ok" d="M478 334L618 334" marker-end="url(#ca-race-upd-del-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="548" y="326" text-anchor="middle">4. DEL key（缓存已清空）</text>
			<path class="ln-bd" d="M478 420L618 420" marker-end="url(#ca-race-upd-del-ah-bd)"/>
			<text class="t-xs t-sb t-bd" x="548" y="412" text-anchor="middle">5. 延迟回填：SET Cache ← Old Value</text>
			<rect class="r-bd" x="28" y="472" width="804" height="32" rx="6"/>
			<text class="t-s t-sb t-bd" x="430" y="493" text-anchor="middle">最终状态不一致：数据库 = New Value，缓存 = Old Value（需给缓存设 TTL 兜底）</text>
		</svg>
	</div>
	<figcaption>极端读写竞态：仅当「读回源 + 回填缓存」全程慢于「完整写库 + 删缓存」才会触发，工程中发生概率极低。</figcaption>
</figure>

#### 先删除缓存层，再更新存储层

在“先删除缓存层，再更新存储层”的策略下，对于如下场景，会存在数据不一致的情况：

1. `[写]` 删除缓存。
2. `[读]` 发现缓存未命中 (Miss)。
3. `[读]` 从数据库读取**旧数据 (Old Value)**。
4. `[读]` 将**旧数据**写入缓存。
5. `[写]` 将**新数据 (New Value)*- 写入数据库。

其**时间窗口**要求为：

- **读请求**的执行必须精确地发生在**写请求**的**步骤1（删除Cache）**和**步骤5（写DB）**之间。

- $T_{写(删Cache)} < T_{读(完整流程)} < T_{写(写DB)}$

典型场景的时序图如下所示：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 522" role="img" aria-labelledby="ca-race-del-upd-t ca-race-del-upd-d">
			<title id="ca-race-del-upd-t">先删除缓存再更新数据库的读写并发竞态</title>
			<desc id="ca-race-del-upd-d">写请求 A 先删除缓存但尚未提交数据库更新；期间读请求 B 未命中缓存，直接从数据库读出旧值并回填缓存；随后 A 完成数据库更新，留下长期脏缓存。</desc>
			<defs>
				<marker id="ca-race-del-upd-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-del-upd-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-del-upd-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-del-upd-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-del-upd-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-del-upd-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-del-upd-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-race-del-upd-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="82" rx="8"/>
			<text class="t-kicker t-model" x="28" y="110">1 · 写请求 A 先删除缓存，准备更新数据库</text>
			<rect class="r-bd-soft" x="16" y="186" width="828" height="158" rx="8"/>
			<text class="t-kicker t-bd" x="28" y="204">2 · 写库前的空窗期，读请求 B 读库旧值并回填缓存</text>
			<rect class="ln-soft" x="16" y="356" width="828" height="78" rx="8"/>
			<text class="t-kicker t-exec" x="28" y="374">3 · 写请求 A 最终提交数据库新值，但旧缓存已驻留</text>
			<line class="ln-soft dash" x1="112" y1="76" x2="112" y2="494"/>
			<line class="ln-soft dash" x1="292" y1="76" x2="292" y2="494"/>
			<line class="ln-soft dash" x1="472" y1="76" x2="472" y2="494"/>
			<line class="ln-soft dash" x1="624" y1="76" x2="624" y2="494"/>
			<line class="ln-soft dash" x1="764" y1="76" x2="764" y2="494"/>
			<rect class="r-model" x="38" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-model" cx="55" cy="41" r="4"/>
			<path class="ico ico-model" d="M49 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="120" y="45" text-anchor="middle">写请求 A</text>
			<text class="t-xs t-model" x="120" y="63" text-anchor="middle">Write New</text>
			<rect class="r-user" x="218" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="235" cy="41" r="4"/>
			<path class="ico ico-user" d="M229 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="300" y="45" text-anchor="middle">读请求 B</text>
			<text class="t-xs t-user" x="300" y="63" text-anchor="middle">Read</text>
			<rect class="r-obs" x="398" y="20" width="148" height="56" rx="8"/>
			<text class="t-b t-ink" x="472" y="45" text-anchor="middle">服务端</text>
			<text class="t-xs t-obs" x="472" y="63" text-anchor="middle">Server</text>
			<rect class="r-ctx" x="550" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="562" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M566 42h6M566 47h4"/>
			<text class="t-b t-ink" x="632" y="45" text-anchor="middle">缓存层</text>
			<text class="t-xs t-ctx" x="632" y="63" text-anchor="middle">Cache</text>
			<rect class="r-exec" x="690" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="706" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M699 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="772" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="772" y="63" text-anchor="middle">DB</text>
			<path class="ln-model" d="M118 138L618 138" marker-end="url(#ca-race-del-upd-ah-model)"/>
			<rect class="lbl-bg" x="288" y="117" width="161" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="368" y="130" text-anchor="middle">1. DEL key（先删缓存）</text>
			<path class="ln-wn" d="M298 226L618 226" marker-end="url(#ca-race-del-upd-ah-wn)"/>
			<text class="t-xs t-sb t-ink" x="458" y="218" text-anchor="middle">2. GET key → Miss</text>
			<path class="ln-exec" d="M478 260L758 260" marker-end="url(#ca-race-del-upd-ah-exec)"/>
			<text class="t-xs t-sb t-ink" x="618" y="252" text-anchor="middle">3. SELECT key（此时 DB 仍是 Old Value）</text>
			<path class="ln-bd" d="M478 298L618 298" marker-end="url(#ca-race-del-upd-ah-bd)"/>
			<text class="t-xs t-sb t-bd" x="548" y="290" text-anchor="middle">4. SET Cache ← Old Value（脏回填）</text>
			<path class="ln dash" d="M466 328L298 328" marker-end="url(#ca-race-del-upd-ah-m)"/>
			<text class="t-xs t-sb t-ink" x="382" y="320" text-anchor="middle">5. 返回 Old Value</text>
			<path class="ln-exec" d="M478 398L758 398" marker-end="url(#ca-race-del-upd-ah-exec)"/>
			<rect class="lbl-bg" x="522" y="377" width="193" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="618" y="390" text-anchor="middle">6. UPDATE DB ← New Value</text>
			<rect class="r-bd" x="28" y="450" width="804" height="32" rx="6"/>
			<text class="t-s t-sb t-bd" x="430" y="471" text-anchor="middle">最终状态不一致：数据库 = New Value，缓存 = Old Value（直到过期或延迟双删）</text>
		</svg>
	</div>
	<figcaption>高发竞态：删缓存后到写库完成之间的整个窗口，任意并发读请求都会把数据库旧值重新灌回缓存。</figcaption>
</figure>

#### 如何处理“删除缓存”失败？

在“先更新数据库，再删除缓存”的模式中，如果删除缓存失败，会导致数据库与缓存数据长期不一致。以下是两种主流的解决方案：

**方案一：分布式事务(不推荐)**

- **思路**：将数据库和缓存操作捆绑在同一个事务中。
- **问题**：这种方案会引入两阶段提交等复杂机制，严重影响系统性能和可用性（例如缓存故障会导致数据库操作失败），成本极高。

**方案二：异步重试，保障最终一致(主流方案)**

核心思路是为缓存删除操作增加一个可靠的、最终会成功的重试机制。

- **延迟双删**
  - **流程**：更新数据库后，先尝试同步删除一次缓存；然后通过消息队列（MQ）发送一个延迟消息，在几秒后再次异步删除缓存，作为可靠性兜底。
  - **优点**：实现简单，通过 MQ 保证了删除操作最终会被执行。

- **订阅数据库变更日志 (推荐)**
  - **流程**：业务代码只管更新数据库。一个独立的同步服务通过监听数据库的 binlog，来发现数据变更，然后自动去删除对应的缓存。
  - **优点**：
    - **业务解耦**：业务代码无需关心缓存，逻辑更纯粹。
    - **高可靠**：依赖数据库的 binlog，只要数据库更新成功，缓存删除就不会丢失。
    - **缓解主从延迟问题**：binlog 的消费本身就存在一定延迟，这恰好给了数据库主从同步的缓冲时间，能有效避免因从库延迟而导致缓存被脏数据污染的问题。

- **延迟时间**
  - 对于“延迟双删”，延迟时间需要权衡，通常设置为主从同步的平均延迟（如1-5秒）即可。对于“订阅binlog”方案，则无需手动设置，其天然的链路延迟已能满足大部分需求。

### Read/Write Through

Read/Write Through 模式的核心思想是**将缓存作为主要的数据访问入口**，把数据同步的责任从应用层转移到缓存服务本身，其优缺点如下所示：

**优点**

- **数据一致性高**：数据会被同步写入缓存和数据库，几乎不存在不一致的时间窗口，保证了数据的高度一致性。
- **应用逻辑简单**：应用程序只需与缓存层交互，无需额外考虑存储层，逻辑被大幅简化。

**缺点**

- **实现复杂度高**：将复杂性从应用层转移到了缓存层，需要以统一的逻辑对接不同的存储层，异常情况多。
- **写入延迟**：写入时，需要同步写入缓存层与存储层，耗时较大。
- **通用性受限**：对于复杂逻辑，如多表事务，在缓存层进行通用化封装的难度很高。

#### Read Through

读操作时，如果缓存层未命中，由缓存层负责查询存储层，然后先将数据更新至缓存层后再返回。

典型场景的时序图如下所示：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 418" role="img" aria-labelledby="ca-read-through-t ca-read-through-d">
			<title id="ca-read-through-t">Read Through 读穿透模式：由缓存服务统一代理回源</title>
			<desc id="ca-read-through-d">应用只与缓存服务交互。命中时缓存直接返回；未命中时由缓存服务自行查询数据库、回填本地缓存再返回给应用，屏蔽数据源细节。</desc>
			<defs>
				<marker id="ca-read-through-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-read-through-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-read-through-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-read-through-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-read-through-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-read-through-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-read-through-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-read-through-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="94" rx="8"/>
			<text class="t-kicker t-ok" x="28" y="110">场景 1 · CACHE HIT（缓存命中）</text>
			<rect class="ln-soft" x="16" y="198" width="828" height="178" rx="8"/>
			<text class="t-kicker t-ctx" x="28" y="216">场景 2 · CACHE MISS（由缓存服务代理回源并回填）</text>
			<line class="ln-soft dash" x1="140" y1="76" x2="140" y2="390"/>
			<line class="ln-soft dash" x1="430" y1="76" x2="430" y2="390"/>
			<line class="ln-soft dash" x1="720" y1="76" x2="720" y2="390"/>
			<rect class="r-user" x="66" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="83" cy="41" r="4"/>
			<path class="ico ico-user" d="M77 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="148" y="45" text-anchor="middle">应用程序</text>
			<text class="t-xs t-user" x="148" y="63" text-anchor="middle">App</text>
			<rect class="r-ctx" x="356" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="368" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M372 42h6M372 47h4"/>
			<text class="t-b t-ink" x="438" y="45" text-anchor="middle">缓存服务</text>
			<text class="t-xs t-ctx" x="438" y="63" text-anchor="middle">Cache Provider</text>
			<rect class="r-exec" x="646" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="662" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M655 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="728" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="728" y="63" text-anchor="middle">DB</text>
			<path class="ln-ctx" d="M146 134L424 134" marker-end="url(#ca-read-through-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="285" y="126" text-anchor="middle">1. GET key</text>
			<path class="ln-ok dash" d="M424 168L146 168" marker-end="url(#ca-read-through-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="285" y="160" text-anchor="middle">2. Hit · 直接返回数据</text>
			<path class="ln-ctx" d="M146 238L424 238" marker-end="url(#ca-read-through-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="285" y="230" text-anchor="middle">3. GET key（未命中）</text>
			<path class="ln-exec" d="M436 270L714 270" marker-end="url(#ca-read-through-ah-exec)"/>
			<text class="t-xs t-sb t-ink" x="575" y="262" text-anchor="middle">4. SELECT key（缓存层代理查库）</text>
			<path class="ln dash" d="M714 302L436 302" marker-end="url(#ca-read-through-ah-m)"/>
			<text class="t-xs t-sb t-ink" x="575" y="294" text-anchor="middle">5. 返回数据 value</text>
			<rect class="r-ctx" x="340" y="319" width="180" height="26" rx="5"/>
			<text class="t-xs t-sb t-ctx" x="430" y="336" text-anchor="middle">6. 回填自身缓存 SET key</text>
			<path class="ln-ok dash" d="M424 362L146 362" marker-end="url(#ca-read-through-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="285" y="354" text-anchor="middle">7. 返回数据 value</text>
		</svg>
	</div>
	<figcaption>Read Through：应用只面向缓存服务发起读取，回源查询与回填全部收口在缓存层内部。</figcaption>
</figure>

#### Write Through

写操作时，直接更新缓存层，由缓存层同步更新存储层。

典型场景的时序图如下所示：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 334" role="img" aria-labelledby="ca-write-through-t ca-write-through-d">
			<title id="ca-write-through-t">Write Through 写穿透模式：缓存与数据库同步双写</title>
			<desc id="ca-write-through-d">应用向缓存服务发起写入后，缓存服务先更新自身，再同步写入数据库，待数据库确认落盘后再向应用返回成功，保证强同步一致但写入延迟较高。</desc>
			<defs>
				<marker id="ca-write-through-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-through-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-through-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-through-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-through-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-through-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-through-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-through-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="202" rx="8"/>
			<text class="t-kicker t-ctx" x="28" y="110">同步写透路径（Cache 与 DB 均落盘后才响应调用方）</text>
			<line class="ln-soft dash" x1="140" y1="76" x2="140" y2="306"/>
			<line class="ln-soft dash" x1="430" y1="76" x2="430" y2="306"/>
			<line class="ln-soft dash" x1="720" y1="76" x2="720" y2="306"/>
			<rect class="r-user" x="66" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="83" cy="41" r="4"/>
			<path class="ico ico-user" d="M77 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="148" y="45" text-anchor="middle">应用程序</text>
			<text class="t-xs t-user" x="148" y="63" text-anchor="middle">App</text>
			<rect class="r-ctx" x="356" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="368" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M372 42h6M372 47h4"/>
			<text class="t-b t-ink" x="438" y="45" text-anchor="middle">缓存服务</text>
			<text class="t-xs t-ctx" x="438" y="63" text-anchor="middle">Cache Provider</text>
			<rect class="r-exec" x="646" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="662" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M655 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="728" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="728" y="63" text-anchor="middle">DB</text>
			<path class="ln-ctx" d="M146 136L424 136" marker-end="url(#ca-write-through-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="285" y="128" text-anchor="middle">1. SET(key, NewValue)</text>
			<rect class="r-ctx" x="346" y="159" width="168" height="26" rx="5"/>
			<text class="t-xs t-sb t-ctx" x="430" y="176" text-anchor="middle">2. 更新本地缓存条目</text>
			<path class="ln-exec" d="M436 210L714 210" marker-end="url(#ca-write-through-ah-exec)"/>
			<text class="t-xs t-sb t-ink" x="575" y="202" text-anchor="middle">3. 同步 UPDATE DB（阻塞等待）</text>
			<path class="ln dash" d="M714 244L436 244" marker-end="url(#ca-write-through-ah-m)"/>
			<text class="t-xs t-sb t-ink" x="575" y="236" text-anchor="middle">4. ACK 落盘成功</text>
			<path class="ln-ok dash" d="M424 278L146 278" marker-end="url(#ca-write-through-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="285" y="270" text-anchor="middle">5. 返回写入成功</text>
		</svg>
	</div>
	<figcaption>Write Through：单次写请求在缓存层内部同步落库后再返回，一致性强但写延迟包含数据库 RTT。</figcaption>
</figure>

### Write Back

Write Back 是一种追求极致写入性能的方案，在应用层更新数据时，只更新缓存，并立即返回成功响应，稍后异步批量更新存储层。其优缺点如下所示：

**优点**

- **极致的写入性能**：写操作仅涉及对于缓存层的处理，一般为内存操作，延迟极低。
- **降低存储层负载**：通过异步批处理的方式更新存储层，能够减少存储层的连接数与事务开销，并实现削峰的效果。

**缺点**

- **数据丢失风险高**：在操作完成后，数据还未持久化完成，有丢失风险。
- **数据不一致**：数据在写入存储层前，缓存层与存储层之间的数据一定是不一致的。
- **实现复杂度高**：需要处理异步队列、批量写入、失败重试、并发控制等复杂逻辑，来降低数据丢失风险。

典型场景的时序图如下所示：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 442" role="img" aria-labelledby="ca-write-back-t ca-write-back-d">
			<title id="ca-write-back-t">Write Back 写回模式：同步写缓存入队，异步批量刷库</title>
			<desc id="ca-write-back-d">写请求先更新缓存并将变更写入内部队列后立刻返回成功；后台再异步从队列批量拉取脏数据并合并刷入数据库，吞吐高但宕机存在未刷盘数据丢失风险。</desc>
			<defs>
				<marker id="ca-write-back-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-back-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-back-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-back-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-back-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-back-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-back-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-write-back-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="164" rx="8"/>
			<text class="t-kicker t-ok" x="28" y="110">同步前台路径 · 极低写延迟</text>
			<rect class="ln-soft" x="16" y="268" width="828" height="144" rx="8"/>
			<text class="t-kicker t-wn" x="28" y="286">异步后台路径 · 合并与批量落盘（宕机窗口存在丢数风险）</text>
			<line class="ln-soft dash" x1="124" y1="76" x2="124" y2="414"/>
			<line class="ln-soft dash" x1="332" y1="76" x2="332" y2="414"/>
			<line class="ln-soft dash" x1="540" y1="76" x2="540" y2="414"/>
			<line class="ln-soft dash" x1="748" y1="76" x2="748" y2="414"/>
			<rect class="r-user" x="50" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="67" cy="41" r="4"/>
			<path class="ico ico-user" d="M61 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="132" y="45" text-anchor="middle">应用程序</text>
			<text class="t-xs t-user" x="132" y="63" text-anchor="middle">App</text>
			<rect class="r-ctx" x="258" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="270" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M274 42h6M274 47h4"/>
			<text class="t-b t-ink" x="340" y="45" text-anchor="middle">缓存服务</text>
			<text class="t-xs t-ctx" x="340" y="63" text-anchor="middle">Cache</text>
			<rect class="r-obs" x="466" y="20" width="148" height="56" rx="8"/>
			<text class="t-b t-ink" x="540" y="45" text-anchor="middle">写入队列</text>
			<text class="t-xs t-obs" x="540" y="63" text-anchor="middle">Dirty Queue</text>
			<rect class="r-exec" x="674" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="690" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M683 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="756" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="756" y="63" text-anchor="middle">DB</text>
			<path class="ln-ctx" d="M130 134L326 134" marker-end="url(#ca-write-back-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="228" y="126" text-anchor="middle">1. SET(key, NewValue)</text>
			<rect class="r-ctx" x="248" y="155" width="168" height="26" rx="5"/>
			<text class="t-xs t-sb t-ctx" x="332" y="172" text-anchor="middle">2. 更新缓存并标记脏页</text>
			<path class="ln-obs" d="M338 204L534 204" marker-end="url(#ca-write-back-ah-obs)"/>
			<text class="t-xs t-sb t-ink" x="436" y="196" text-anchor="middle">3. 变更入队（Enqueue）</text>
			<path class="ln-ok dash" d="M326 238L130 238" marker-end="url(#ca-write-back-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="228" y="230" text-anchor="middle">4. 立即返回成功</text>
			<path class="ln-obs dash" d="M534 312L338 312" marker-end="url(#ca-write-back-ah-obs)"/>
			<text class="t-xs t-sb t-ink" x="436" y="304" text-anchor="middle">5. 批量出队（Batch Pull）</text>
			<path class="ln-exec" d="M338 350L742 350" marker-end="url(#ca-write-back-ah-exec)"/>
			<rect class="lbl-bg" x="436" y="329" width="208" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="540" y="342" text-anchor="middle">6. 批量 INSERT / UPDATE 刷库</text>
			<path class="ln dash" d="M742 386L338 386" marker-end="url(#ca-write-back-ah-m)"/>
			<rect class="lbl-bg" x="471" y="365" width="139" height="17" rx="3"/>
			<text class="t-xs t-sb t-ink" x="540" y="378" text-anchor="middle">7. ACK 批量落盘完成</text>
		</svg>
	</div>
	<figcaption>Write Back：同步路径只触达内存缓存与队列，延迟极低；后台异步合并批量落库，但需权衡宕机丢数风险。</figcaption>
</figure>

### Refresh Ahead

Refresh Ahead 是一种前瞻性的缓存刷新策略，其核心思想是在缓存数据即将过期前，由后台线程触发刷新操作，从而延长其生命周期，在更新流程上，与 Cache Aside 保持一致。其优缺点如下所示：

**优点**

- **提供缓存命中率**：对于热点数据，该模式可以保证缓存接近永不过期，显著提高命中率，避免因缓存失效导致的性能抖动
- **避免惊群效应**：保证缓存的高命中率的同时，仅使用一个后台线程进行更新，避免大量请求同时穿透至存储层。

**缺点**

- **复杂度高**：需要额外支持 TTL 检测与异步刷新逻辑。
- **数据不一致**：触发刷新的请求以及在后台任务完成前的其他请求，读取到的都是旧数据，存在短暂的不一致。
- **增加系统开销**：需要关注后台刷新任务的资源消耗、执行耗时与执行频率。

典型场景的时序图如下所示：

<figure class="cs-fig">
	<div class="cs-fig__scroll" tabindex="0">
		<svg viewBox="0 0 860 428" role="img" aria-labelledby="ca-refresh-ahead-t ca-refresh-ahead-d">
			<title id="ca-refresh-ahead-t">Refresh Ahead 预刷新模式：临近过期时先返旧值再异步更新</title>
			<desc id="ca-refresh-ahead-d">在 TTL 未进入刷新窗口时直接命中返回；进入刷新窗口（如剩余时间不足 10s）收到读请求时，立即返回当前缓存值保障低延迟，同时触发后台线程异步回源刷新并重置 TTL。</desc>
			<defs>
				<marker id="ca-refresh-ahead-ah-m" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-refresh-ahead-ah-ctx" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ctx" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-refresh-ahead-ah-exec" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-exec" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-refresh-ahead-ah-ok" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-ok" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-refresh-ahead-ah-bd" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-bd" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-refresh-ahead-ah-wn" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-wn" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-refresh-ahead-ah-obs" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-obs" d="M0 1L9 5L0 9z"/></marker>
				<marker id="ca-refresh-ahead-ah-model" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="ah-model" d="M0 1L9 5L0 9z"/></marker>
			</defs>
			<rect class="ln-soft" x="16" y="92" width="828" height="92" rx="8"/>
			<text class="t-kicker t-ok" x="28" y="110">阶段 1 · 未到刷新阈值（正常命中）</text>
			<rect class="ln-soft" x="16" y="196" width="828" height="200" rx="8"/>
			<text class="t-kicker t-wn" x="28" y="214">阶段 2 · 进入刷新窗口（剩余 TTL &lt; 10s，先返旧值 + 后台异步预刷新）</text>
			<line class="ln-soft dash" x1="124" y1="76" x2="124" y2="400"/>
			<line class="ln-soft dash" x1="332" y1="76" x2="332" y2="400"/>
			<line class="ln-soft dash" x1="540" y1="76" x2="540" y2="400"/>
			<line class="ln-soft dash" x1="748" y1="76" x2="748" y2="400"/>
			<rect class="r-user" x="50" y="20" width="148" height="56" rx="8"/>
			<circle class="ico ico-user" cx="67" cy="41" r="4"/>
			<path class="ico ico-user" d="M61 53c0-3.5 2.7-6 6-6s6 2.5 6 6"/>
			<text class="t-b t-ink" x="132" y="45" text-anchor="middle">应用程序</text>
			<text class="t-xs t-user" x="132" y="63" text-anchor="middle">App</text>
			<rect class="r-ctx" x="258" y="20" width="148" height="56" rx="8"/>
			<rect class="ico ico-ctx" x="270" y="38" width="14" height="14" rx="2"/>
			<path class="ico ico-ctx" d="M274 42h6M274 47h4"/>
			<text class="t-b t-ink" x="340" y="45" text-anchor="middle">缓存层</text>
			<text class="t-xs t-ctx" x="340" y="63" text-anchor="middle">TTL=60s · 阈值 50s</text>
			<rect class="r-obs" x="466" y="20" width="148" height="56" rx="8"/>
			<text class="t-b t-ink" x="540" y="45" text-anchor="middle">后台线程</text>
			<text class="t-xs t-obs" x="540" y="63" text-anchor="middle">Async Worker</text>
			<rect class="r-exec" x="674" y="20" width="148" height="56" rx="8"/>
			<ellipse class="ico ico-exec" cx="690" cy="40" rx="7" ry="3"/>
			<path class="ico ico-exec" d="M683 40v12c0 1.7 3.1 3 7 3s7-1.3 7-3V40"/>
			<text class="t-b t-ink" x="756" y="45" text-anchor="middle">数据库</text>
			<text class="t-xs t-exec" x="756" y="63" text-anchor="middle">DB</text>
			<path class="ln-ctx" d="M130 134L326 134" marker-end="url(#ca-refresh-ahead-ah-ctx)"/>
			<text class="t-xs t-sb t-ink" x="228" y="126" text-anchor="middle">1. GET key</text>
			<path class="ln-ok dash" d="M326 166L130 166" marker-end="url(#ca-refresh-ahead-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="228" y="158" text-anchor="middle">2. Hit · 直接返回</text>
			<path class="ln-wn" d="M130 236L326 236" marker-end="url(#ca-refresh-ahead-ah-wn)"/>
			<text class="t-xs t-sb t-ink" x="228" y="228" text-anchor="middle">3. GET key（命中但临期）</text>
			<path class="ln-ok dash" d="M326 270L130 270" marker-end="url(#ca-refresh-ahead-ah-ok)"/>
			<text class="t-xs t-sb t-ok" x="228" y="262" text-anchor="middle">4. 立即返回当前旧值（不阻塞）</text>
			<path class="ln-obs dash" d="M338 302L534 302" marker-end="url(#ca-refresh-ahead-ah-obs)"/>
			<text class="t-xs t-sb t-obs" x="436" y="294" text-anchor="middle">5. 异步触发 refresh(key)</text>
			<path class="ln-exec" d="M546 336L742 336" marker-end="url(#ca-refresh-ahead-ah-exec)"/>
			<text class="t-xs t-sb t-ink" x="644" y="328" text-anchor="middle">6. SELECT key 查询最新值</text>
			<path class="ln-ctx" d="M534 372L338 372" marker-end="url(#ca-refresh-ahead-ah-ctx)"/>
			<text class="t-xs t-sb t-ctx" x="436" y="364" text-anchor="middle">7. 回填新值并重置 TTL = 60s</text>
		</svg>
	</div>
	<figcaption>Refresh Ahead：热点键进入临期窗口后，读请求先无阻塞拿到旧值，后台线程同步回源续期以消除缓存击穿尖刺。</figcaption>
</figure>

### 总结对比

#### 评分体系说明

采用更直观的评分体系，其中 **A 代表“优秀”，D 代表“较差”**。

- 对于**性能、一致性、命中率**：**A*- 代表最好。

- 对于**复杂度**：**A*- 代表最简单（复杂度最低）。

| 缓存策略 | 性能 | 一致性 | 命中率 | 缓存层复杂度 | 应用层复杂度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cache Aside*- | B (良好) | B (良好) | C (一般) | A (极简) | C (较高) |
| **Read/Write Through*- | C (一般) | A (优秀) | A (优秀) | D (复杂) | A (极简) |
| **Write Back*- | A (优秀) | D (较差) | A (优秀) | C (较复杂) | C (较高) |
| **Refresh Ahead*- | B (良好) | B (良好) | B (良好) | B (简单) | C (较高) |

#### 各维度详细分析

**写入性能**

- **(A) Write Back**：只写内存，异步刷盘，写入延迟最低，性能最佳。
- **(B) Cache Aside / Refresh Ahead**：只更新数据库并删除缓存，属于常规性能。
- **(C) Read/Write Through**：需要同步写缓存和数据库，延迟最高，性能相对最差。

**数据一致性**

- **(A) Read/Write Through**：同步更新缓存和数据库，几乎等同于一个事务，一致性最强。
- **(B) Cache Aside / Refresh Ahead**：存在极小概率的并发读写不一致，但整体可靠，保障最终一致性。
- **(D) Write Back**：异步写入数据库，在宕机时存在**数据丢失**的风险，一致性最弱。

**缓存命中率**

- **(A) Read/Write Through / Write Back**：数据写入时会直接更新缓存，确保缓存数据常新，命中率高。
- **(B) Refresh Ahead**：通过提前刷新热点数据，有效避免了因过期导致的缓存未命中，命中率良好。
- **(C) Cache Aside**：每次数据更新都伴随着缓存删除，会导致下一次读取必然发生缓存未命中，命中率相对最低。

**缓存层复杂度**

- **(A) Cache Aside**：逻辑最简单，应用层自由控制，缓存侧无需特殊实现。
- **(B) Refresh Ahead**：需要在缓存侧或客户端增加“判断即将过期”并触发异步加载的逻辑。
- **(C) Write Back**：缓存侧需要实现异步队列、任务调度、批量刷盘和失败重试等复杂机制。
- **(D) Read/Write Through**：缓存服务需要作为“数据源代理”，封装所有与数据库的交互逻辑，实现最为复杂。

**应用层复杂度**

- **(A) Read/Write Through**：应用层完全“透明”，只需与缓存交互，代码最简洁。
- **(C) Cache Aside / Refresh Ahead / Write Back**：应用层需要自行实现数据读取（Cache Miss后读DB）和数据写入/失效的逻辑，代码复杂度较高。其中 Write Back 还需额外处理数据可能丢失的场景。

### 选型总结

- **首选 Cache Aside**：它是通用性最强、实现最简单的策略，能满足绝大多数业务场景的需求，是事实上的行业标准。
- **追求代码简洁，选择 Read/Write Through**：如果使用了支持该模式的商业缓存产品或中间件，可以极大简化应用层代码，但需接受其性能损耗。
- **追求极致写入性能，选择 Write Back**：适用于写入极其频繁、对延迟极度敏感且能容忍少量数据丢失的场景（如日志、统计计数等）。
- **优化热点数据，选择 Refresh Ahead**：作为 Cache Aside 的一种优化，适用于热点数据明显、不希望因缓存过期引发性能抖动的场景。

## 常见问题

### 缓存雪崩

**核心定义**

在短时间内，因**大规模缓存数据同时失效**（例如，缓存项设置了相同的过期时间），或缓**存服务自身出现故障**（例如，Redis 宕机），导致海量请求无法命中缓存，瞬间全部涌向后端的存储层（如数据库）。

这会造成存储层压力剧增，响应变慢甚至崩溃，从而引发整个服务链路的连锁反应，最终导致系统整体不可用。

**解决方案**

- **过期时间打散**：通过在缓存过期时间上增加一个随机值，避免大量数据在同一时刻集中失效。

- **逻辑过期**：缓存数据永不设置物理过期，仅在值内标记过期状态，由异步线程进行更新，从而根除缓存未命中的问题。

- **高可用部署**：将缓存服务部署为集群模式，避免因单个缓存节点宕机而导致整个缓存服务不可用。

- **分布式锁**：当缓存失效时，通过加锁确保只有一个请求去访问数据库并重建缓存，防止其他请求重复操作。

- **缓存降级**：在流量高峰期或后端服务异常时，若缓存未命中则直接返回预设的默认值，以此保护后端服务。

- **限流与熔断**：通过限制访问后端的请求速率或在后端异常时快速失败，防止存储层被彻底压垮。

### 缓存击穿

**核心定义**

缓存击穿特指**单个热点数据（Hot Key）**的缓存失效，导致海量并发请求在这一瞬间，直接穿透缓存层，全部访问后端的存储层（如数据库），造成其巨大压力。

**与缓存雪崩的区别**

- **缓存雪崩**是“**面**”的问题：由大规模的 key 同时失效或整个缓存服务故障导致。
- **缓存击穿**是“**点**”的问题：仅由单个、但访问量极高的热点 key 失效导致。

因此，缓存击穿可以看作是缓存雪崩的一种特殊情况，但其应对策略更具针对性。

**解决方案**

- **分布式锁**、**逻辑过期**、**缓存降级**：仍可以使用**缓存雪崩**的部分解决方案，来解决**缓存击穿**问题。
- **数据预热**：对于可预知的**热点数据**（如秒杀、新闻头条等），提前将其加载至缓存中，并设置合理的过期策略。

### 缓存穿透

**核心定义**

缓存穿透指大量请求查询一个**确定不存在**的数据（缓存和数据库中均无），导致请求绕过缓存层，直接访问后端存储，造成不必要的负载甚至压垮存储服务。

通常源于恶意攻击或上游业务逻辑错误，或是存储层由于意外情况导致数据丢失。

**与缓存击穿/雪崩的区别**

其核心区别在于：

- **穿透**：查询的数据在**数据库中根本不存在**。
- **击穿**：查询的数据在**数据库中存在**，但缓存恰好失效。
- **雪崩**：**大量不同数据**的缓存同时失效或缓存服务宕机。

**解决方案**

- **缓存空对象**：当存储层确认数据不存在时，将一个代表“空”的占位符缓存起来并设置较短的过期时间，以防后续相同请求再次穿透。

- **布隆过滤器**：在所有合法 key 的基础上构建一个布隆过滤器，并在请求入口处用它快速拦截掉绝大多数对不存在 key 的访问。

## Web 系统缓存层级

### 网络与客户端

**DNS 缓存**

- **位置**: 用户的操作系统、路由器、以及网络运营商（ISP）的各级 DNS 服务器中。
- **缓存内容**: 域名与 IP 地址的映射关系。（示例: `www.google.com` -> `142.250.196.68`）
- **核心价值**: 避免了每次请求都进行耗时的 DNS 递归查询，加速了网络连接的初始建立过程。

**浏览器缓存**

- **位置**: 用户的浏览器应用中，存储于内存或本地硬盘。
- **缓存内容**: 网站的静态资源和部分 API 响应。（示例: CSS 样式表、JS 脚本、Logo 图片、字体文件）
- **核心价值**: 提供最快的加载体验。缓存命中时，页面资源无需通过网络即可加载，极大提升了前端性能并节省了用户带宽。

### 边缘与服务入口

**CDN 缓存**

- **位置**: 全球各地、地理上靠近用户的边缘网络节点服务器上。
- **缓存内容**: 网站的静态资源，也可配置缓存动态页面或 API 响应。（示例: 网站图片、视频流、可被公共访问的文章 API）
- **核心价值**: 通过就近访问原则，显著降低了用户的网络访问延迟（latency），同时作为流量的第一道屏障，为源站服务器分担巨大压力。

**反向代理缓存**

- **位置**: 应用服务器集群的前端入口，通常在 Nginx 等服务器软件中。
- **缓存内容**: 高频访问的动态或静态内容。（示例: 网站首页的渲染结果、热门资讯列表接口）
- **核心价值**: 直接在流量入口处拦截大量重复请求，避免其进入后端应用逻辑，有效降低应用服务器的 CPU 负载。

**API 网关缓存**

- **位置**: 微服务架构的统一 API 入口，位于客户端与具体微服务之间。
- **缓存内容**: 针对特定 API 端点的响应数据。（示例: `GET /api/users/123` 返回的用户基本信息）
- **核心价值**: 专为 API 设计的缓存层，能对下游微服务进行精细化的请求限流与缓存保护，降低了内部服务间的调用开销。

### 应用服务层

**应用本地缓存**

- **位置**: 单个应用服务的进程内存（Heap）之中。
- **缓存内容**: 小体积、低变化、高频访问的数据。（示例: 系统配置项、国家地区代码、数据字典、权限列表）
- **核心价值**: 无任何网络开销的纯内存访问，为应用逻辑提供了极致的读取性能。

**ORM 缓存**

- **位置**: 应用内部的数据访问框架层（如 Hibernate, MyBatis）。
- **缓存内容**: 将数据库行记录映射成的程序对象。（示例: 一个从数据库查询出的 `User` 对象实例）
- **核心价值**: 在代码层面减少对数据库的重复查询，避免了反复创建对象的开销，提升了数据操作效率。

**分布式缓存**

- **位置**: 由多台服务器组成的独立缓存集群（如 Redis, Memcached）。
- **缓存内容**: 需要在多个服务实例间共享的热点业务数据。（示例: 用户登录会话 Session、购物车信息、实时排行榜）
- **核心价值**: 为整个分布式后端系统提供了一个可水平扩展的、高性能的共享数据层，是现代可扩展架构的核心组件。

### 数据与底层系统

**数据库缓存**

- **位置**: 数据库管理系统（DBMS）内部的内存区域。
- **缓存内容**: 查询计划、索引数据、以及从磁盘读取的数据块。（示例: MySQL InnoDB 的 Buffer Pool 中的数据页）
- **核心价值**: 加速 SQL 的解析与执行，通过将磁盘 I/O 转换为内存访问来保障数据库的整体性能。

**操作系统缓存**

- **位置**: 操作系统内核（Kernel）的内存空间中，也称 Page Cache。
- **缓存内容**: 最近被访问过的磁盘文件的数据块。
- **核心价值**: 对上层所有应用（包括数据库）透明地加速文件读写操作，是避免昂贵物理磁盘 I/O 的重要底层机制。

**CPU 缓存**

- **位置**: CPU 物理芯片内部，分为 L1, L2, L3 等多级。
- **缓存内容**: 即将被 CPU 执行的机器指令和需要处理的数据。
- **核心价值**: 速度的终极层级，弥补了 CPU 超高速计算能力与相对较慢的主内存（RAM）之间的巨大速度鸿沟，是所有现代计算机高性能的根本。

## Ref

- <https://zhuanlan.zhihu.com/p/591436083>
- <https://en.wikipedia.org/wiki/Cache_replacement_policies>
