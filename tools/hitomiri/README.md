# 用 HITOMIRI Windows Player 检查谱面还原

这里的工具只负责离线验证。Hephaestus 分析视频时不载入游戏、参考 UGC 或 C2S。使用自己有权使用的素材，并将对照播放器及参考谱面留在本机。

## 准备环境

本次对照以 HITOMIRI 版本 `6ca0b1fb954b2224665ac9eccfdc9bb075913205` 为准。要求 Windows x64、Unity 6000.3.27f2 的 Windows 构建组件、Direct3D 11、CPython 3.13 和 uv。播放器读取本机工程随附的纹理，使用 Built-in 渲染管线。下面的路径对应一套可替换的本机安装。

在 Hephaestus 源码根目录执行。脚本把 Assets、Packages 和 ProjectSettings 复制到新目录，只在副本中加入验证场景和采集入口。目标目录已有 Unity 工程时会停止，避免覆盖上次构建。

~~~powershell
$game = 'D:\orca\workspace\umiunity\codex-game-optimization'
$editor = 'D:\Apps\Unity\Editor\Unity.exe'
$work = Join-Path $PWD '.cache\hitomiri-probe'
$player = .\tools\hitomiri\BuildPlayer.ps1 -Hitomiri $game -Editor $editor -Work $work
uv sync --frozen --link-mode copy --inexact
$py = '.\.venv\Scripts\python.exe'
~~~

## 对照原视频

先导出工程。若已有配套文件，直接将第二条命令的 analysis.json 指向该工程即可。原视频相对位置和 SHA-256 需要匹配。输出目录应是新目录。建议先加 `--stride 15` 快速检查，正式逐帧运行时省略。完整 720p 视频可能产生数 GB 的 PNG。

~~~powershell
& $py -m hephaestus .\reply.mp4 --hitomiri --out .\outputs\probe-reply
& $py -m tools.hitomiri.compare .\outputs\probe-reply\analysis.json --player $player --output .\.cache\reply-proof
~~~

- `requests.json` 保存每次渲染使用的时间、流速和 UGC 路径。
- `frames/capture.json` 记录 Unity、图形设备、管线、帧尺寸、时间和解析到的根对象数量。这里的 traces 包括全部 C 块，含有判定的 AIR-CRUSH。
- `comparison.json` 保存文件哈希、各时间点的像素计数与累计分数。
- `player.log` 记录图形初始化和采集错误。

时刻直接取原视频 PTS。播放器时间等于视频相对时间减去工程的 `timing.origin + timing.lag`。一首曲目使用一个偏移，不做逐帧平移、动态时间规整或按相似度挑帧。用原生 `UgcParser` 解析谱面，从工程目录中的 `Catalog.asset` 读取普通判定窗口。`JudgmentEngine` 以 60 Hz、无按键输入推进，包含未采样的中间时刻。特效时钟与歌曲时间一致，轨道状态也在两个采样点之间逐帧更新，避免编码 PNG 的耗时影响引导线淡出。把地面和 AIR 的判定状态绑定到 `FieldGraphic`，使连续 AIR-CRUSH 的中间判定块也参与绘制。用 `RenderAt` 定位画面，读取 `ReverieCompositor.Framebuffer` 的 1280×720 彩色帧。跳过加载和预热帧。采集用途是检查谱面几何，不覆盖实机输入、判定手感、菜单、完整 HUD 或音频同步验收。

## 比分如何理解

`foreground` 是视频和实机轨道内前景的直接比较。固定透视区域覆盖 16 列，y 从 127 至 649，避开边框和判定线。逐像素比较 RGB 最大值、最小值。最大值至少 55，且极差至少 18 或最小值至少 130，记作候选前景。两边同样做 3×3 开运算。匹配的黑背景不加分。全曲没有该层时分数为 null。

- `dice` 是严格像素重叠率，分子为交集像素数的两倍，分母为两侧前景像素数之和。
- `f1_6` 分别统计预测像素与原视频像素能否在另一边 6 像素以内找到前景，再对精确率和召回率取调和平均。6 像素在判定线附近约为 0.12 列，远端所占比例更大。
- `cyan`、`green` 和 `pink` 只检查颜色区域。一条轨迹可含多种颜色，动作条和 SLIDE 光效也可能重叠。
- 统计时先累加像素，再计算各项分数。亮底 HOLD 会占据很大面积，故需同时检查分层、画面和独立判定指标。单独的前景高分无法证明所有节点和归属都正确。

要比较更小的像素容差，保留原始 PNG 和 comparison.json，可在同一批帧上复算 0 到 6 像素的精确率、召回率及 F1。脚本核对视频 SHA-256、时间、帧数和原测量的两个端点。

~~~powershell
& $py -m tools.hitomiri.tolerance .\.cache\reply-proof .\reply.mp4
~~~

## 按图层定位误差

加 `--layers` 可额外生成 `00000.mask.png` 等差分图。每一帧在完整渲染后分别临时移除 SLIDE、AIR 和装饰线的绘制索引，用最大 RGB 差值作为可见范围，写入红、绿、蓝通道。首帧还会核实恢复绘制索引后得到完全相同的像素。覆盖比较采用大于 32 的差值，包含两侧升空轨迹。

有配对的参考 UGC 时，可以用一次命令提取原帧、渲染两个谱面、测量直接前景和分层。两边采用同一批视频时刻，各自只应用一个固定全局偏移。准备名为 `frames.json` 的 JSON 数组，每个元素为 `[视频相对秒数, "uniform"]`，时间必须是录屏中的实际 PTS。下面假设参考谱面零点在视频第 3.75 秒。使用 PenguinTools 将 C2S 转成参考 UGC 时，请保留原谱时间零点。

~~~powershell
$ref = '.\reference\chart.ugc'
$analysis = '.\outputs\probe-reply\analysis.json'
& $py -m tools.hitomiri.paired $analysis --player $player --schedule .\frames.json --reference $ref --reference-zero 3.75 --output .\.cache\paired-check
~~~

若已有五位序号的相机 PNG、`frames.json` 和两套成对的游戏帧，可直接复算。

~~~powershell
& $py -m tools.hitomiri.measure .\.cache\paired-check\camera .\.cache\paired-check\candidate --reference .\.cache\paired-check\reference --out .\.cache\layers.json
~~~

同一播放器绘制的两张图可以直接比较 SLIDE、AIR 和装饰线的可见形状。没有原谱时只能计算原视频对照和颜色区域诊断。此验证独立于下载器、训练数据和常规桌面入口。

## 按判定点独立复核

若有同一录屏的参考 C2S，使用同一个全局偏移检验导出到工程报告中的量化事件。这里以时间差 20 毫秒以内为匹配条件，按左列、宽度、键型和归属分别计分。结果不计装饰线和 AIR-CRUSH，也不包含导出后手工修改 UGC 的部分。对照之前应确认 `analysis.json` 与 `chart.ugc` 来自同一次导出。

~~~powershell
& $py -m tools.hitomiri.notes $analysis --chart .\reference\chart.c2s --offset 3.75
~~~


## 连续轨迹与越界

使用**标准宽度**导出的工程。HITOMIRI 适配版可能附加收窄亮带的无判定控制点，适合单独看画面。偏移量与逐点检查相同，全曲共用一个值。

~~~powershell
& $py -m tools.hitomiri.trajectories $analysis --chart .\reference\chart.c2s --offset 3.75
~~~

- `slide`、`airslide` 和 `airhold` 按起点、中间点、尾点分段线性插值，计算时间与列位平面的重叠面积。每条线全程只能配对一次，以总交集最大为准，交叉处不能临时换线。`dice` 等于两倍交集除以两边总面积。漏线与多抄都扣分。`over95` 和 `over99` 分别统计单条得分达到 95% 和 99% 的参考轨迹数，分母用 `reference`。
- `center_mae`、`left_mae`、`right_mae` 是匹配段在共同时间范围内的平均列位绝对误差。`height_mae` 用游戏高度单位表示。高度和判定属性单独核对，不计入俯视面积。
- `*_outside` 包括任一时刻越出普通 16 列的整条线，不裁切宽度。`*_endpoints` 同时比对首尾位置、宽度、时间。极短跳变对面积的影响很小，需同时看端点和漏检条数。
- `air_outside_anchor` 和 `air_outside_parent` 统计附着点越界的 AIR，包含箭头。前者要求时间、类型、列位和宽度相符，后者还要求母键类型相符。从场内起飞后越界的长条只计入相应的越界轨迹。
- `airhold_chain` 要求母键类型、列位、宽度、整串判定与控制属性、各点时间一致。各项事件 F1 采用一对一匹配，时间容差为 ±20 毫秒。没有样本时为 `null`。

跨曲汇总时先累加交集、面积或匹配数，再求比值。请分开列出开发回归集、额外留出集和单独挑选的困难片段。帧级的前景相似度与分层得分不能替代这些谱面指标。
