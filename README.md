# Hephaestus 0.5.7

本地 Windows 谱面转录预览版。输入完整的 CHUNITHM 固定视角内录，生成可编辑的 Umiguri Chart v9 草稿及配套音频。日常分析无需游戏目录、网络、显卡或 PyTorch。

**0.5.7 的变化**　当紫色键面在地面、中间和高处的三次曝光都能定位时，程序会用实测时间间隔识别短 AIR-CRUSH 连接。遇到从中央向两边展开的宽色块，还会核对判定计数，再决定是否恢复三条分支。若任一层证据不足，保留原有单键。AIRSLIDE 可以继续使用共用的高处键面作为收尾位置。

**0.5.6 的变化**　对于反复出现的全宽复合键，程序会对齐多次出现的画面，根据黄色 HOLD 两侧露出的范围估计 SLIDE 宽度随时间的变化。青色轨迹和橙色底色无法分离时，保留原判。空中轨迹增加了成对落到 TAP 和四路汇入中央 AIR-CRUSH 的识别。绿色中心线只能约束中心位置，重合处的实际宽度和归属仍需复核。

**0.5.5 的变化**　修正了两条 SLIDE 共用中央尾键后，右边 AIRSLIDE 过早贴边的问题。程序先检查是否存在重合的地面长条，再逐帧跟踪剩余的空中起点。遇到低处连续转向的 AIRSLIDE，会结合每次起飞的位置、动作条高度以及原片的绿色亮线重新划分归属。

对部分长时间贴边的 SLIDE，程序会检查两段之间的蓝线能否连续追踪，保留中间插入的独立短条。对藏在宽 HOLD 上的高速折返，会尝试在多个高度和交替方向上测量。超出画面的高度、被覆盖的键宽以及完全重合的轨迹仍有不确定性，导出前请对照原片复核。

**0.5.4 的变化**　程序会用俯视图里的两条蓝线、键面两端的颜色和连续判定数，区分共用尾键的 SLIDE、叠在 TAP 下方的 SLIDE 和被遮住的 AIRHOLD。中央落点连续出现时，会逐段核对绿线从哪个起点出发。多条 AIRSLIDE 对称展开时，程序同时检查地面的 FLICK、空中的分叉和原始视频中的升降轨迹。

新增对极短 AIRHOLD、无判定的 AIRSLIDE 尾点、分层 HOLD 末端和连续落地再起跳的识别。极短轨迹可能只占一帧，尾点或高度仍须复核。快速 AIR-CRUSH 会额外检查变宽和收窄的紫色键面，减少把地面散键误连成一串的情况。使用新识别功能请从原始内录重新分析。旧工程中的人工修改会随原工程保留。

**0.5.3 的变化**　连续阶梯形 SLIDE 回到同一列时，会结合两次镜像出现的蓝色键面、键间竖直的亮线和后续绿色分叉推测归属。AIRSLIDE 增加了对左右交替升出画面、在高处保持后落到已确认动作条、以及高速展开至宽尾键的识别。高空末端在镜头外，推测高度仍须复核。

程序会将多帧中可见的紫色键面投影到不同高度，估计快速 AIR-CRUSH 的层数、方向和宽度。对首尾重叠的密集段，只有计数和画面能相互印证时才补出连续动作。计数跳变、背景透色或键面被其他长条挡住时仍有漏判和误判的可能。编辑 BPM 时会保留未改动的首拍与偏移精度。

**0.5.2 的变化**　程序能按实测滚速重新展开部分渐变速区间，用可见键面和持续判定还原局部拍速。侧边扇形 SLIDE 逐条保留收尖轨迹，并检查共用尾键上是否还有 AIRSLIDE。SLIDE 俯视校对增加了对反复展开的宽条、左右对称的汇合和中心分叉的处理。多条线在中央完全重合时，程序按每侧的进入顺序推断离开顺序，实际归属仍需检查。遇到停住后反向移动的宽键面，会测量逐帧位移，并把可见的分界、下箭头和分层 AIR-CRUSH 写入局部滚速时间线。

AIRSLIDE 未出现动作条时，程序会检查同列同宽的下一枚地面键，利用绿线消失前后的多帧画面拟合升降轨迹。判定数不变的尾点按无判定控制点导出。旧工程保留原标记，从视频重新分析才能使用新加入的逐帧识别。

**0.5.1 的变化**　修正宽 SLIDE 高亮时被误收窄、同一对起尾点之间多出第三条连接、AIRSLIDE 升出视野时漏掉重叠层等问题。程序会核对判定计数在起飞前、升空期间和结束后的变化。对于一串逐次收尾的高速 SLIDE，程序会回读原始帧，拟合局部滚速、每个尾键的列位和 AIR 方向。若有可定位的紫色判定块，则一并写入同一条变速时间线。

只有拍格稳定且使用自动定时的录屏才会额外校正约 2 至 3 毫秒的键面抖动。越界键面继续按观测时刻处理。没有 HUD 计数、视频高度裁切、局部倒速、持续遮挡或瞬间折返时，仍可能少抄或多抄。判定总数吻合也需要核对中间键归属和空中高度。

**0.5.0 的变化**　程序把多帧内录展开为时间和列位组成的俯视图。先定位 SLIDE、AIRSLIDE 和 AIRHOLD 的起点、动作和尾点，再检查中心线、宽度和中间键归属。两条线相交时会比较整段走向。对部分极快的折返，会回读对应视频帧，单独测量绿色亮线所在平面。判定计数清楚时还会辅助判断重合条数。

**检查越界**　中栏选择“48 列越界轨迹”。淡紫色边界之间是普通 16 列，左边 16 列和右边 16 列是扩展区。新分析若在两侧检测到候选键面，还会提供“48 列地面校对”和“48 列空中校对”。底图只在有越界证据的时间段扩展。左侧角色栏遮挡或画面外的部分可能没有像素，跨出画面的分支仍需核实。

**保留旧工程**　0.4、0.5.0、0.5.1、0.5.2、0.5.3、0.5.4、0.5.5 和 0.5.6 工程可直接打开。要使用新键面检测、录屏位移校正、重叠层数和扩展底图，请重新拖入原始视频。程序会保留已有目录。

**0.4.0 的变化**　新增三个小型 ONNX 模型，分别定位 SLIDE、地面装饰线和两侧装饰线。程序利用多帧运动恢复部分被遮盖的长条、宽弧线、高速交叉、升空轨迹、彩色扇形线和紫色 AIR-CRUSH。线条形状、角度和判定归属仍可分别出错，导出前请查看待复核列表。

**在 HITOMIRI 对照**　重新分析视频，在中栏选“识别轨迹”，保留“装饰线”和“AIR-CRUSH”，确认“HITOMIRI 箭头”和“收窄 AIR 亮带”已勾选后导出。桌面版首次导入视频时，若末段 HUD 读到 MISS 且没有读到 JC 或 ATTACK 得分，会自动勾选可用的渲染选项。未读到的计数按零处理，这一步可能误判，随时可以关闭。打开保存的工程会尊重原来的设置。游戏中采用与内录相同的流速和镜像。没有可靠的动画周期时，同步选项不可用。命令行新分析默认关闭同步。启用后主时间线驱动箭头动画，普通音符使用独立时间线，游戏里依赖主滚动的其他视觉效果也可能变化。“收窄 AIR 亮带”用于模拟确认视频的无输入外观。HITOMIRI 仍会在 AIR-SLIDE 经过判定线后绘制亮带，程序会在较长的段落插入无判定控制点，并按中心位置将中途控制点的宽度调整为 0 或 1。真实判定和尾点的时刻、列宽与高度不变。补入的控制点在工程中标有 `render_only`。希望保留原始宽度时，关闭这项并导出另一份。各项选择会保存在新工程中。

**0.3.0 的变化**　高密度 SLIDE 会在多帧键面和 HUD 计数都支持时拆分重合的判定。AIR-SLIDE 现在会估计起点、动作条和途中控制点的高度。选中节点可以回到所属 SLIDE 的起点，选中 AIR-SLIDE 可以逐点改高度。

**0.3.1 的变化**　两条 SLIDE 暂时共用中间键、随后分开收尾时，会检查两侧连线，减少后半段错接。若它们长期重合，还需两条独立的来线和局部判定数支持，才会恢复双重判定。同一节点有多个起点时，点击“定位起点”可选择任意一条轨迹复核。

**升级与重开工程**　拖入原视频会使用新模型重新识别。打开旧工程会保留原来保存的标记，按新规则重新连接，不会覆盖手工修改。导出会另建目录。

## 桌面操作

1. 保持 Hephaestus.exe 和 _internal 文件夹在一起，运行程序。拖入单曲 MP4 或选择已保存的 analysis.json。建议使用 16:9、720p 以上、镜像 OFF、全轨与右上角曲名栏完整的确认视频。
2. 左边是原视频和标记列表。点击待复核事项可跳到相应时刻。底部波形可拖动，播放可切换正常速度和半速。键音校对只播放识别出的地面起点，不模拟整套游戏判定音。
3. 中间轨道按时间从上往下展开。“地面与识别”显示原始键面。“空中投影”叠加绿色虚线。“识别轨迹”按写入 UGC 的 tick 画出蓝色 SLIDE、橙色 HOLD、绿色 AIR 及粉色动作条，圆点表示无判定控制点。单击键框选中，单击左侧时间尺跳转，双击空白处添加 TAP。滚轮移动时间，Ctrl 加滚轮缩放。选中 SLIDE 节点后，浅黄色表示相关轨迹。点击“定位起点”回看归属。重复点选同一位置可切换重合的独立标记。
   - “俯视校对”将导出 SLIDE 的中心和左右边界叠在原片展开图上。“48 列空中校对”使用高度 5 的亮线平面。升降时存在视差，可结合左侧视频与高度标记复核。
   - 彩色细线表示无判定装饰线，紫色横条表示推测的 AIR-CRUSH 判定块。轨道预览按时间和横向位置展开，同一位置的不同高度会重叠。两项均可独立关闭，原识别记录仍保留在工程里。`traces` 保存无判定线，`crushes` 保存离散动作，`crush_runs` 保存连续段的首尾和间隔数。界面目前按整层开关，不提供单条装饰线或单块 AIR-CRUSH 的编辑。
4. 在右侧修正键型、左列、宽度、过线时间和 AIR，按“应用修改”保存当前标记。普通区域左列从 0 起，可输入 −16 到 31，宽度 1 至 16，右端不得超过 32。选中越界键时中栏自动切换到宽视图。长条用头、节点和尾标记重建。附在长条上的 AIR 放在尾部。修改后旧连线会清空，点击“重新检查连接”或导出可刷新。
   - AIR-SLIDE 在右侧显示“高度节点”和“AIR 高度”。选择起点、判定或控制节点，按 0.05 级修改。高度 1 贴地，高度 5 是常规高度。每改一个节点，点击“应用修改”，要继续编辑路径上的其他点，先点“重新检查连接”。
   - 修改起点时刻、键型或列位会清除原节点的手动高度修正。若新轨迹中缺少原节点，复核列表会提示。尚未连成轨迹的普通箭头仅能修改方向，单独改变高度不会补出动作。
5. 检查标题、难度和等级。谱面定数只在有证据时填写。偏移单位为毫秒，正值表示视觉过线比对应音频拍点更晚。首拍是任意一个已知小节首拍的过线时刻。
6. 点击“导出 UGC”选择上级目录。程序会新建带时间戳的文件夹。Ctrl+O 打开，Ctrl+S 导出，Ctrl+Z 撤销标记修改。视频播放区可用空格和左右方向键。

| 文件 | 用途 |
| --- | --- |
| chart.ugc | UGC v9 草稿。需保留同目录的音频。 |
| audio.wav | 48 kHz 双声道内录混音，必要时衰减并在前方补静音。保留预备拍和录制时混入的音效。无音轨时省略。 |
| analysis.json | 原视频相对路径、哈希、识别字段、标记、节点、诊断和复核事项。 |
| track.png | 地面和标准 AIR 高度的展开缓存。与工程文件一起保留。 |
| motion.npz | 多帧色彩、判定计数和可选的两侧展开底图。重开工程需保留此文件。 |

橙色空中线表示程序从同一可见键尾识别出多条独立轨迹，推测它们各有一个重合的地面键。请在待复核列表里检查这些位置。工程用 `inferred_parent` 标记额外的地面键，用 `inferred_duration` 标记依据空中轨迹与重合 TAP 或 EX 推测的极短 SLIDE。极短 SLIDE 的时长采用约 3.3 毫秒的近似值。`stream` 记录有明确归属的重合路径，`marker_ids` 将输出事件对应到标记列表下标。`air_height` 与 `air_path` 内的 `height` 使用 UGC 原生整数，显示高度为 `1 + 数值 / 20`。`height_edits` 保存人工修正，`control` 为 true 的 AIR 节点没有判定。`shared_steps` 表示多条轨迹共用一个或多个中间键。复核这类段落时，留意两条路径分开后各自的左右位置。

推测出的极短 SLIDE 与紧接的 AIR 节点各保留至少 5 个 UGC tick，对应 PenguinTools 默认 384 分辨率下的一个 C2S 时间单位。低 BPM 时，这会让推测的时间略长于画面估计。

只使用谱面时复制 UGC 和 WAV 即可。要再次编辑，请保持工程与原始视频的相对位置不变。重新打开工程时会检查原视频哈希。修改并导出另存为新版本。

## 能力边界

- 适用于与样片相同的 HUD 和 16 列视角，重点测试了 8.0 与 9.0 两个速度。OCR 有可能漏掉标点、空格、加号、特殊字形和滚动标题的一部分。
- 以主 BPM 和 4/4 建立基础拍格。遇到连续变速的重叠 SLIDE 时，程序会重新测量每两帧之间的位移，用校正后的俯视图分开交叉、跳列和弯曲轨迹。如果两段各自测出的拍速一致，且两段之间至少有 24 个独立键面时刻，其中超过 71% 与新拍格相差不到 3 毫秒，吻合率比主 BPM 提高超过 25 个百分点，自动定时可把这段局部 BPM 写入 UGC。在“节拍与对齐”里关闭“采用检测到的局部 BPM”可恢复恒定拍速。手动调整主 BPM 也会关闭该选项。
- 能从持续慢速滚动的密集线条图案测出前后两处速度变化时，程序给图案及配套 AIR 分配局部时间线。部分瞬间加速段也会按局部位移拟合时间线。周期性重影会触发第二次视频展开，单次丢帧以局部位移和节拍证据校正。手动覆盖 BPM 只改拍格。低小节吻合率通常需要重点复核。
- SLIDE 会追踪中心线与宽度，区分判定点、控制点、无中心线、共用首尾和部分分叉。孤立端点、遮住的中间键和长条头需要人工检查。若无对应尾键，优先保留可见部分。
- SLIDE 的判定、间距与重复数量以实际画面为依据。高密度区还会读取顶部 MISS 变化，在局部正反滚动使展开图重合时回看原视频。计数模糊、录屏经过剪辑、实际游玩或 HUD 不同的情况下，可能跳过这些补全。切勿用最后的总数判断节点归属。
- AIR 支持六种方向、AIR-HOLD、AIR-SLIDE，能恢复部分离地、落地、扇形、平行多高度、弧线和无判定收尾。常规高度 5 对应 UGC 原生值 80，编码为 `28`。高度 1 对应 `00`。高度识别重点覆盖 1 至 11 左右，超出画面、无色带支撑的瞬间跳变和完全重合的轨迹仍需人工检查。手动输入范围由两位 Base36 编码限定。
- 同一位置的 EX 与普通长条叠在一起时，PenguinTools 转成 C2S 可能把独立 EX 当成长条特效。程序会提示并在工程中标为 `ex_overlap`，保留原识别类型。
- 普通装饰线以零密度的 UGC v9 `C` 块导出。紫色 AIR-CRUSH 有稳定连接线和重复间隔时，按连续段落与判定间隔编码。其余按可见块单独写出，每块只触发一次。严重重叠时可能漏层、拆错列宽或误判，原始判定间隔和控制点分组未必能恢复。漂浮到镜头前的大片遮罩、自由空间文字和被其他效果遮住的细线仍是弱项。
- 检测到轨道外的判定键、AIR 动作或装饰线时按需要启用 `EXFIELD`。单纯越界的无判定 SLIDE 或 AIRSLIDE 控制点也保留扩展坐标。隐藏分支、窄 DAMAGE 键、非标准高度、极短折返、复杂 BPM 和速度事件仍需人工复核。EX 方向使用默认 U，FLICK 自动方向使用 A。镜像录屏按所见方向输出。
- 所有结果标为 review。端点数量、视频末段 MISS 和原谱总判定是不同统计。DAMAGE 可能产生 JC。没有原谱就不能从计数相等推导准确率。
- 有些软件回存普通难度时只由 @CONST 重建 @LEVEL。未知定数保留为空，原导出的显示等级应单独保留。

## 命令行与实机对照

在解压目录运行下面的命令，或双击 Hephaestus.exe 使用桌面界面。输出必须指向新目录或空目录。

~~~powershell
$exe = '.\Hephaestus.exe'
& $exe --cli .\reply.mp4 --hitomiri --out .\reply-review
~~~

`--hitomiri` 同时启用两个渲染选项。加 `--keep-air-width` 可保留原来推测的 AIR-SLIDE 宽度。直接转录原视频时，省略 `--hitomiri` 则使用常规输出。加 `--no-traces` 跳过无判定装饰线，加 `--no-crush` 跳过紫色判定块。命令行重开工程会沿用已保存的开关。Windows 图形版用 Start-Process 加 -Wait 可等待命令结束。

源码中的 `tools/hitomiri/README.md` 说明如何从自己的 HITOMIRI 工程构建隔离的 Windows 对照播放器，并按原视频帧时间测量轨道前景重合度。软件运行时不调用这个播放器。

## 从源码运行

在项目根目录使用 CPython 3.13 和 uv。首次同步需要网络，后续本地转录不联网。

~~~powershell
uv sync --frozen --group media --link-mode copy
$py = '.\.venv\Scripts\python.exe'
& $py -m hephaestus
& $py -m hephaestus .\reply.mp4 --hitomiri
& $py -m hephaestus .\reply.mp4 --bpm 170 --lag-ms 55 --out .\outputs\manual-check
& $py -m pytest -q
.\build.ps1
~~~

构建结果位于 `dist/v0.5.7/Hephaestus/`。命令行可用 --validator 指向 PenguinTools.CLI.exe，或让程序在 PATH 中查找。程序通过 chart inspect 检查 v9、音频和配对诊断。未配置时 analysis.json 中的 validation 为 null。PenguinTools CLI 不随桌面程序分发。

## 素材和开发工具

下载工具使用配对清单与已核实的公开转载地址。优先取 720p AVC 和 AAC。保留未完成的下载，跳过已校验的同尺寸成片。默认不读取账号 Cookie。出现登录验证或限流后，本轮停止向相应平台继续请求。自动模式存在未取得项目时返回 2，已成功的数据保留。公开可见不代表已取得训练或再分发许可。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$opt = 'D:\Game\CHUNITHM Mate\bin\option'
& $py tools\acquire.py --source mirror
& $py tools\acquire.py --source mirror --manifest tools\supplement.json --out data\supplement
& $py tools\acquire.py --source auto --ref C02 C04 --speed 9
& $py tools\check_sources.py --option $opt
& $py tools\check_sources.py --option $opt --manifest tools\supplement.json --videos data\supplement
& $py -m tools.audit --option $opt
& $py tools\acquire.py --source mirror --manifest tools\motion.json --mirrors tools\motion_mirrors.json --out data\motion
& $py tools\check_sources.py --option $opt --manifest tools\motion.json --videos data\motion
& $py -m tools.audit --option $opt --motion
& $py tools\acquire.py --source mirror --manifest tools\pcheck.json --mirrors tools\pcheck_mirrors.json --out data\pcheck
& $py tools\check_sources.py --option $opt --manifest tools\pcheck.json --videos data\pcheck
& $py -m tools.audit --option $opt --pcheck
& $py tools\acquire.py --source mirror --manifest tools\alt.json --mirrors tools\alt_mirrors.json --out data\alt
& $py tools\check_sources.py --option $opt --manifest tools\alt.json --videos data\alt
& $py -m tools.audit --option $opt --alt
~~~

原配对表默认读取 outputs 下的 Hephaestus-MATE-pairs.json。data/videos、data/supplement、data/motion 分别保存核心、补充和密集场景视频。每个目录的 index.json 记录文件、尺寸和哈希，matches.json 记录与公开视频预览的比对。原素材汇总在 data/recordings.json，追加的 13 条素材列在 data/motion/recordings.json，后续 6 条关联复验视频列在 data/pcheck/recordings.json。新增的 60 条视频列在 data/alt/recordings.json。预览图比对不通过的条目会保留 review 状态。M03、M06、M08、N02 经人工查看曲名和难度类别并核对总数。M03、M08、N02 的视频显示等级与预览图不同，分数另列剔除这些低预览相似度样本后的结果。

## 训练与评测

用本机 C2S 标注同曲内录。原有边缘模型、地面键、箭头和标准动作条模型继续使用。新增的两个 CPU 模型根据多帧投影估计动作条和起始高度。HUD 字形分类器负责读取连续计数。模型以 NumPy 权重和 ONNX 随程序提供。仅训练和评分工具读取参考谱面。使用自有或获授权素材，保持游戏安装目录只读。

~~~powershell
uv sync --frozen --group media --group train --link-mode copy
$py = '.\.venv\Scripts\python.exe'
$opt = 'D:\Game\CHUNITHM Mate\bin\option'
foreach ($split in @('train_candidate','holdout','supplement','motion','pcheck','alt')) {
    & $py -m tools.prepare --split $split --depth --workers 2
}
& $py -m tools.train_vision --option $opt --output .cache\trained
& $py -m tools.train_depth --option $opt --out .cache\trained
& $py -m tools.train_counter --out .cache\trained
foreach ($split in @('train','development','motion_dev','holdout','reserve','confirmation','pcheck','height_dev','height_check','step_check','height_final','step_final','step_transfer')) {
    & $py -m tools.evaluate --option $opt --split $split --output "data\check-$split.json"
}
~~~

0.4.0 的模型可通过 `& $py -m tools.train_geometry --option-root $opt --data data --out .cache\geometry-models` 单独训练。先安装 train 依赖组。`tools/geometry_samples.json` 固定视频和谱面的相对路径、SHA-256、流速与对齐量。需要自行准备有使用权的本地素材。两个装饰线模型使用 12 段录屏，每段按时间切分留出片段。SLIDE 模型使用 24 段训练和另外 4 段选轮次。训练脚本默认训练三项，也可指定 `--model ribbon`、`--model ground` 或 `--model side`。训练缓存占用数 GB。不随可执行程序分发参考谱或录屏。

0.5.0 的附加训练用 `tools/trajectory_samples.json` 固定素材版本，68 首训练、9 首选择轮次。地面和空中轮廓、重叠层数、立体 AIR 证据、静止 AIR 键型使用 ONNX。连接排序使用 NumPy 权重。训练需要本机的对应内录、谱面和 train 依赖组，运行转录器只需随附权重。按需执行，缓存可能达到数十 GB。

~~~powershell
foreach ($task in @('train_steady','train_profiles','train_junctions','train_multiplicity','train_volume')) {
    & $py -m "tools.$task" --option-root $opt --data data --out .cache\trajectory-models
    if ($LASTEXITCODE) { throw "Training failed for $task" }
}
~~~

导出 UGC 后，可用 `tools.hitomiri.trajectories` 对照一份独立 C2S。请使用常规宽度的导出和该视频对应的全局偏移。评分包含整条轨迹覆盖、越界范围、起尾点、AIRHOLD 动作链和高度误差。具体定义见 [实机对照说明](tools/hitomiri/README.md)。

原有训练脚本默认将新权重写到 .cache/trained，评测默认使用 hephaestus/models 的随附权重。只训练一项时加 `--model caps`、`--model arrows` 或 `--model bars`。已有的边缘模型用于生成候选，不必重新训练。旧工具 `tools.train` 会覆盖旧的 NumPy 模型，且训练集合可能随素材核验结果改变。

`hephaestus/models/vision.json` 列出各组编号。原模型使用 28 段录屏，其中 26 段用于地面键。高度模型按 `hephaestus/models/height.json` 使用 28 段训练及 9 段验证。两种 HUD 字形样本来自 L01 和 L02，裁剪索引为 `tools/hud_digits.json`，对应当前采样规则和素材版本。推理只读取原视频与随附的模型。

以下是 0.3.x 识别模型及此前回归报告使用的分组。0.4.0 的渲染测试重新按几何场景抽样，不沿用这些分组的独立性声明。

- 早期 58 段及 `height_dev` 的 8 段是开发和回归数据，可能参与过训练或规则调整。
- `height_check` 与 `step_check` 的 16 段用于首轮盲测，之后已用于误差分析和改进。发布报告保留首轮结果。
- `height_final` 和 `step_final` 各 12 段用于第二轮独立验证。随后根据 `step_final` 里的回退修改了 SLIDE 归属，当前该组计入回归。AIR 高度模型保持固定。
- 第三轮 SLIDE 验证使用按中间键数量选出的 `step_transfer` 组 12 段。预览图自动匹配的 11 段与含 N02 的全组结果分别统计。根据 N05 暴露的连锁错误，已移除通用连线对局部宽度与间隔的额外加分。该组现在用于回归，报告也保留修改前的独立分数。
- AIR 验证使用 `height_final` 组 12 段。未用这组的参考标签训练或调整识别规则。上述两组与其他 94 段录屏按歌曲隔离。

每段视频仅估计一次与参考谱面的全局时差。先识别再评分，时间容差 ±20 毫秒，每个判定最多匹配一次。上述旧版评测在节拍量化前计分。0.4.0 发布报告另按实际导出的 tick 检查。

| 指标 | 匹配条件 |
| --- | --- |
| slide_step_position | 中间键时间、左列和宽度 |
| slide_owner | 上一行全部条件，加所属 SLIDE 起点的时间、左列和宽度 |
| slide_step | 在 slide_owner 基础上还要求普通或 EX 类型正确 |
| slide_chain | 至少一个中间键的 SLIDE，要求首尾及全部判定顺序、时间、列宽和头类型正确 |
| slide_shape | 首尾准确，沿途取 16 个位置，左右边界误差的较大值平均不超过 1 列 |
| alt_action | 只统计高度不为 5 的动作判定，要求位置、时间、宽度匹配，高度误差不超过 0.25 |
| alt_linked | 在 alt_action 基础上再检查所属 AIR 起点的时间、左列、宽度 |
| alt_profile | 含非标准高度的轨迹，要求首尾的时间、位置、宽度和高度，以及收尾判定类型正确。中间 16 个采样点平均高度误差不超过 0.75 |
| all_action_height | 常规高度与非标准高度的全部 AIR 动作，按位置、时间、宽度和高度评分 |

命令行输出的是待校对的草稿。与参考谱面的匹配、文件经 PenguinTools 往返是否保留节点，以及游戏实际播放是三项不同检查。
