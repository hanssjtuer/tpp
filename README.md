# tpp

C++ 主流程：**每次重新区域生长 → 标签补全 → 条带生成 → SR 联合拟合与模型选择 → 横截面 → 外法向射线相交过滤 → 相邻截面投票 → 焊接点、连线与接近方向**。
SR 使用完整支撑三角面和全部候选模型，初筛最多 30 次迭代，精修最多 90 次。`visualize.py` 仅用于显示。

## 编译与运行

需要 C++17、CMake ≥ 3.16 和 PCL ≥ 1.14（`libpcl-dev`）。

```bash
cd /home/matrix/SingTrixAI/tpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2

./build/region_growing_segmentation
./build/band_regions
./build/joint_band_fit
./build/fold_sections
./build/weld_continuity
```

每次从区域生长开始，即使已有标签也重新生成。
默认模型：`/home/matrix/SingTrixAI/bbairobot/build/scandata-evaluation/part/part-original-base.ply`。
条带、SR 拟合和横截面使用原始三角网格和本次的完整顶点标签。
标签会校验顶点数量、顺序、坐标和法向；缺失、未补全或不匹配时直接报错。

自定义输入和输出：

```bash
./build/region_growing_segmentation model.ply output/segmented.ply output/model.labels
./build/band_regions model.ply output/model_bands output/model.labels
./build/joint_band_fit output/model_bands output/model_sections model.ply output/model.labels
./build/fold_sections output/model_sections model.ply output/model.labels
./build/weld_continuity output/model_sections model.ply output/model.labels
```

## SR 拟合性能

PCL 的编译配置启用了 OpenMP。默认按 CPU 并发数处理条带，超过 2 个条带线程时将 Eigen 内部线程设为 1，
只在条带这一层并行，避免矩阵内部线程叠加。保留完整支撑三角面、全部 20 个候选模型、30 次初筛和 90 次精修，没有降采样或减少模型。

加速措施（全部不改变数学结果）：

- **梯度**：中心参数只通过纵向基函数列 `B(:,a)` 进入特征，梯度改为先算共享因子再乘 `B`，
  不再为每个参数构造稠密 n×f 雅可比矩阵（k=8 时原来是 O(n·k²·f)）。与旧实现对比的相对差约 1e-15，与数值梯度一致。
- **正规方程**：按 `sqrt(w)` 缩放行后用对称 rank update 求 Gram 矩阵；模型秩改为对 QR 的 p×p 上三角因子做 SVD（奇异值与设计矩阵相同）。
- **精修接续初筛**：L-BFGS 状态（x、梯度、历史）完整保存，精修从第 30 次迭代处继续，迭代序列与从头运行 90 次完全相同。
- **调度**：条带按面数从大到小开始；每个候选模型的每个初值是一个独立任务，
  没有条带可取的线程会帮助仍在运行的条带完成这些任务，不额外创建线程。并行与单线程输出逐字节一致。

示例零件（52k 顶点，40 条带，28 线程）：SR 由 1.3 秒降为 0.5 秒；单线程由 5.7 秒降为 1.9 秒；
所有条带选出的模型族和基数与旧实现一致。`summary.json` 保存实际线程数、初筛及精修次数；程序每 5 秒打印进度。

`SR_FIT_JOBS` 可指定条带线程数。设为 1 或 2 时保留 Eigen 内部并行，作为旧线程策略的复查方式。

## 横截面的范围

条带的两个面片标签用于 SR 拟合和记录截面侧别。**横截面在原始网格上继续追踪，可以经过第三个及其他面片标签。**

切面经过 SR 在原网格上提取的过渡中心，法向使用 SR 中心线的局部三次最小二乘导数。
从采样点的来源三角面出发，沿切平面与网格的交线追踪，每侧默认最多 **10 mm 轮廓弧长**。
这个范围是沿截面轮廓的距离，不是只搜索 band 内顶点，也不是一个欧氏球内所有独立曲线的集合。
附近但与当前截面不连通的薄片不会混入；边界、非流形或歧义连接会记录在状态表中。

所有经过的面片都可以参与截面。两个标签的支撑长度只作统计，不作为截面有效性的门槛。
线段侧别：`a`、`b` 是原面片对，`u` 是两者的混合过渡，`o` 是涉及其他标签的面片；
每段另存来源三角面的三个实际标签。

## 横截面特征过滤

`weld_continuity` 检查两侧**外法向射线是否正向相交**，再通过相邻截面投票。已取消 135° 开口角门槛。
设过渡区沿截面弧长为 `[sL, sR]`，仍在边界外 **h～2h** 测量：左侧 `[sL-2h, sL-h]`，右侧 `[sR+h, sR+2h]`。
每个区间的弧长中点是射线起点 `pL`、`pR`（位于原始截面轮廓），区间内原网格外法向按弧长加权平均，
再投影到截面平面并归一化，得到 `nL`、`nR`。实际求解：

```text
pL + tL*nL = pR + tR*nR
```

只有唯一可靠交点且 **`0 < tL ≤ 0.10 m`、`0 < tR ≤ 0.10 m`** 才保留：两侧各自到交点的距离都不能超过 10 cm（包含边界）。普通凹槽两侧外法向朝向同一侧空间，正向相交；
外棱通常只有向后延长才相交，不能通过。相同的法向方向从不同位置出发也可能给出不同结论，因此使用带起点的射线。
平行、反平行（包括重合但交点不唯一）、两侧支撑不足、法向不可靠或交点只在一条射线反方向时排除。
数值保护仅使用归一化射线叉积的 `1e-8` 下限，以及相对局部长度的交点残差和正向距离容差；没有新的开口角筛选阈值。
交点超出任一侧 10 cm 范围时排除，原因记为 `normal_intersection_beyond_10cm`。距离和交点仍保存在诊断表中。
原始法向必须朝向材料外侧；若输入法向朝向错误，此判断也会受到影响。投影法向不等同于验证整个射线路径均在空气中。

单个截面的法向会受网格不规则的影响，因此逐截面判断之后再加一次**相邻截面投票**：
同一条带、同一曲线上前后各 2 个站点的截面与自身一起投票。**所有截面都计票**，包括因开口过平、拟合法向与网格不符或外棱而被排除的截面；
否则一个孤立的误判站点在周围都被排除时会以 1/1 通过，形成只有一两个点的“路径”。通过的不足半数时，该特征被排除。
投票只做排除，不会把逐截面被排除的特征重新加回。票数记录在 `section_candidates.csv` 的 `vote_support`、`vote_total` 两列。

此前未限制交点距离的结果保存在 `output/sr_normals_unlimited/`，对应 3309 个截面，当时还包含全局关联得到的 67 条候选焊缝。
10 cm 限制后排除 117 个超距特征，保留 4505 个特征、3235 个截面。
保留特征的最大射线距离为 99.958 mm。SR 2.54 秒，全流程 6.85 秒；5 项测试通过。
加入相邻截面投票后，再排除 77 个特征，保留 4428 个特征、3177 个截面，即 4428 个焊接点，就近连接成 142 条线，其中 8 条为闭合环；`weld_continuity` 约 1.0 秒。
完整统计见 `output/normal_ray_10cm_validation.json`。

一个截面可以有多个转折特征：只输出两侧外法向正向相交且通过投票的特征。
SR 中心只用于放置切面，不作为焊缝坐标。焊接点始终取自原轮廓节点，保留切面和来源三角面。

## 焊接点、焊接路径和方向

**焊接点和法向来自 SR 拟合结果，并修正到真实网格上**（`srFeature`）。每个站点一个焊接点，即该截面自身的焊缝：

1. `joint_band_fit` 在每个站点计算所选模型（sharp / round）两侧的拟合法向轴，写入 `section_stations.csv`
   的 `sr_normal_a_*`、`sr_normal_b_*`。拟合使用不含符号的法向张量（5 分量），所以只得到轴线方向。
2. 定向：把两条拟合法向轴分别匹配到截面轮廓两侧 h～2h 窗口内的网格法向，并取网格法向的外侧符号。
   任一侧与网格法向夹角超过 45° 时，说明该模型不能描述此截面，排除（原因 `sr_normals_do_not_match_mesh`）。
3. 两侧平面线：在 SR 中心两侧 [h, 4h] 的轮廓段中，取网格法向与拟合法向相差 15° 以内的段作为平面部分，
   沿拟合法向的偏移取长度加权中位数。方向来自拟合，所以平面线是直的，不受局部网格噪声影响。
   两侧拟合法向夹角小于 25°（`kMinCornerAngleDeg`）时，两侧实际是同一个面，没有焊缝，排除（原因 `flank_normals_nearly_parallel`）：
   近乎平坦处几度的噪声就能决定射线正向还是反向相交。
4. 角点：两条平面线在截面平面内的交点 `sr_corner`。尖角时它就在网格上；圆角或倒角时它在过渡面后面。
5. 修正到网格：从角点沿焊缝法向（两侧拟合法向的角平分线）找与截面轮廓的最近交点（SR 中心 4h 范围内），
   得到真实网格上的点及其来源三角面；没有交点时取最近的轮廓点。`snap_distance` 是沿法向的移动距离。

凹槽判断仍是两侧外法向射线正向相交（10 cm 内），射线从轮廓上的 h～2h 窗口出发，但方向用拟合法向；之后照常做相邻截面投票。
旧的轮廓转角检测 `features` 仍保留在库中和测试里，主流程不再使用。

示例零件上与轮廓转角版本相比：同一截面的焊接点位置中位差 0.17～0.25 mm，法向中位差 1.4～2.7°；
主路径上相邻点的最大法向变化由 16° 降到 2.5°。`snap_distance` 中位数 0.5～0.8 mm。
在焊缝形状沿线快速变化的地方（例如开口角从约 170° 变到 90°），整条带只拟合一个光滑模型，路径会在那里断开。

碎段清理（25° 开口下限、所有截面参与投票、3 mm 最短路径）后：零件 T 由 14 条路径变为 5 条（110、110、8、6、5 点），
P2 由 27 条变为 10 条，不再有 1～4 个点的路径。剩下的短路径都是 26°～95° 的真实转角，只在焊缝变浅或法向转过 45° 处与主路径分开。
被排除的站点中，`sr_normals_do_not_match_mesh` 多出现在台阶状截面：两侧平面之间夹着约 4 mm 宽的第三个面，
两平面模型不能描述它，SR 拟合结果本身不受这些过滤影响。

焊接路径（`buildWeldPaths`）：

1. 每条 SR 曲线上的点按站点顺序排列，不再用三维最近邻猜测前后关系；缺失超过 3 个站点、距离超过搜索半径（八倍典型尺度）
   或焊缝法向相差超过 45° 时断开。
2. 条带有重叠，两条曲线可能描述同一条焊缝。长的段优先保留，短段中与已保留点距离在一个特征尺度内、切向相差小于 30°
   且法向一致的点视为重复轨迹并去除。
3. 段与段首尾相接：间隙在搜索半径内、连接方向与两段的行进方向都在 45° 内、焊缝法向相差不超过 45° 时，按间隙从小到大连接。
   首尾按同样条件相接的路径标记为闭合。
4. 弧长短于 5 个站距（3 mm）的路径被删除（`short_path_points_dropped`）：这种碎段是噪声或拟合失效处的残留，不是焊缝。
5. 方向：切向取 SR 截面轴并按行进方向定号，法向取两侧外法向的角平分线；两者沿弧长做高斯平滑（σ = 2 个站距），
   再正交化，得到右手坐标系。

`welds_points.csv` 每行一个焊接点，按路径和行进顺序排列：

- `weld`、`sequence`、`closed`：路径编号（按点数从多到少）、路径内顺序、是否闭合。
- `x,y,z`：截面轮廓上凹谷特征的中心节点（原网格上的点，不做平滑）。
- `tangent`：行进方向。
- `normal`：焊缝外法向（两侧外法向的角平分线），由凹谷底部指向外部；焊枪轴线沿 `-normal` 指向焊缝。
- `binormal`：`tangent × normal`。三者为单位正交右手系，可直接作为工具坐标。
- `surface_normal`：来源三角面顶点法向平均，仅作诊断；在尖角处它会落在任一侧平面上，不能作为焊枪方向。
- `sr_corner`、`snap_distance`：SR 两侧平面线的交点，以及焊接点相对它沿法向的距离。

两个向量都依赖输入法向朝向正确。几何凹谷并不能单独证明该处实际需要焊接。

3D 显示文件：

- `welds_lines.ply`：路径上相邻焊接点的连线，绿色；闭合路径首尾相连。
- `welds_arrows.ply`：沿路径每隔一段距离画一个 `normal` 方向的橙色平面箭头，箭头平面由 `normal` 和 `tangent` 确定。

## 3D 查看

显示工具需要 Python、`open3d`、`numpy`：

```bash
python3 -m pip install open3d numpy

# 原模型 + SR 中心线
python3 visualize.py output/sr_cpp_fit/reference_lines.ply --context --line-width 3

# 原模型 + 完整横截面
python3 visualize.py output/sr_cpp_fit/sections_lines.ply --context --line-width 2

# 原模型 + 法向射线过滤后保留的横截面
python3 visualize.py output/sr_cpp_fit/sections_normal_filtered_lines.ply --context --line-width 2

# 原模型 + 焊接点之间的连线（绿色）
python3 visualize.py output/sr_cpp_fit/welds_lines.ply --context --line-width 3

# 原模型 + 焊缝法向的平面箭头（橙色）
python3 visualize.py output/sr_cpp_fit/welds_arrows.ply --context --line-width 3

# 分割着色模型
python3 visualize.py output/segmented.ply --context
```

`--context /path/to/model.ply` 指定自定义背景模型，去掉 `--context` 可单独查看线段。
鼠标拖动旋转，滚轮缩放，按 `Q` 退出。

## 输出

| 路径 | 内容 |
| --- | --- |
| `output/segmented.ply`、`output/segmented.labels` | 本次分割着色点云和补全后的标签 |
| `output/band_regions_{vertices,status}.csv` | 连通条带顶点、编号和面片对 |
| `output/band_regions_manifest.json` | 模型身份与条带参数 |
| `output/sr_cpp_fit/models.json` | 选定 SR 模型及拟合参数 |
| `output/sr_cpp_fit/model_scores.csv` | 全部候选模型评分 |
| `output/sr_cpp_fit/sr_support*` | 拟合支撑面和端部局部标签 |
| `output/sr_cpp_fit/fold_paths.csv` | SR 中心线及来源三角面 |
| `output/sr_cpp_fit/reference_paths.csv` | 横截面程序使用的同一份中心线 |
| `output/sr_cpp_fit/reference_lines.ply` | SR 中心线 3D 显示文件 |
| `output/sr_cpp_fit/section_stations.csv` | SR 切面位置和法向 |
| `output/sr_cpp_fit/summary.json`、`band_timings.csv` | 模型统计、线程配置和各阶段耗时 |
| `output/sr_cpp_fit/sections_status.csv` | 截面的有效性、原因、平面残差及各类支撑长度 |
| `output/sr_cpp_fit/sections_segments.csv` | 完整有效截面线段、来源三角面和实际标签 |
| `output/sr_cpp_fit/sections_rejected_segments.csv` | 无效截面的诊断线段 |
| `output/sr_cpp_fit/sections_lines.ply` | 完整有效截面的 3D 显示文件 |
| `output/sr_cpp_fit/sections_summary.json` | 截面数量、其他标签线段数量及耗时 |
| `output/sr_cpp_fit/section_normal_intersections.csv` | 每个截面的法向交点数量、保留状态和过滤原因 |
| `output/sr_cpp_fit/sections_normal_filtered_lines.ply` | 至少有一个两侧法向正向相交特征的截面轮廓 |
| `output/sr_cpp_fit/section_normal_rays.ply` | 两侧正向相交的外法向射线，紫色 |
| `output/sr_cpp_fit/section_candidates.csv` | 所有特征的射线起点、外法向、交点、正向距离、过滤原因及相邻截面票数 |
| `output/sr_cpp_fit/welds_points.csv` | 按路径顺序的焊接点坐标及切向、焊缝法向、副法向坐标系 |
| `output/sr_cpp_fit/welds_lines.ply` | 焊接点之间的连线，绿色 |
| `output/sr_cpp_fit/welds_arrows.ply` | 焊缝法向的平面箭头，橙色 |
| `output/sr_cpp_fit/continuity_summary.json` | 特征过滤、投票和焊接点统计与耗时 |

`output/sr_baseline/` 保留性能修复前的模型和切面站点，用于结果一致性验证。
其他历史输出不参与新主流程。

## 参数

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `NEIGHBOR_K` | `30` | 区域生长邻居数 |
| `SMOOTH_DEG` | `5` | 区域生长法向夹角阈值（度） |
| `CURV_THRESH` | `0.05` | 种子曲率阈值 |
| `MIN_CLUSTER` | `100` | 最小区域点数 |
| `REASSIGN` | `1` | 开启标签补全；主流程需完整标签 |
| `REASSIGN_K` | `NEIGHBOR_K` | 标签传播邻居数 |
| `REASSIGN_ANGLE` | `30` | 标签传播法向夹角门限（度） |
| `REASSIGN_ITERS` | `30` | 标签传播迭代次数 |
| `REASSIGN_CONF` | `0` | 标签传播接受阈值 |
| `BAND_RADIUS` | `0.010` | 条带沿网格扩展半径（米） |
| `BAND_MIN_POINTS` | `4` | 连通条带最少顶点数 |
| `SR_FIT_JOBS` | CPU 并发数（本机 16） | 条带工作线程数；大于 2 时关闭 Eigen 内部并行 |
| `SECTION_HALF_LENGTH` | `0.010` | 截面沿轮廓每侧截取长度（米），不限制面片标签 |

SR 固定使用 0.6 mm 切面采样间距。竞争模型包括平滑、尖锐和有限宽度过渡，纵向基数为 1、2、4、8，
按面积加权 BIC 近似选择。平滑模型不输出过渡中心线。

## 测试

测试覆盖凹槽法向正向相交、外棱反向交点、135°/150° 浅凹槽、射线起点影响、10 cm 距离边界及任一侧超限、相邻截面投票（被排除截面也计票）、近平面排除、短路径删除、截面只取自身焊缝特征、焊接路径按站点排序、重复轨迹去除、首尾连接与闭环、坐标系正交、平行和异面退化、圆角、h～2h 测量区间、轮廓反向及刚体变换、过滤屏障，
以及条带连通性、SR 模型选择和中心位置、切面平面和来源三角面、跨第三标签截面、附近薄片隔离、
标签身份校验，以及完整五步流程。全局关联的单元测试仍然保留。集成测试只使用 Python 标准库。

```bash
ctest --test-dir build --output-on-failure
```
