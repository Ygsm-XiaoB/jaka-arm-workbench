//! 台阶墙：从高度场找台阶 → 修补成连续轮廓。
//!
//! 输入是**到基准面的高度场** `h`（mm，0 = 无深度），输出是 2px 宽的"墙"掩膜。
//! 墙是域识别的边界：四方向射线扫到墙就停，所以墙断一处，域就少一条边。
//!
//! 流程（[`repair_walls`]）：
//!
//! 1. **找台阶**（[`depth_step_wall`]）：窗口累积差判"这一段总共跨了多少"，
//!    落点取窗口内相邻差最大的 **1px**；
//! 2. **膨到 5px**（两次 3×3 膨胀）→ 把逐行独立的落点缝上；
//! 3. **细化 + 只留主干** → 每个连通分量取"沿墙最远两端点之间的最短路径"；
//! 4. **剔除假墙**（短段 / 平行重复端墙 / 无落差）→ 落差是唯一与轮廓长短无关的物理判据；
//! 5. **端点配对补缺口** → 贪心按距离、要求相向、连线不许穿墙；
//! 6. **出口膨胀到 2px**（射线扫描与 `shrink` 的口径）。
//!
//! 位运算原语（膨胀、细化、连通、Bresenham）在 [`super::skel`]；这里只写"墙该长什么样"。

use super::skel::{
    crosses_wall, dilate, draw_line, keep_longest_paths, label_components, label_segments8,
    skel_degree, thin_zhang_suen, walk_dir,
};
use super::stat::cmp_f64;

/// 窗口累积差找台阶（**全量**：行、列各扫一遍，所有满足的台阶都标出），返回"墙"掩膜。
///
/// 行方向与列方向各扫一遍：`|h(i+W) − h(i)| > jump` 且两端有效时，在窗口内相邻差最大处标 1px 墙。
/// 为什么不用相邻像素差：深度边缘的过渡被相机的飞点（一个像素同时收到前景与背景的反射）
/// 和 D2C 对齐上采样摊开到 5~20 像素，逐像素只剩 1~4mm，任何固定阈值都跨不过去；
/// 而窗口累积差判的是"这一段总共跨了多少"，与过渡带多宽无关。
pub(super) fn depth_step_wall(
    h: &[f64],
    w: usize,
    hh: usize,
    win: usize,
    jump: f64,
) -> Vec<bool> {
    let mut wall = vec![false; w * hh];
    let win = win.max(1);
    // 行方向
    if w > win {
        for y in 0..hh {
            let row = &h[y * w..(y + 1) * w];
            for i in 0..w - win {
                let (a, b) = (row[i], row[i + win]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    // 窗口只用来"判定这里有没有台阶"，落点取窗口内**相邻差最大**的那一处，
                    // 只标 1px —— 两端都标会在墙上摊出一条 `win` 宽的空带，把过渡带整片吃进墙里。
                    let mut best = i;
                    let mut best_d = -1.0;
                    for k in i..(i + win) {
                        let (p, q) = (row[k], row[k + 1]);
                        if p != 0.0 && q != 0.0 {
                            let d = (p - q).abs();
                            if d > best_d {
                                best_d = d;
                                best = k;
                            }
                        }
                    }
                    wall[y * w + best] = true;
                }
            }
        }
    }
    // 列方向
    if hh > win {
        for x in 0..w {
            for j in 0..hh - win {
                let (a, b) = (h[j * w + x], h[(j + win) * w + x]);
                if a != 0.0 && b != 0.0 && (a - b).abs() > jump {
                    let mut best = j;
                    let mut best_d = -1.0;
                    for k in j..(j + win) {
                        let (p, q) = (h[k * w + x], h[(k + 1) * w + x]);
                        if p != 0.0 && q != 0.0 {
                            let d = (p - q).abs();
                            if d > best_d {
                                best_d = d;
                                best = k;
                            }
                        }
                    }
                    wall[best * w + x] = true;
                }
            }
        }
    }

    // 诊断开关：设 `DSH_STEP_NO_RULE=1` 跳过下面两条规则，用于对照基线
    if std::env::var_os("DSH_STEP_NO_RULE").is_some() {
        return wall;
    }

    // ---- 规则 1：墙像素**贴着主要无效连通区**→ 不判为墙 ----
    //
    // 先对无信息点（`h == 0`）做连通标记，"主要"= 面积 **≥ 100px** 的无效连通块
    // （约 45×45）。墙像素半径 5px 内只要碰到这样的块就剔除：
    // - 零星无效点（单点丢帧、毛刺）不触发——它们不成块，属于噪声；
    // - 成片的无效区（阴影、深孔、超量程、背景）才说明这一片的台阶判断跨过了
    //   无效数据，位置不可信。
    // 比"半径 5 内数 3 个无效点"精准：台面与背景交界处常有零星无效点，计数法会
    // 把整段边界误剔（view_00 域 22.6%→8.9%），按连通块面积筛就只剔真正的无效区。
    const NOINFO_R: isize = 5;
    const NOINFO_MIN_AREA: usize = 2000;
    let invalid: Vec<bool> = h.iter().map(|&v| v == 0.0).collect();
    let (ilabel, _ibest, _ibn) = label_components(&invalid, w, hh);
    let n_labels = ilabel.iter().copied().max().unwrap_or(0) as usize;
    let mut label_area = vec![0usize; n_labels + 1];
    for &l in &ilabel {
        label_area[l as usize] += 1;
    }
    let mut filtered = wall.clone();
    for y in 0..hh {
        for x in 0..w {
            if !wall[y * w + x] {
                continue;
            }
            let mut hit = false;
            'scan: for dy in -NOINFO_R..=NOINFO_R {
                for dx in -NOINFO_R..=NOINFO_R {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= hh as isize {
                        continue;
                    }
                    let l = ilabel[ny as usize * w + nx as usize] as usize;
                    if l != 0 && label_area[l] >= NOINFO_MIN_AREA {
                        hit = true;
                        break 'scan;
                    }
                }
            }
            if hit {
                filtered[y * w + x] = false;
            }
        }
    }

    // ---- 规则 2：孤立的墙像素（8 邻域没有墙邻居）→ 剔除 ----
    //
    // 飞点（单像素深度尖刺）会单独判出一个墙像素，它不跟任何相邻落点连成线；真正的
    // 边界是逐行落点连成的曲线，至少会有一个 8 邻域邻居。
    let mut out = vec![false; w * hh];
    for y in 0..hh {
        for x in 0..w {
            if !filtered[y * w + x] {
                continue;
            }
            let mut near = false;
            'nb: for dy in -1..=1isize {
                for dx in -1..=1isize {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    if nx < 0 || ny < 0 || nx >= w as isize || ny >= hh as isize {
                        continue;
                    }
                    if filtered[ny as usize * w + nx as usize] {
                        near = true;
                        break 'nb;
                    }
                }
            }
            if near {
                out[y * w + x] = true;
            }
        }
    }
    out
}

/// 墙修复的统计（打给现场看：到底是墙太碎、还是缺口没配上）。
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct WallRepair {
    /// 剔除前的墙段数（8 邻域连通）
    pub(super) segs: usize,
    /// 当假墙剔掉的段数
    pub(super) dropped: usize,
    /// 其中：两侧没有台阶落差（h 差 < jump/2）的段数
    pub(super) dropped_flat: usize,
    /// 其中：短段类（太短 / 贴真墙的毛刺 / 小段无落差证据）
    pub(super) dropped_short: usize,
    /// 剩余端点（骨架度 1、且不触边）
    pub(super) ends: usize,
    /// 补上的缺口数（每次连线算一处）
    pub(super) links: usize,
    /// 配对后仍悬空的端点数（奇偶对不上 / 方向都不同向 / 连线穿墙）
    pub(super) dangling: usize,
}

/// **墙修复**：把台阶墙补成"每行都有墙"的连续轮廓。
///
/// 台阶落点是逐行独立的 1px 标记，相邻行差 2px 以上就 8 邻域不连通，墙碎成几十上百段；
/// 射线扫描会在碎口处取到内侧的墙（域被切小）或取不到墙（域缺一条）。修复分四步：
///
/// 1. **1px → 3px 扩张**：把 1~2px 的缝填上，碎点并成整段。
/// 2. **细化后只留主干**：每个连通分量取"沿墙最远两端点之间的最短路径"，其余枝全剔。
///    剪枝靠阈值猜毛刺（实测无条件剪最短支会把真轮廓的 T 形分叉剪断），主干路径是
///    结构上唯一的那条，不需要任何阈值。
/// 3. **剔除假墙**：① 短段（<30px）整段剔；② 30~75px 端墙按 15px 内有更长且平行剔；③ 小段（<15px）贴着长段
///    （≥50px）的毛刺剔（它们的落差采样会"借"隔壁真墙的落差，单看落差删不掉）；
///    ③ 两侧落差 < `jump/2` 的剔。落差在中心线上采样、跨墙 ±`off` 取两侧中位差，
///    是唯一与轮廓长短无关的物理判据。
/// 4. **端点配对**：度 1 的骨架像素（触边的不算——触边 = 工件被画面截断、本身算闭环），
///    按距离从短到长贪心配对；只要**一端**与连线相向（夹角 > 100°）即可（尖角的两个臂
///    是同向的，两端都要求会漏掉尖角缺口），且连线不许穿过已有墙。
///
/// 出口膨胀一次到 2px：射线扫描与 `shrink` 的口径都按 2px。`off` 是跨墙取 `h` 的采样
/// 半宽（调用方传台阶窗口 `win`）——过渡带宽 5~20px，采样点必须落在过渡带之外。
pub(super) fn repair_walls(
    h: &[f64],
    wall: &[bool],
    w: usize,
    hh: usize,
    jump: f64,
    off: usize,
) -> (Vec<bool>, WallRepair) {
    let n = w * hh;
    let mut rep = WallRepair::default();
    let dbg = std::env::var_os("DSH_WALL_DEBUG").is_some();

    // 0) **膨胀前先剔一次 <10px 的短段**。
    //
    // 1px 落点上那些只有几个像素的碎点/毛刺，膨胀后会连成"看起来像墙"的短块，再经细化
    // 就带出零碎骨架，后面剔除时很难干净地处理。这一步在膨胀前按 8 邻域连通分段、把
    // 长度 <10px 的整段去掉——真正的台阶边界至少也要有十几像素长。
    let mut wall0 = wall.to_vec();
    {
        let (lbl0, n0) = label_segments8(&wall0, w, hh);
        if n0 > 0 {
            let mut len0 = vec![0usize; n0 as usize + 1];
            for &l in &lbl0 {
                len0[l as usize] += 1;
            }
            let mut cut = 0usize;
            for i in 0..n {
                let l = lbl0[i] as usize;
                if l != 0 && len0[l] < 10 {
                    wall0[i] = false;
                    cut += 1;
                }
            }
            if dbg && cut > 0 {
                eprintln!("[墙] 膨胀前剔除短段 {cut} px（<10px）");
            }
        }
    }

    // 1) 1px → 5px（两次 3×3 膨胀：1→3→5）。
    //    3px 只是"把逐行落点的 1~2px 缝补上"的下限，实测 5px 更稳：台阶墙在凹角、
    //    弱边界处常有 2~3px 的断口，5px 宽才能保证细化后骨架不断。
    dump_mask("stage_1_wall_初始", &wall0, w, hh, None);
    let thick = dilate(&dilate(&wall0, w, hh), w, hh);
    dump_mask("stage_2_thick_膨胀5px", &thick, w, hh, None);

    // 2) 细化 + 只留主干
    let skel_dense = thin_zhang_suen(&thick, w, hh);
    dump_mask("stage_3_skel_骨架", &skel_dense, w, hh, None);
    let mut skel = keep_longest_paths(&skel_dense, w, hh);
    dump_mask("stage_4_mainpath_主干", &skel, w, hh, None);

    // 3) 分段 + 剔除
    let (label, n_seg) = label_segments8(&skel, w, hh);
    rep.segs = n_seg as usize;
    if n_seg == 0 {
        return (dilate(&skel, w, hh), rep);
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_seg as usize + 1];
    for i in 0..n {
        let l = label[i] as usize;
        if l > 0 {
            members[l].push(i);
        }
    }
    // 太短整段剔：12px 只够剔一两个像素的碎片，实测 12~50px 的段仍是背景纹理、
    // 桌面接缝那种不成形的碎墙（会把四方向射线切碎），提到 50px 一刀切。
    // **端墙阈值**（30 / 75）：
    // - `<30px` 直接剔（短到没有台阶边界的可信度）；
    // - `30..75px` 是端墙：只有在**两侧 15px 内存在更长的墙**、且两段 **PCA 主轴方向
    //   夹角 <30°**（平行、贴在一起）时才剔——那是同一条边界的重复落点/毛刺。
    //   "更长的墙"必须是**另一个段**（`t != seg`；`label_segments8` 按 8 邻域划分，
    //   同一段不会跟自己比），确保不是自比/自生。
    // - `>=75px` 一律保留。
    let gap_floor = jump * 0.5;
    // 每段的 PCA 主轴方向（单位向量），供"平行重复"判据用
    let seg_dirs: Vec<(f64, f64)> = (0..=n_seg as usize)
        .map(|s| {
            let px = &members[s];
            if px.len() < 2 {
                return (1.0, 0.0);
            }
            let npx = px.len() as f64;
            let (mut mx, mut my) = (0.0f64, 0.0f64);
            for &i in px {
                mx += (i % w) as f64;
                my += (i / w) as f64;
            }
            mx /= npx;
            my /= npx;
            let (mut sxx, mut syy, mut sxy) = (0.0f64, 0.0f64, 0.0f64);
            for &i in px {
                let dx = (i % w) as f64 - mx;
                let dy = (i / w) as f64 - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
            (theta.cos(), theta.sin())
        })
        .collect();
    let mut keep_seg = vec![false; n_seg as usize + 1];
    for seg in 1..=n_seg as usize {
        let px = &members[seg];
        if px.is_empty() {
            continue;
        }
        let len = px.len();
        let why = if len < 30 {
            Some("太短")
        } else if len < 75 {
            // 平行重复端墙：15px 内有更长的墙、且方向夹角 <30°
            const NEAR: f64 = 15.0;
            const COS30: f64 = 0.866_025_4;
            let ds = seg_dirs[seg];
            let mut dup = false;
            for t in 1..=n_seg as usize {
                if t == seg || members[t].len() <= len {
                    continue;
                }
                let mut near = f64::INFINITY;
                'px: for &i in px {
                    let (ax, ay) = ((i % w) as f64, (i / w) as f64);
                    for &j in &members[t] {
                        let d = ((ax - (j % w) as f64).powi(2) + (ay - (j / w) as f64).powi(2)).sqrt();
                        if d < near {
                            near = d;
                        }
                        if near <= NEAR {
                            break 'px;
                        }
                    }
                }
                if near > NEAR {
                    continue;
                }
                let dt = seg_dirs[t];
                if (ds.0 * dt.0 + ds.1 * dt.1).abs() > COS30 {
                    dup = true;
                    break;
                }
            }
            if dup {
                Some("平行重复端墙")
            } else {
                match wall_height_gap(h, w, hh, px, off) {
                    Some(g) if g < gap_floor => Some("无落差"),
                    _ => None,
                }
            }
        } else {
            match wall_height_gap(h, w, hh, px, off) {
                Some(g) if g < gap_floor => Some("无落差"),
                _ => None,
            }
        };
        match why {
            Some(reason) => {
                rep.dropped += 1;
                if reason == "无落差" {
                    rep.dropped_flat += 1;
                } else {
                    rep.dropped_short += 1;
                }
                if dbg {
                    eprintln!("[墙] 段{seg}: 骨架 {}px → 剔（{reason}）", px.len());
                }
            }
            None => keep_seg[seg] = true,
        }
    }
    let mut kept = vec![false; n];
    for seg in 1..=n_seg as usize {
        if keep_seg[seg] {
            for &i in &members[seg] {
                kept[i] = true;
            }
        }
    }
    skel = kept.clone();

    // 4) 端点
    let mut ends: Vec<(usize, usize)> = Vec::new();
    for y in 1..hh.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            if skel[y * w + x] && skel_degree(&skel, w, hh, x, y) == 1 {
                ends.push((x, y));
            }
        }
    }
    rep.ends = ends.len();
    dump_mask("stage_5_kept_剔除", &kept, w, hh, Some(&ends));
    if ends.len() < 2 {
        return (dilate(&kept, w, hh), rep);
    }

    // 端点朝向：缺口两侧的墙端点相向（连线与走向夹角 > 100°），L 形拐角的两个臂同向
    const COS100: f64 = -0.17365;
    let dirs: Vec<(f64, f64)> = ends
        .iter()
        .map(|&(x, y)| walk_dir(&skel, w, hh, x, y, 4))
        .collect();
    // **距离限制分方向**：连线在 x、y 方向的跨度都不得超过画面的一半（各向同性半径会把
    // 横向的长边缺口（dx 大 dy 小）误拒，而斜向的长线又该拒——分开限才两头兼顾）。
    let max_dx = (w / 2) as f64;
    let max_dy = (hh / 2) as f64;
    let dist = |a: (usize, usize), b: (usize, usize)| {
        let dx = b.0 as f64 - a.0 as f64;
        let dy = b.1 as f64 - a.1 as f64;
        (dx * dx + dy * dy).sqrt()
    };
    let dir_ok = |i: usize, j: usize| {
        let (x0, y0) = ends[i];
        let (x1, y1) = ends[j];
        let d = dist(ends[i], ends[j]);
        if d < 1e-9 {
            return false;
        }
        let (ux, uy) = ((x1 as f64 - x0 as f64) / d, (y1 as f64 - y0 as f64) / d);
        let cos_a = dirs[i].0 * ux + dirs[i].1 * uy;
        let cos_b = dirs[j].0 * -ux + dirs[j].1 * -uy;
        cos_a < COS100 || cos_b < COS100
    };
    let in_reach = |i: usize, j: usize| {
        let (x0, y0) = ends[i];
        let (x1, y1) = ends[j];
        (x1 as f64 - x0 as f64).abs() <= max_dx && (y1 as f64 - y0 as f64).abs() <= max_dy
    };

    let mut cand: Vec<(f64, usize, usize)> = Vec::new();
    for i in 0..ends.len() {
        for j in (i + 1)..ends.len() {
            if in_reach(i, j) && dir_ok(i, j) {
                cand.push((dist(ends[i], ends[j]), i, j));
            }
        }
    }
    cand.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    // 第一轮：贪心配对（距离最短优先、端点互斥、连线不穿墙）
    let mut used = vec![false; ends.len()];
    let mut linked = vec![vec![false; ends.len()]; ends.len()];
    let mut deg = vec![0usize; ends.len()];
    let no_link = std::env::var_os("DSH_WALL_NO_LINK").is_some();
    for (d, i, j) in cand {
        if no_link || used[i] || used[j] {
            continue;
        }
        let (a, b) = (ends[i], ends[j]);
        if crosses_wall(&kept, w, a, b) {
            if dbg {
                eprintln!("[墙] 拒 d={d:.1} ({},{})->({},{}):穿墙", a.0, a.1, b.0, b.1);
            }
            continue;
        }
        used[i] = true;
        used[j] = true;
        linked[i][j] = true;
        linked[j][i] = true;
        deg[i] += 1;
        deg[j] += 1;
        draw_line(&mut kept, w, hh, a, b);
        rep.links += 1;
        if dbg {
            eprintln!("[墙] 配 d={d:.1}px ({},{})->({},{})", a.0, a.1, b.0, b.1);
        }
    }

    rep.dangling = deg.iter().filter(|&&d| d == 0).count();

    // 出口膨胀一次到 2px（射线扫描与 shrink 的口径）
    let out = dilate(&kept, w, hh);
    dump_mask("stage_6_final_最终墙", &out, w, hh, Some(&ends));
    (out, rep)
}

/// 调试落图：`DSH_WALL_DUMP` 指向目录时，把某阶段的掩膜写成 `.u8`（墙修复流水线用）。
fn dump_mask(tag: &str, mask: &[bool], w: usize, h: usize, ends: Option<&[(usize, usize)]>) {
    dump_mask_to("DSH_WALL_DUMP", tag, mask, w, h, ends);
}

/// 调试落图（通用）：`env` 指定的环境变量是目录时，把掩膜写成 `.u8`
/// （8 字节头 `w:u32 LE | h:u32 LE`，之后每像素 1 字节：**0 背景 / 1 墙 / 2 端点**）。
///
/// 只用于离线看流程，不设环境变量时是空操作（生产路径零影响）。
pub(super) fn dump_mask_to(
    env: &str,
    tag: &str,
    mask: &[bool],
    w: usize,
    h: usize,
    ends: Option<&[(usize, usize)]>,
) {
    let Some(dir) = std::env::var_os(env) else {
        return;
    };
    let mut px: Vec<u8> = mask.iter().map(|&b| if b { 1 } else { 0 }).collect();
    if let Some(ends) = ends {
        for &(x, y) in ends {
            if x < w && y < h {
                px[y * w + x] = 2;
            }
        }
    }
    let mut buf = Vec::with_capacity(8 + w * h);
    buf.extend_from_slice(&(w as u32).to_le_bytes());
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    buf.extend_from_slice(&px);
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).ok();
    std::fs::write(dir.join(format!("{tag}.u8")), buf).ok();
}

/// 一段墙两侧的 `h` 落差中位数（mm）：沿"像素 → 法向两侧各 `off` 像素"采样。
///
/// 每个墙像素**水平和垂直各采一次、取较大者**：墙的走向未知（上边框是横的、右边框是竖的），
/// 只沿一个方向采会撞上"沿墙方向"——同一侧平台上采样，落差恒为 0，整段真台阶都会被误删。
/// 取较大者的依据是"跨过墙的那一方向才有台阶"，走反方向的那次采样本身就没有落差。
/// 返回 `None` 表示整段都采不到有效对（贴边 / 两侧无效深度）——调用方按"无法判断、保留"处理。
fn wall_height_gap(h: &[f64], w: usize, hh: usize, px: &[usize], off: usize) -> Option<f64> {
    let off = off.max(2);
    let mut diffs: Vec<f64> = Vec::new();
    for &i in px {
        let (x, y) = (i % w, i / w);
        let mut best: Option<f64> = None;
        if x >= off && x + off < w {
            let a = h[y * w + (x - off)];
            let b = h[y * w + (x + off)];
            if a != 0.0 && b != 0.0 {
                best = Some((a - b).abs());
            }
        }
        if y >= off && y + off < hh {
            let a = h[(y - off) * w + x];
            let b = h[(y + off) * w + x];
            if a != 0.0 && b != 0.0 {
                let d = (a - b).abs();
                best = Some(best.map_or(d, |v: f64| v.max(d)));
            }
        }
        if let Some(d) = best {
            diffs.push(d);
        }
    }
    if diffs.is_empty() {
        return None;
    }
    diffs.sort_by(cmp_f64);
    Some(diffs[diffs.len() / 2])
}
