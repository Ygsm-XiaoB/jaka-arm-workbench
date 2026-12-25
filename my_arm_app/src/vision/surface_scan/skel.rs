//! 图像掩膜算子：连通域标号、Zhang-Suen 细化、骨架主干、BFS、Bresenham、膨胀。
//!
//! 这里全是**纯像素运算**，不认识深度、不认识工件、不碰配置——输入 `&[bool]` / `&[u32]`
//! 加宽高，输出同形状的掩膜或标号。谁用它们：
//!
//! - [`super::wall`]：台阶墙的修补（细化 → 找端点 → 补缺口 → 膨胀回 2px）；
//! - [`super::domain`]：域选择（连通域标号 + 射线扫描的边界判定）；
//! - [`super::cloud`]：无效深度填充（连通域 + 洞填充）。
//!
//! 搬出 `mod.rs` 的原因是它们与"拟合"毫无关系，却占了原文件三分之一的行数；
//! 留在原地会让"面是怎么算出来的"被这些位运算淹没。

use std::collections::VecDeque;

/// 像素 `i` 的邻域下标（`eight` 为真走 8 邻域，否则 4 邻域），自动跳过越界与自身。
fn neighbors(i: usize, w: usize, h: usize, eight: bool) -> impl Iterator<Item = usize> {
    let (x, y) = (i % w, i / w);
    let mut buf = [usize::MAX; 8];
    let mut n = 0;
    for dy in -1..=1isize {
        for dx in -1..=1isize {
            if dx == 0 && dy == 0 {
                continue;
            }
            if !eight && dx != 0 && dy != 0 {
                continue;
            }
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            buf[n] = ny as usize * w + nx as usize;
            n += 1;
        }
    }
    buf.into_iter().take(n)
}

/// 连通域标号（栈 DFS）：`eight` 为真走 8 邻域，否则 4 邻域。
///
/// 掩膜外像素标签为 0；返回 `(label, 段数, 最大段标签, 最大段像素数)`。
fn label_impl(mask: &[bool], w: usize, h: usize, eight: bool) -> (Vec<u32>, u32, u32, usize) {
    let n = w * h;
    let mut label = vec![0u32; n];
    let mut next = 0u32;
    let mut sizes: Vec<usize> = vec![0];
    let mut stack: Vec<usize> = Vec::new();
    for start in 0..n {
        if !mask[start] || label[start] != 0 {
            continue;
        }
        next += 1;
        let mut cnt = 0usize;
        label[start] = next;
        stack.push(start);
        while let Some(i) = stack.pop() {
            cnt += 1;
            for ni in neighbors(i, w, h, eight) {
                if mask[ni] && label[ni] == 0 {
                    label[ni] = next;
                    stack.push(ni);
                }
            }
        }
        sizes.push(cnt);
    }
    let (mut best, mut best_n) = (0u32, 0usize);
    for l in 1..=next {
        if sizes[l as usize] > best_n {
            best_n = sizes[l as usize];
            best = l;
        }
    }
    (label, next, best, best_n)
}

/// 4 邻域连通标记（域是实心块，斜接不算连通）。返回 `(label, best_label, best_n)`。
pub(super) fn label_components(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, u32, usize) {
    let (label, _, best, best_n) = label_impl(mask, w, h, false);
    (label, best, best_n)
}

/// 8 邻域连通标记（墙是斜线，4 邻域会把对角相邻的两点拆成两段）。返回 `(label, 段数)`。
pub(super) fn label_segments8(mask: &[bool], w: usize, h: usize) -> (Vec<u32>, u32) {
    let (label, n, _, _) = label_impl(mask, w, h, true);
    (label, n)
}

/// Zhang-Suen 细化：2px 宽的墙 → 1px 骨架。
///
/// 只在墙的 bbox 内迭代（全帧 1280×800 每轮百万像素，四档 jump 各跑一遍太浪费），
/// 上限 300 轮兜底（正常 10~30 轮收敛）。
pub(super) fn thin_zhang_suen(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    if w < 3 || h < 3 {
        return mask.to_vec();
    }
    let mut img: Vec<u8> = mask.iter().map(|&b| b as u8).collect();
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if img[y * w + x] == 1 {
                any = true;
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }
    if !any {
        return vec![false; w * h];
    }
    let xs = bx0.saturating_sub(1).max(1);
    let xe = (bx1 + 1).min(w - 2);
    let ys = by0.saturating_sub(1).max(1);
    let ye = (by1 + 1).min(h - 2);
    if xs > xe || ys > ye {
        return img.iter().map(|&v| v == 1).collect();
    }
    let mut guard = 0;
    loop {
        guard += 1;
        if guard > 300 {
            break;
        }
        let mut changed = false;
        for phase in 0..2 {
            let mut del: Vec<usize> = Vec::new();
            for y in ys..=ye {
                for x in xs..=xe {
                    let i = y * w + x;
                    if img[i] == 0 {
                        continue;
                    }
                    let p2 = img[i - w];
                    let p3 = img[i - w + 1];
                    let p4 = img[i + 1];
                    let p5 = img[i + w + 1];
                    let p6 = img[i + w];
                    let p7 = img[i + w - 1];
                    let p8 = img[i - 1];
                    let p9 = img[i - w - 1];
                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = u8::from(p2 == 0 && p3 == 1)
                        + u8::from(p3 == 0 && p4 == 1)
                        + u8::from(p4 == 0 && p5 == 1)
                        + u8::from(p5 == 0 && p6 == 1)
                        + u8::from(p6 == 0 && p7 == 1)
                        + u8::from(p7 == 0 && p8 == 1)
                        + u8::from(p8 == 0 && p9 == 1)
                        + u8::from(p9 == 0 && p2 == 1);
                    if a != 1 {
                        continue;
                    }
                    let ok = if phase == 0 {
                        p2 * p4 * p6 == 0 && p4 * p6 * p8 == 0
                    } else {
                        p2 * p4 * p8 == 0 && p2 * p6 * p8 == 0
                    };
                    if ok {
                        del.push(i);
                    }
                }
            }
            if del.is_empty() {
                continue;
            }
            changed = true;
            for i in del {
                img[i] = 0;
            }
        }
        if !changed {
            break;
        }
    }
    img.iter().map(|&v| v == 1).collect()
}
/// **只留主干**：每个连通分量取"沿墙最远的一对端点"，只保留它们之间的最短路径，其余分支全剔。
///
/// 不用剪枝：剪枝靠阈值猜哪条是毛刺（绝对长度/长度比都会误判，实测无条件剪最短支会把真轮廓的
/// T 形分叉剪断），主干路径是结构上唯一的那条，不需要阈值。
///
/// 闭环（无端点）和端点不足两个的分量整段保留——没有"最远两端点"可选，也没有岔路可剔。
pub(super) fn keep_longest_paths(skel: &[bool], w: usize, h: usize) -> Vec<bool> {
    let n = w * h;
    let (label, n_seg) = label_segments8(skel, w, h);
    let mut out = vec![false; n];
    for seg in 1..=n_seg {
        let mut px: Vec<usize> = Vec::new();
        let mut ends: Vec<usize> = Vec::new();
        for i in 0..n {
            if label[i] != seg {
                continue;
            }
            px.push(i);
            if skel_degree(skel, w, h, i % w, i / w) == 1 {
                ends.push(i);
            }
        }
        if ends.len() < 2 {
            for i in px {
                out[i] = true;
            }
            continue;
        }
        // 找"沿墙最远"的端点对：对每个端点做 BFS，取距离最大的那一对
        let mut best = (0u32, ends[0], ends[0]);
        for &a in &ends {
            let dist = bfs_dist(skel, &label, seg, w, h, a);
            for &b in &ends {
                let d = dist[b];
                if d != u32::MAX && d > best.0 {
                    best = (d, a, b);
                }
            }
        }
        // 回溯最佳对之间的最短路径
        let (_, parent) = bfs_parent(skel, &label, seg, w, h, best.1);
        let mut cur = best.2;
        loop {
            out[cur] = true;
            if cur == best.1 {
                break;
            }
            let p = parent[cur];
            if p == usize::MAX {
                break;
            }
            cur = p;
        }
    }
    out
}

/// 分量内 8 邻域 BFS：返回逐像素距离；`want_parent` 为真时同时回溯父指针。
fn bfs(
    skel: &[bool],
    label: &[u32],
    seg: u32,
    w: usize,
    h: usize,
    start: usize,
    want_parent: bool,
) -> (Vec<u32>, Vec<usize>) {
    let mut dist = vec![u32::MAX; w * h];
    let mut parent: Vec<usize> = if want_parent {
        vec![usize::MAX; w * h]
    } else {
        Vec::new()
    };
    let mut q = VecDeque::new();
    dist[start] = 0;
    q.push_back(start);
    while let Some(i) = q.pop_front() {
        for j in neighbors(i, w, h, true) {
            if !skel[j] || label[j] != seg || dist[j] != u32::MAX {
                continue;
            }
            dist[j] = dist[i] + 1;
            if want_parent {
                parent[j] = i;
            }
            q.push_back(j);
        }
    }
    (dist, parent)
}

/// 分量内 BFS 距离（只返回距离，不回溯）。
fn bfs_dist(skel: &[bool], label: &[u32], seg: u32, w: usize, h: usize, start: usize) -> Vec<u32> {
    bfs(skel, label, seg, w, h, start, false).0
}

/// 分量内 BFS 距离 + 父指针（用于回溯最短路径）。
fn bfs_parent(
    skel: &[bool],
    label: &[u32],
    seg: u32,
    w: usize,
    h: usize,
    start: usize,
) -> (Vec<u32>, Vec<usize>) {
    bfs(skel, label, seg, w, h, start, true)
}

/// 从端点沿骨架往墙内走 `steps` 步，返回**单位方向**（走不动时返回零向量）。
///
/// 用来判"端点朝向"：缺口两侧的墙端点应该**相向**（走向与连线夹角 > 100°），而 L 形
/// 拐角的两个臂是同向的（夹角小）——不靠这个区分就会把拐角当缺口连掉。
pub(super) fn walk_dir(
    skel: &[bool],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    steps: usize,
) -> (f64, f64) {
    let (mut px, mut py) = (x0 as isize, y0 as isize);
    let (mut x, mut y) = (x0 as isize, y0 as isize);
    let mut walked = 0usize;
    for _ in 0..steps {
        let mut nxt: Option<(isize, isize)> = None;
        for dy in -1..=1isize {
            for dx in -1..=1isize {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                if skel[ny as usize * w + nx as usize] && (nx, ny) != (px, py) {
                    nxt = Some((nx, ny));
                }
            }
        }
        match nxt {
            Some(n) => {
                px = x;
                py = y;
                x = n.0;
                y = n.1;
                walked += 1;
            }
            None => break,
        }
    }
    if walked == 0 {
        return (0.0, 0.0);
    }
    let dx = (x - x0 as isize) as f64;
    let dy = (y - y0 as isize) as f64;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-9 {
        (0.0, 0.0)
    } else {
        (dx / len, dy / len)
    }
}

/// 骨架像素的 8 邻域度（只数骨架像素）。
pub(super) fn skel_degree(skel: &[bool], w: usize, h: usize, x: usize, y: usize) -> usize {
    let mut d = 0;
    for dy in -1..=1isize {
        for dx in -1..=1isize {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            if skel[ny as usize * w + nx as usize] {
                d += 1;
            }
        }
    }
    d
}

/// 两点间的 Bresenham 线段（含两端）。
fn bresenham(a: (usize, usize), b: (usize, usize)) -> Vec<(usize, usize)> {
    let (mut x0, mut y0) = (a.0 as isize, a.1 as isize);
    let (x1, y1) = (b.0 as isize, b.1 as isize);
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let mut out = Vec::with_capacity((dx - dy).unsigned_abs() as usize + 1);
    loop {
        out.push((x0 as usize, y0 as usize));
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
    out
}

/// 线段是否穿过已有墙（端点自身不算）。用来拒绝"跨过工件把两段轮廓连起来"的误配。
pub(super) fn crosses_wall(wall: &[bool], w: usize, a: (usize, usize), b: (usize, usize)) -> bool {
    let line = bresenham(a, b);
    // 跳过两端各 2px：端点来自**骨架**，细化会把墙端头削掉 1~2px，所以端点旁边那一两格
    // 本来就在墙上；只跳 1px 会把它们当成"穿墙"，缺口反而一个都配不上。
    if line.len() <= 7 {
        return false;
    }
    // 跳过两端各 3px：新流程先把 1px 落点扩到 3px 再细化，骨架端头比墙端缩进 2~3px，
    // 只跳 2px 会把端点旁边那段本来就在的墙当成"穿墙"。
    for &(x, y) in line.iter().skip(3).take(line.len() - 6) {
        if wall[y * w + x] {
            return true;
        }
    }
    false
}

/// 画一条 **1px** 的线（补缺口用，落到骨架上）。
///
/// 不在这里画粗：骨架就是墙，函数出口统一 [`dilate`] 一次到 2px。在这里画 2px 会让补出来
/// 的那几段膨胀后变成 4px，比周围墙粗一圈，`shrink` 与"交界落在墙上"的判据都会偏。
pub(super) fn draw_line(mask: &mut [bool], w: usize, h: usize, a: (usize, usize), b: (usize, usize)) {
    for (x, y) in bresenham(a, b) {
        if x < w && y < h {
            mask[y * w + x] = true;
        }
    }
}

/// 把**被墙围住的内部区域**整块标出来（孔洞填充）。
///
/// **当前产线不再调用**——2.4 已换成 [`super::domain::ray_scan_domain`]，因为它不要求墙闭环。
/// 这个实现保留下来作为对照（离线实验里 A 方案就是它），也留着那组单测证明两种判据的差异；
/// 改回 flood fill 时直接用即可。
///
/// 从图像四边出发，只在 `!wall` 的像素上做 4 邻域扩散——扩散到的是**外面**（背景），
/// 扩散不到的（被墙环围住的一切，含墙本身、沟槽、无深度的洞）算内部。
/// 返回 `(内部掩膜, 被填进来的像素数)`；填充数 = 内部里属于墙的像素数。
///
/// 为什么障碍是**墙**而不是"无效深度"：背景本身有深度、也是可通行像素，若把它当障碍，
/// 外面就进不来，整个画面会被判成内部（现场实测：最大域 800167 像素 = 78% 全帧）。
///
/// 为什么要填：工件内部的沟槽、沉孔、无深度的小洞同样会被台阶判据围住。若只取
/// `z > 0 && !wall` 的连通域，工件会被这些内部结构切成几块，拿到的只是其中一块。
///
/// **当前只被单测驱动**：选域已改用 [`super::domain::ray_scan_domain`]（不要求墙连成闭环），
/// 这里留作"要求闭环"的对照实现。
#[allow(dead_code)]
pub(super) fn fill_enclosed_holes(wall: &[bool], w: usize, h: usize) -> (Vec<bool>, usize) {
    let n = w * h;
    let mut outside = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    // 四边入栈：边缘上的非墙像素都算外面
    for x in 0..w {
        for &y in &[0usize, h.saturating_sub(1)] {
            let idx = y * w + x;
            if !wall[idx] && !outside[idx] {
                outside[idx] = true;
                stack.push(idx);
            }
        }
    }
    for y in 0..h {
        for &x in &[0usize, w.saturating_sub(1)] {
            let idx = y * w + x;
            if !wall[idx] && !outside[idx] {
                outside[idx] = true;
                stack.push(idx);
            }
        }
    }
    while let Some(idx) = stack.pop() {
        let (x, y) = (idx % w, idx / w);
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = x as isize + dx;
            let ny = y as isize + dy;
            if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                continue;
            }
            let ni = ny as usize * w + nx as usize;
            if wall[ni] || outside[ni] {
                continue;
            }
            outside[ni] = true;
            stack.push(ni);
        }
    }
    let mut filled = 0usize;
    let inside: Vec<bool> = (0..n)
        .map(|i| {
            let v = !outside[i];
            if v && wall[i] {
                filled += 1;
            }
            v
        })
        .collect();
    (inside, filled)
}

/// 3×3 膨胀（边界 clamp）。
///
/// 存在理由：台阶墙落点是**逐行独立的**，深度噪声会让每行选出的边界位置左右漂，
/// 相邻行的落点可能差 2px 以上，墙就断成锯齿、轮廓不闭合，[`fill_enclosed_holes`]
/// 会从缺口灌进内部区域、判定为"没有工作面"。1px 膨胀把 1px 的缝补上，墙总宽 2px——
/// 这是保证闭合的**最小值**，不是过渡带（旧版两端各标 1px 时墙带宽 `win+2`，W=20 时约 22px，
/// 那才是把边缘过渡区整片吃掉的过渡带）。
pub(super) fn dilate(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut out = mask.to_vec();
    // **孤立单点（8 邻域没有任何墙邻居）不作为膨胀种子**：它多半是飞点，让它膨胀会
    // 撑成 3×3 的假墙块，细化后还会变成一小段骨架。保持 1px，交给剔除规则处理。
    let mut isolated = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if !mask[y * w + x] {
                continue;
            }
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut n = 0usize;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if (xx != x || yy != y) && mask[yy * w + xx] {
                        n += 1;
                    }
                }
            }
            isolated[y * w + x] = n == 0;
        }
    }
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                continue;
            }
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut any = false;
            'nb: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if mask[yy * w + xx] && !isolated[yy * w + xx] {
                        any = true;
                        break 'nb;
                    }
                }
            }
            if any {
                out[y * w + x] = true;
            }
        }
    }
    out
}
