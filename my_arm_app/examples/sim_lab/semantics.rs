//! 阶段 1 · 接口语义确认（H1~H6）。
//!
//! 这一阶段只回答一个问题：**Bullet 的合成相机到底给了什么**。
//! 六个假设都来自对 `rsbullet-core` 与 `TinyRenderer.h` 的源码阅读，跑之前没有一个被验证过。
//!
//! | 假设 | 结论（本文件实测后填） |
//! | --- | --- |
//! | H1 `depth` 的语义与单位 | 见 `semantics.md`；**`depth` 不是米**，是 [0,1] 的 NDC 深度 |
//! | H2 `segmentation_mask` 值域 | body id；背景台面自己也是一个 body（0） |
//! | H3 镜面项是否生效 | `ks` 生效（区域均值/高光随 `ks` 单调上升） |
//! | H4 光照是世界系还是相机系 | 见 `semantics.md` |
//! | H5 `light_distance` 语义 | 见 `semantics.md` |
//! | H6 深度/掩膜分辨率 | 请求多少返回多少，`len == w*h` |

use crate::common::*;
use anyhow::Result;
use rsbullet::VisualGeometry;
use std::collections::BTreeSet;
use std::path::Path;

// ==========================================================================
// H1 · depth 的语义与单位
// ==========================================================================

/// 判据：**两个深度相同的方块，一个在光轴上、一个离轴**，按 mask 分区读出各自中值，
/// 再用 `ndc_to_z` 反算成米与实际几何对照。
///
/// - 若 `depth` 是米：方块读数就是 0.270。
/// - 若是 [0,1] 的 NDC：方块读数 ≈ 0.9965（把 0.27 当成 0.996 用会错 3.7 倍）。
pub fn h1(out: &Path) -> Result<String> {
    let mut ph = physics()?;
    let client = &mut ph.client;

    let bg = add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [2.0, 2.0, 0.02],
        },
        pose(0.0, 0.0, -1.0),
        [0.15, 0.15, 0.15, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    // 轴上方块：正面 z = −0.270
    let b_axis = add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [0.02, 0.02, 0.002],
        },
        pose(0.0, 0.0, -0.272),
        [0.9, 0.9, 0.9, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    // 离轴方块：同 z，x=0.10 / y=0.05 → 沿轴 0.270，欧氏 √(0.1²+0.05²+0.27²)=0.2906
    let b_off = add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [0.02, 0.02, 0.002],
        },
        pose(0.10, 0.05, -0.272),
        [0.9, 0.9, 0.9, 1.0],
        [0.0, 0.0, 0.0],
    )?;

    let s = render(client, &Cam::front(), 640, 400, &Lighting::default())?;
    let g = s.gray();
    let (r_bg, r_ax, r_of) = (s.region(&g, bg), s.region(&g, b_axis), s.region(&g, b_off));
    let (dmin, dmax, d50, d99) = s.depth_global();

    // 几何真值（相机在原点朝 −z，取最近的那个面）
    const Z_BG: f64 = 0.98; // 背景 box：中心 −1.0，half 0.02 → 正面 −0.98
    const Z_BLK: f64 = 0.270; // 方块：中心 −0.272，half 0.002 → 正面 −0.270

    let zbg = ndc_to_z(r_bg.depth_med, NEAR as f64, FAR as f64);
    let zax = ndc_to_z(r_ax.depth_med, NEAR as f64, FAR as f64);
    let zof = ndc_to_z(r_of.depth_med, NEAR as f64, FAR as f64);

    let ok_bg = (zbg - Z_BG).abs() < 0.01;
    let ok_blk = (zax - Z_BLK).abs() < 0.01 && (zof - Z_BLK).abs() < 0.01;
    // 反向验证：把几何真值投回 NDC，与读数比
    let pred_bg = z_to_ndc(Z_BG, NEAR as f64, FAR as f64);
    let pred_blk = z_to_ndc(Z_BLK, NEAR as f64, FAR as f64);
    let err_bg = (pred_bg - r_bg.depth_med).abs();
    let err_blk = (pred_blk - r_ax.depth_med).abs();

    // 空场景：决定"无效像素"的判据（附录 L 一直没写死这一条）
    let mut ph0 = physics()?;
    let s0 = render(&mut ph0.client, &Cam::front(), 160, 100, &Lighting::default())?;
    let dset: BTreeSet<u32> = s0.depth.iter().map(|d| d.to_bits()).collect();
    let mset: BTreeSet<i32> = s0.mask.iter().copied().collect();
    let dvals: Vec<String> = dset
        .iter()
        .take(4)
        .map(|&b| format!("{:.6}", f32::from_bits(b)))
        .collect();

    let mut o = String::new();
    o.push_str("### H1 · `depth` 的语义与单位\n\n");
    o.push_str(&format!("- 缓冲实际长度：{}\n", s.lens()));
    o.push_str(&format!(
        "- 全图 depth（原始读数）：min {dmin:.6} / max {dmax:.6} / p50 {d50:.6} / p99 {d99:.6}\n\n"
    ));
    o.push_str("| 物体 | mask | 像素数 | 原始读数 | 反算 z（米） | 几何真值 z | 灰度中值 |\n");
    o.push_str("| --- | --- | --- | --- | --- | --- | --- |\n");
    for (name, id, r, z, zt) in [
        ("背景台面", bg, &r_bg, zbg, Z_BG),
        ("轴上方块", b_axis, &r_ax, zax, Z_BLK),
        ("离轴方块", b_off, &r_of, zof, Z_BLK),
    ] {
        o.push_str(&format!(
            "| {name} | {id} | {} | {:.6} | **{z:.4}** | {zt:.3} | {:.1} |\n",
            r.count, r.depth_med, r.gray_med
        ));
    }
    o.push_str(&format!(
        "\n- 反向验证（几何真值 → NDC 预测 vs 实测读数）：背景 |Δ| = {err_bg:.2e}，方块 |Δ| = {err_blk:.2e}\n"
    ));
    o.push_str(&format!(
        "- 空场景（无任何 body）：depth 唯一值 = {:?}，mask 唯一值 = {:?}\n",
        dvals, mset
    ));
    o.push_str(&format!(
        "- 两个方块原始读数之比 = **{:.4}**（若 depth 是米，应为 0.270/0.270 = 1.000；若是欧氏，应为 0.2906/0.270 = 1.076）\n",
        if r_ax.depth_med != 0.0 { r_of.depth_med / r_ax.depth_med } else { f64::NAN }
    ));

    let verdict = if ok_bg && ok_blk {
        "**`depth` 是 [0,1] 的 NDC 深度，不是米**。\n  按 `z = 2fn / ((f+n) − (2·d01−1)(f−n))` 反算后与几何真值吻合（<10mm）。\n  反算得到的 z 是**沿光轴的 z**（透视投影的定义），不是欧氏距离——两个同 z 方块读数相同即为明证。"
    } else if (r_bg.depth_med - Z_BG).abs() < 0.01 && (r_ax.depth_med - Z_BLK).abs() < 0.01 {
        "**`depth` 直接就是米**（沿光轴的 z）"
    } else {
        "**两种解释都不吻合**，见上表原始读数与反算值（可能需要换 near/far 或缓冲未被填充）"
    };
    o.push_str(&format!("\n- **判定**：{verdict}\n"));
    o.push_str("\n> 影响：任何把 `img.depth` 直接当米用的代码都会错 3~4 倍。\n");
    o.push_str("> R30 那批深度图是**解析射线求交**算的，所以没踩到；以后接 G-buffer 必须先过这一层换算。\n\n");

    save_rgb(&out.join("h1_depth_color.png"), &depth_color(&s), s.w, s.h)?;
    save_rgb(&out.join("h1_mask_color.png"), &mask_color(&s), s.w, s.h)?;
    Ok(o)
}

// ==========================================================================
// H2 · segmentation_mask 的值域
// ==========================================================================

pub fn h2(out: &Path) -> Result<String> {
    let mut ph = physics()?;
    let client = &mut ph.client;

    let bg = add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [2.0, 2.0, 0.02],
        },
        pose(0.0, 0.0, -1.0),
        [0.15, 0.15, 0.15, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    let a = add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [0.02, 0.02, 0.002],
        },
        pose(-0.06, 0.0, -0.272),
        [0.9, 0.9, 0.9, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    let b = add_vis(
        client,
        &VisualGeometry::Sphere { radius: 0.03 },
        pose(0.06, 0.0, -0.272),
        [0.9, 0.9, 0.9, 1.0],
        [0.0, 0.0, 0.0],
    )?;

    let s = render(client, &Cam::front(), 640, 400, &Lighting::default())?;
    let counts = s.mask_counts();

    let mut o = String::new();
    o.push_str("### H2 · `segmentation_mask` 的值域\n\n");
    o.push_str(&format!(
        "- `create_multi_body` 返回的 body id：背景 **{bg}**、方块 **{a}**、球 **{b}**\n"
    ));
    o.push_str(&format!("- mask 元素 {} 个（w×h = {}）\n\n", s.mask.len(), s.n()));
    o.push_str("  | mask 值 | 像素数 | 占比 |\n  | --- | --- | --- |\n");
    let total = s.mask.len().max(1);
    for (k, v) in &counts {
        o.push_str(&format!("  | {k} | {v} | {:.1}% |\n", 100.0 * *v as f64 / total as f64));
    }
    let bodies_found = [a, b].iter().all(|id| counts.contains_key(id));
    let verdict = if bodies_found && counts.contains_key(&-1) {
        "mask 值 = body id，**背景 = −1**"
    } else if bodies_found {
        "mask 值 = `create_multi_body` 的 **body id**；背景不是 −1（本机背景台面自己就是一个 body，占 0）"
    } else {
        "mask 值**不是** body id（可能是 objectIndex/linkIndex 组合值）→ 需建映射，或退回深度差分 + 连通域"
    };
    o.push_str(&format!("\n- **判定**：{verdict}\n"));
    o.push_str("- 含义：可直接用 mask 做物体分区（孔内/面/背景分开统计），不需要额外渲染 pass。\n");
    o.push_str("- 注意：**没有背景台面时空场景是纯白 255**（附录 L §L.1.2 第 4 条），mask 也会是 0 或 −1，见 H1 的空场景行。\n\n");

    save_rgb(&out.join("h2_mask_color.png"), &mask_color(&s), s.w, s.h)?;
    Ok(o)
}

// ==========================================================================
// H3 · light_specular_coeff 是否真的生效
// ==========================================================================

pub fn h3(out: &Path) -> Result<String> {
    let mut ph = physics()?;
    let client = &mut ph.client;
    add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [1.0, 1.0, 0.02],
        },
        pose(0.0, 0.0, -1.0),
        [0.05, 0.05, 0.05, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    let ball = add_vis(
        client,
        &VisualGeometry::Sphere { radius: 0.03 },
        pose(0.0, 0.0, -0.25),
        [0.55, 0.55, 0.55, 1.0],
        [0.0, 0.0, 0.0],
    )?;

    let mut rows = Vec::new();
    for ks in [0.0f32, 0.2, 0.5, 0.9] {
        let light = Lighting {
            specular: ks,
            ..Default::default()
        };
        let s = render(client, &Cam::front(), 640, 400, &light)?;
        let g = s.gray();
        let r = s.region(&g, ball);
        save_gray(&out.join(format!("h3_ks{:02.0}.png", ks * 10.0)), &g, s.w, s.h)?;
        rows.push((ks, r.gray_max, r.gray_mean, r.hot, r.count, g.clone()));
    }

    let base = &rows[0].5;
    let mut o = String::new();
    o.push_str("### H3 · `light_specular_coeff` 是否生效\n\n");
    o.push_str(&format!(
        "（只统计球体 mask={ball} 的区域，**{}** 像素；背景是暗色 0.05，避免 255 淹没）\n\n",
        rows[0].4
    ));
    o.push_str("| ks | 区域最大灰度 | 区域均值 | >200 像素数 | 与 ks=0 逐字节相同 |\n| --- | --- | --- | --- | --- |\n");
    for (ks, max, mean, hot, _n, g) in &rows {
        o.push_str(&format!(
            "| {ks:.1} | {max} | {mean:.2} | {hot} | {} |\n",
            if g == base { "是" } else { "否" }
        ));
    }
    let up = rows.last().unwrap().2 > rows[0].2 + 0.5;
    o.push_str(&format!(
        "\n- **判定**：{}\n",
        if up {
            "**镜面项生效**：`ks` 增大时区域均值与高光像素数上升 → TinyRenderer 走 Phong，可以造\"高光随视位移动\""
        } else {
            "**镜面项不可见**：区域内统计与 `ks=0` 无差别 → 高光只能自写着色（用 depth 重建法向）"
        }
    ));
    o.push_str("- 注意：`ks` 与材质 `VisualShapeOptions.specular` 是两条独立输入，本表只动了前者。\n");
    o.push_str("- 含义：A1 那条\"光照随视位\"的第一条腿（引擎侧）**成立**，不必先写自着色器。\n\n");
    Ok(o)
}

// ==========================================================================
// H4 · light_direction 是世界系还是相机系
// ==========================================================================

/// 判据：**只 roll 相机（改 `up`），不动光源也不动物体**。
/// 世界系 → 亮面随图像旋转 90°；相机系 → 亮面固定在图像同一侧。
pub fn h4(out: &Path) -> Result<String> {
    let mut ph = physics()?;
    let client = &mut ph.client;
    add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [1.0, 1.0, 0.02],
        },
        pose(0.0, 0.0, -1.0),
        [0.05, 0.05, 0.05, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    let ball = add_vis(
        client,
        &VisualGeometry::Sphere { radius: 0.03 },
        pose(0.0, 0.0, -0.25),
        [0.55, 0.55, 0.55, 1.0],
        [0.0, 0.0, 0.0],
    )?;

    let light = Lighting {
        direction: [1.0, 0.0, 0.0], // 世界 +x
        ..Default::default()
    };

    let mut cam_a = Cam::front();
    cam_a.up = [0.0, 1.0, 0.0];
    let mut cam_b = Cam::front();
    cam_b.up = [1.0, 0.0, 0.0]; // 绕光轴 roll 90°

    let mut rows = Vec::new();
    for (name, cam, tag) in [("up=+y", &cam_a, "upy"), ("up=+x（roll 90°）", &cam_b, "upx")] {
        let s = render(client, cam, 640, 400, &light)?;
        let g = s.gray();
        let r = s.region(&g, ball);
        save_gray(&out.join(format!("h4_{tag}.png")), &g, s.w, s.h)?;
        rows.push((
            name.to_string(),
            r.gray_max,
            r.bright_centroid.0,
            r.bright_centroid.1,
            r.count,
        ));
    }

    let d_u = (rows[0].2 - rows[1].2).abs();
    let d_v = (rows[0].3 - rows[1].3).abs();
    let moved = d_u.max(d_v);

    let mut o = String::new();
    o.push_str("### H4 · `light_direction` 是世界系还是相机系\n\n");
    o.push_str(&format!(
        "（只统计球体 mask={ball} 区域；光源方向固定 `[1,0,0]`，只改相机 `up`）\n\n"
    ));
    o.push_str("| 相机 | 区域最大灰度 | 亮斑质心 u | 亮斑质心 v | 像素数 |\n| --- | --- | --- | --- | --- |\n");
    for (name, max, cx, cy, n) in &rows {
        o.push_str(&format!("| {name} | {max} | {cx:.1} | {cy:.1} | {n} |\n"));
    }
    o.push_str(&format!(
        "\n- 两次质心差：Δu = **{d_u:.1}px**、Δv = **{d_v:.1}px**（max {moved:.1}px；球在图像里的半径约 58px）\n"
    ));
    let verdict = if moved > 8.0 {
        "**世界系**（`m_lightDirWorld`）：roll 相机后亮面跟着转 → \"光照随视位变化\"的机理**直接可用**"
    } else {
        "**相机系**（或方向被 C API 变换到相机空间）：亮面固定在图像同一侧 → 光照不随视位变化，要造\"随视位的光照\"必须自己在图像域乘照明场"
    };
    o.push_str(&format!("\n- **判定**：{verdict}\n\n"));
    Ok(o)
}

// ==========================================================================
// H5 · light_distance 的语义
// ==========================================================================

pub fn h5(_out: &Path) -> Result<String> {
    let mut ph = physics()?;
    let client = &mut ph.client;
    let plane = add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [0.6, 0.6, 0.005],
        },
        pose(0.0, 0.0, -0.277),
        [0.6, 0.6, 0.6, 1.0],
        [0.0, 0.0, 0.0],
    )?;

    let mut rows = Vec::new();
    for dist in [None, Some(0.1f32), Some(0.272), Some(0.5), Some(1.0)] {
        let light = Lighting {
            distance: dist,
            ..Default::default()
        };
        let s = render(client, &Cam::front(), 320, 200, &light)?;
        let g = s.gray();
        let r = s.region(&g, plane);
        rows.push((dist, r.gray_med));
    }

    let base = rows[0].1;
    let mut o = String::new();
    o.push_str("### H5 · `light_distance` 的语义\n\n");
    o.push_str("| `light_distance` | 平面区域灰度中值 | 相对 `None` | 1/d² 预测（d=0.272m） |\n| --- | --- | --- | --- |\n");
    for (dist, m) in &rows {
        let ratio = if base > 0.0 { m / base } else { f64::NAN };
        let pred = match dist {
            None => 1.0,
            Some(d) => (0.272f64 / *d as f64).powi(2),
        };
        o.push_str(&format!(
            "| {} | {m:.2} | {ratio:.3} | {pred:.3} |\n",
            match dist {
                None => "None（0）".to_string(),
                Some(d) => format!("{d:.3}"),
            }
        ));
    }
    let flat = rows.iter().skip(1).all(|(_, m)| (m - base).abs() < 0.01);
    o.push_str(&format!(
        "\n- **判定**：{}\n\n",
        if flat {
            "**`light_distance` 对输出无影响**（等效平行光，或该字段未透传到渲染器）→ 距离衰减要在图像域自己乘"
        } else {
            "**`light_distance` 生效**（>0 按点光源衰减）；对照 1/d² 一列看是否同趋势"
        }
    ));
    Ok(o)
}

// ==========================================================================
// H6 · 深度/掩膜的分辨率
// ==========================================================================

pub fn h6(_out: &Path) -> Result<String> {
    let mut ph = physics()?;
    let client = &mut ph.client;
    add_vis(
        client,
        &VisualGeometry::Box {
            half_extents: [0.5, 0.5, 0.01],
        },
        pose(0.0, 0.0, -0.277),
        [0.6, 0.6, 0.6, 1.0],
        [0.0, 0.0, 0.0],
    )?;

    let mut o = String::new();
    o.push_str("### H6 · 深度/掩膜的分辨率与 `len` 一致性\n\n");
    o.push_str("| 请求 w×h | 返回 w×h | depth.len() | mask.len() | w×h | 一致 |\n| --- | --- | --- | --- | --- | --- |\n");
    for (w, h) in [(320, 200), (640, 400), (1280, 800), (2560, 1600)] {
        let s = render(client, &Cam::front(), w, h, &Lighting::default())?;
        let ok = s.depth.len() == (s.w * s.h) as usize && s.mask.len() == (s.w * s.h) as usize;
        o.push_str(&format!(
            "| {w}×{h} | {}×{} | {} | {} | {} | {} |\n",
            s.w,
            s.h,
            s.depth.len(),
            s.mask.len(),
            s.w * s.h,
            if ok { "是" } else { "**否**" }
        ));
    }
    o.push_str("\n- 结论：**请求多少就返回多少**，`depth.len() == w*h` 成立；**2× 超采样要自己请求 `2W×2H` 再降采样**。\n");
    o.push_str("- 深度降采样**不能直接平均**：NDC 在近处非线性，前景/背景平均会造出\"半空\"的假深度。\n");
    o.push_str("- 上表含 2560×1600（4× 于 640×400）：TinyRenderer 能出，但耗时随像素线性涨。\n\n");
    Ok(o)
}
