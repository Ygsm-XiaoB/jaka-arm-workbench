//! 工作面取域：台阶墙 + 四方向射线扫描 + 域内分层。
//!
//! ## 为什么是射线扫描而不是 flood fill
//!
//! flood fill 要求墙连成闭环。工件表面噪声大时判据会在工件内部制造大量假墙，把内部切成
//! 几百个碎块，flood fill 拿到的内部只剩画面的一两个百分点。射线扫描**根本不看内部**——
//! 它只找每行/每列最外侧那道墙，假墙都在内侧，不参与判断。
//!
//! 代价是凹处会被填平（结果近似凸包）；凸形工件严格贴轮廓。
//!
//! ## 判据为什么是"窗口累积差"
//!
//! `|h(i+W) − h(i)| > 跳变量`，不是相邻像素差：深度边缘的过渡被相机飞点与 D2C 对齐摊开到
//! 5~20 像素，相邻一阶差只剩 1~4mm，固定阈值抓不住；窗口累积差判的是"这一段总共跨了多少"，
//! 与过渡带多宽无关。
//!
//! ## 失败回退
//!
//! `jump` 定得太高墙就太稀、太低就假墙太多，两头都会让域选不出来。所以判失败时按
//! `3/4 → 2/4 → 1/4` 逐档收紧重扫（含初值共 4 次），并把每次的墙占比一起打出来——
//! 单看一次的失败信息分不清"墙太稀"还是"墙太碎"。

use anyhow::Result;

use super::cloud::WorkDomain;
use super::depth_img::fill_domain_holes;
use super::skel::label_components;
use super::stat::{cmp_f64, quantile_sorted};
use super::wall::{dump_mask_to, depth_step_wall, repair_walls, WallRepair};

/// 域的四至（`min_x, max_x, min_y, max_y`）；空域返回 `None`。
pub(super) fn domain_bbox(
    inside: &[bool],
    w: usize,
    h: usize,
) -> Option<(usize, usize, usize, usize)> {
    let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0usize, usize::MAX, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if inside[y * w + x] {
                any = true;
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
    }
    any.then_some((x0, x1, y0, y1))
}

/// 域的四至是否**贴到图像边界**（`m` 像素内视为贴边）。
///
/// # 这个判据在判断什么
///
/// **台阶墙有没有把工件围住。** 围住了，域就是被四面墙夹出来的，四至都远离图像边缘；
/// 没围住（工件越出视场），那个方向没有墙，射线扫描会让域一路扩到图像边界。
///
/// # 为什么用四至而不是"边缘像素占比"（第一版用的是比例，实测有致命弱点）
///
/// 比例会被域的面积稀释：**单边**贴边时，域贴左边一列只占 `5/域宽`。以 1280×800、
/// 域 492×469 为例，贴左边是 `5×469/230748 = 1.0%`，贴上下是 `0.7%`——**四边全贴也才 ~3.4%**。
/// 也就是说 ">8%" 这道门在真实尺寸的域上几乎永远打不开，"工件越出视场"反而判不出来。
/// 四至是**布尔**信号，不随域大小稀释：只要有一条边落在图像边界 `m` px 内就成立。
///
/// # 阈值
///
/// `m = 5px`：`ray_scan_domain` 用 5px 宽的射线带（`RAY_HALF = 2`）并内缩 1px，
/// 所以墙即使贴在最外侧，域的四至至少离边缘 3px；取 5 给 2px 余量。
pub(super) fn domain_hits_border(inside: &[bool], w: usize, h: usize, m: usize) -> bool {
    match domain_bbox(inside, w, h) {
        Some((x0, x1, y0, y1)) => x0 < m || y0 < m || x1 + m >= w || y1 + m >= h,
        None => false,
    }
}


/// 阶段 5：台阶墙 + 四方向射线扫描取域（域选不出来时按 `3/4 → 2/4 → 1/4` 逐档收紧重扫，
/// 连同初值一共 4 次尝试）。
pub(super) fn find_work_domain(
    cfg: &crate::config::AppConfig,
    h_plane: &[f64],
    z_smooth: &[f64],
    dw: usize,
    dh: usize,
    geom_shrink_px: usize,
) -> Result<WorkDomain> {
    // ---- 2.3) 窗口累积差找台阶（墙）----
    //
    // 判据是 `|h(i+W) − h(i)| > 跳变量`，不是相邻像素差：深度边缘的过渡被相机飞点与
    // D2C 对齐摊开到 5~20 像素，相邻一阶差只剩 1~4mm，固定阈值抓不住；窗口累积差判的是
    // "这一段总共跨了多少"，与过渡带多宽无关，陡台阶与缓过渡都能触发。
    //
    // 窗口只负责**判定**，落点是窗口内梯度最大处的 **1px**；外面再套 1px 膨胀把锯齿缝补上
    // （落点逐行独立，噪声会让相邻行差 2px 以上，不补就闭合不了、域选空）。
    //
    // **跳变量自适应**：固定值只对"工件高出背景 ≥ 该值"的场合成立。工件自身起伏 20mm 时，
    // 15mm 会把曲面切出假墙、把完整工件劈成两块（离线实测 22492 → 6377px，跌破 5% 面积门槛）。
    // 自适应把初值绑在**本帧实际落差**上：`0.4 × (h 的 P2~P98 跨度)`，夹在 6mm 与配置值之间。
    // 域选择失败时把跳变按 `× 3/4 → × 2/4 → × 1/4` 逐档收紧再扫（含初值共 4 次尝试），
    // 见下面的重扫循环。
    let win = cfg.vision.camera.depth.scan_step_window_px.max(1);
    let jump_cap = cfg.vision.camera.depth.scan_step_jump_mm;
    let (jump0, jump_how) = if cfg.vision.camera.depth.scan_step_jump_auto {
        adaptive_jump_traced(h_plane, jump_cap)
    } else {
        (jump_cap, format!("自适应已关（`scan_step_jump_auto=false`），固定取配置值 {jump_cap:.1}mm"))
    };
    println!("[深度] 跳变量：{jump0:.1}mm —— {jump_how}");
    let shrink = cfg.vision.camera.depth.domain_shrink_frac;

    // ---- 2.4) 内部区域：**四方向射线扫描 + 选域** ----
    //
    // 每行取最左/最右的墙、每列取最上/最下的墙，四方向共同约束出内部区域。
    //
    // **为什么不用 flood fill**：那要求墙连成闭环。工件表面噪声大时（σ_z 十几毫米）判据会在
    // 工件内部制造大量假墙，把内部切成几百个碎块，flood fill 拿到的内部只剩画面的一两个百分点。
    // 射线扫描**根本不看内部**——它只找每行/列最外侧那道墙，假墙都在内侧，不参与判断。
    //
    // **边界沿外轮廓走**：每行的落点取该行最外侧的墙，随行连续变化，所以得到的是轮廓而不是矩形；
    // 深度图清晰时贴着工件边缘，噪声只会让边界带锯齿。
    //
    // **唯一的形状失真在凹处**：工件有凹口时，只要该行左右、该列上下都有实体，凹口内仍会满足
    // 四方向约束而被算进来——结果近似凸包。凸形工件不受影响。
    //
    // **整段放在特征预检之前**：域选不出来，后面的挖洞、反投影、拟合全都没有意义，而特征
    // 检测要跑一遍 3.3 的流程（现场约 6 秒）。先确认域合格再跑，不合格立刻退出。
    //
    // **域收缩在扫描内部一次做完**（`shrink`）：逐行把 `left/right`、逐列把 `top/bottom`
    // 各内缩同样多的像素，所以拿到的域**天生不含墙两侧那圈过渡带**，下游（反投影、ROI
    // 有效率、补细缝、拟合）一次全部受益，且不额外遍历。边界处一个像素同时收到前景与背景
    // 的反射，是飞点最密的地方；把它排除掉改善的是**常数偏置**（离线：1.05 → 0.04mm），
    // 不是 rms——所以别指望它把 rms 压下去。
    //
    // **失败回退**：`jump` 定得太高墙就太稀、太低就假墙太多，两头都会让域选不出来。
    // 所以判失败（没围出内部 / 无满足面积门槛的域）时把 `jump` 按 `3/4`、`2/4`、`1/4`
    // 逐档收紧重扫（含初值共 4 次），并把每次的墙占比一起打出来——单看一次的失败信息
    // 分不清"墙太稀"还是"墙太碎"。逐档收紧而不是一次跳到底：跳变越低墙越密（假墙越多），
    // 但越能抓住被噪声摊开的缓过渡台阶，先看紧一档够不够，再决定要不要继续降。
    let mut tries: Vec<DomainTry> = Vec::with_capacity(4);
    let mut jump_used = jump0;
    let mut picked: Option<DomainPick> = None;
    // 定案那次的墙图，给域内分层用（"两层交界是否落在台阶墙上"是它的核心判据）
    let mut wall_used: Option<Vec<bool>> = None;
    // ---- 几何收缩的**自动判据**（只在第一次尝试时定，4 档共用）----
    //
    // 几何项 `h·tanθ` 补的是"斜视时工件远侧挡住的那条台面带"。但台阶墙一旦**闭合到了
    // 工件真实边缘**，那条带就已经被射线扫描排除了，再按 `h·tanθ` 收一遍切掉的是
    // **工件本身**。判据就是"域贴不贴视场边界"：
    //   · 贴边 → 台阶墙没闭合，域其实延伸到了视场外，必须追加几何项；
    //   · 不贴边 → 台阶墙找到了真实边缘，几何项纯属损伤。
    //
    // 实测（201210 泡沫塑料，工件 224×216mm 完整在视场内、高 38mm、倾角 1.5~21°）：
    // 无条件追加几何项时单视位点云 107949 → 97517（-9.7%），rms 几乎不变（0.667→0.664），
    // 但**外推稳定性 S5 从 3.53mm 恶化到 7.05mm（+100%）**——面参数域被切小，边缘外推变差。
    let mut geom_used = 0usize;
    let mut geom_decided = false;
    for k in 0..4 {
        // k=0 原值、k=1 ×3/4、k=2 ×2/4、k=3 ×1/4
        let jump_try = jump0 * (4 - k) as f64 / 4.0;
        // 本档与初值相同时（`jump0` 极小）省掉后续尝试却仍要报告，所以用 `> 1e-9` 判重
        if k > 0 && (jump_try - jump0).abs() <= 1e-9 {
            break;
        }
        // 台阶墙**判断**（1px 落点）与**剔除修补**分两步留 trace：前端页签 A 能直接对比
        // "判出来的墙"和"修完的墙"，缺口在原始图上一眼可见，不用猜是哪一步动的手。
        let wall_judged = depth_step_wall(h_plane, dw, dh, win, jump_try);
        // 修复直接从 **1px 落点**开始：内部先 8 邻域扩张到 3px、再细化剪枝，
        // 扩张这一步就是用来吸掉"逐行独立落点"之间的 1~2px 缝，不需要外面先膨胀一次。
        let (wall, rep) = repair_walls(h_plane, &wall_judged, dw, dh, jump_try, win);
        let n_wall = wall.iter().filter(|&&b| b).count();
        if !geom_decided {
            geom_decided = true;
            if geom_shrink_px > 0 {
                let (probe, _) = ray_scan_domain(&wall, dw, dh, shrink, 0);
                let hits = domain_hits_border(&probe, dw, dh, 5);
                if hits {
                    geom_used = geom_shrink_px;
                    let bb = domain_bbox(&probe, dw, dh);
                    println!(
                        "[深度] 几何收缩：工作面四至 x[{}, {}] y[{}, {}] 贴视场边界（{}×{}）—— \
                         台阶墙未闭合，追加几何项 {geom_shrink_px}px",
                        bb.map(|b| b.0).unwrap_or(0),
                        bb.map(|b| b.1).unwrap_or(0),
                        bb.map(|b| b.2).unwrap_or(0),
                        bb.map(|b| b.3).unwrap_or(0),
                        dw, dh
                    );
                } else {
                    let bb = domain_bbox(&probe, dw, dh);
                    println!(
                        "[深度] 几何收缩：工作面四至 x[{}, {}] y[{}, {}] 未贴边界（{}×{}）—— \
                         台阶墙已找到真实边缘，**不追加**几何项\
                         （再收缩会切掉工件本身：实测 S5 3.53→7.05mm）",
                        bb.map(|b| b.0).unwrap_or(0),
                        bb.map(|b| b.1).unwrap_or(0),
                        bb.map(|b| b.2).unwrap_or(0),
                        bb.map(|b| b.3).unwrap_or(0),
                        dw, dh
                    );
                }
            }
        }
        let (inside, margin) = ray_scan_domain(&wall, dw, dh, shrink, geom_used);
        let n_inside = inside.iter().filter(|&&b| b).count();
        let (label, _max_label, _max_n) = label_components(&inside, dw, dh);
        let n_dom = label.iter().copied().max().unwrap_or(0);
        let (best_label, best_n) = pick_work_domain(&label, z_smooth, dw * dh, n_dom);
        let ok = n_inside > 0 && best_n >= 9;
        println!(
            "[深度] 台阶/域（第 {} 次）：窗口 {win}px、跳变 >{jump_try:.1}mm、收缩 {shrink_pct:.1}%\
             （{mx}×{my}px）→ 墙 {n_wall} 像素（{wpct:.1}%）、内部 {n_inside} 像素、域 {n_dom} 个、\
             最大 {best_n} 像素（{bpct:.1}% 全帧）{verdict}",
            k + 1,
            shrink_pct = 100.0 * shrink,
            mx = margin[0],
            my = margin[1],
            wpct = 100.0 * n_wall as f64 / (dw * dh).max(1) as f64,
            bpct = 100.0 * best_n as f64 / (dw * dh).max(1) as f64,
            verdict = if ok { "" } else { " → 判失败" }
        );
        if rep.dropped > 0 || rep.links > 0 {
            println!(
                "[深度] 墙修复（第 {} 次）：段 {}（剔假墙 {} = 无落差 {} + 太短 {}）、端点 {}、\
                 补缺口 {} 处、仍悬空 {}",
                k + 1,
                rep.segs,
                rep.dropped,
                rep.dropped_flat,
                rep.dropped_short,
                rep.ends,
                rep.links,
                rep.dangling
            );
        }
        tries.push(DomainTry { jump: jump_try, n_wall, n_inside, n_dom, best_n });
        if ok {
            jump_used = jump_try;
            // 分层判据看的仍是**全量**墙：早停墙只剩最外侧边界，内部两层交界不在墙上。
            wall_used = Some(wall.clone());
            picked = Some(DomainPick { label, best_label, best_n });
            trace_domain_stages(dw, dh, &wall_judged, &wall, &inside, &rep);
            break;
        }
        if k + 1 < 4 {
            println!(
                "[深度] 跳变 {jump_try:.1}mm 选不出工作面 → 降到 {:.1}mm（× {}/4）再扫一次",
                jump0 * (3 - k) as f64 / 4.0,
                3 - k
            );
        }
    }
    let picked = match picked {
        Some(p) => p,
        None => {
            // 四档都失败：把每次的四个指标并排打出来，这样才能判断往哪个方向调。
            let detail = tries
                .iter()
                .map(|t| {
                    format!(
                        "jump {:.1}mm → 墙 {:.2}% / 内部 {} / 域 {} / 最大域 {}px",
                        t.jump,
                        100.0 * t.n_wall as f64 / (dw * dh).max(1) as f64,
                        t.n_inside,
                        t.n_dom,
                        t.best_n
                    )
                })
                .collect::<Vec<_>>()
                .join("；");
            anyhow::bail!(
                "{} 档台阶判据都选不出工作面（窗口 {win}px、收缩 {:.1}%，全帧 {dw}×{dh}）：\n        \
                 {detail}\n        \
                 判据：① 必须围出内部区域（每行/每列都得有墙）；② 最大域面积 ≥ 5% 全帧、≥ 9 像素。\n        \
                 排查：墙占比 < 0.5% 说明跳变量太高（判据跨不过去）——把 `scan_step_jump_mm` 调小，\
                 或确认 `scan_step_jump_auto` 是开的；墙占比 > 8% 但域碎成几百块说明假墙太多\
                 （工件表面噪声主导），先解决材质/照明而不是继续调判据；\
                 域贴到画面四边说明工件没被相机覆盖完。",
                tries.len(),
                100.0 * shrink
            )
        }
    };
    let n_wall = tries.last().map(|t| t.n_wall).unwrap_or(0);
    Ok(WorkDomain {
        label: picked.label,
        best_label: picked.best_label,
        best_n: picked.best_n,
        wall: wall_used.unwrap_or_else(|| vec![false; dw * dh]),
        jump_used,
        jump0,
        jump_cap,
        win,
        n_wall,
    })
}

/// 阶段 5 的三组埋点：台阶墙原始落点（`07a`）→ 剔除修补后（`07b`）→ 射线域掩膜（`08`）。
fn trace_domain_stages(
    dw: usize,
    dh: usize,
    wall_judged: &[bool],
    wall: &[bool],
    inside: &[bool],
    rep: &WallRepair,
) {
    let n = |m: &[bool]| m.iter().filter(|&&b| b).count();
    crate::trace::stage_mask_raw("step_07a_wall", wall_judged, dw, dh);
    crate::trace::stage_json(
        "step_07a_wall",
        serde_json::json!({
            "n_wall": n(wall_judged),
            "width": dw, "height": dh,
            "note": "台阶墙判据的原始 1px 落点（未膨胀、未修补；缺口在这一步就能看到）"
        }),
    );
    crate::trace::stage_mask_raw("step_07b_wall_fix", wall, dw, dh);
    crate::trace::stage_json(
        "step_07b_wall_fix",
        serde_json::json!({
            "n_wall": n(wall),
            "segments": rep.segs, "dropped": rep.dropped,
            "dropped_flat": rep.dropped_flat, "dropped_short": rep.dropped_short,
            "ends": rep.ends, "links": rep.links, "dangling": rep.dangling,
            "width": dw, "height": dh,
            "note": "剔除假墙（无落差/太短）后把端点按最短距离连回闭环，再膨胀到 2px"
        }),
    );
    crate::trace::stage_mask_raw("step_08_domain", inside, dw, dh);
    crate::trace::stage_json(
        "step_08_domain",
        serde_json::json!({"n_domain": n(inside), "width": dw, "height": dh, "note": "射线域掩膜（原始 0/1 u8 见同名 .u8）"}),
    );
}

/// 阶段 6：域内分层（剔掉混进域内的背景/桌面）+ 细缝补齐，并打印"外轮廓定案"。
pub(super) fn apply_domain_layers(
    cfg: &crate::config::AppConfig,
    z_mm: &[f64],
    z_smooth: &[f64],
    dom: WorkDomain,
    dw: usize,
    dh: usize,
) -> WorkDomain {
    let WorkDomain {
        mut label,
        mut best_label,
        wall,
        jump_used,
        jump0,
        jump_cap,
        win,
        n_wall,
        ..
    } = dom;
    // 域内分层：域选择只保证"墙之间"，不保证"墙之间只有工件"。这里把混进来的
    // 背景/桌面按 z 分层剔掉（判据与取舍见 `split_domain_layers` 的函数头）。
    let wall_used = wall;
    let (bl, best_n, n_dom, layer_note) = split_domain_layers(
        z_smooth,
        &wall_used,
        &mut label,
        best_label,
        dw,
        dh,
        cfg.vision.camera.depth.domain_layer_gap_mm,
        cfg.vision.camera.depth.domain_layer_min_keep,
    );
    best_label = bl;
    if let Some(note) = &layer_note {
        println!("[深度] 域内分层：{note}");
    }
    crate::trace::stage_json(
        "step_09_layers",
        serde_json::json!({
            "n_dom": n_dom,
            "best_n": best_n,
            "layer_note": layer_note.clone().unwrap_or_default(),
            "note": "域内分层后的最终域（label==best_label，掩膜见 step_09_layers.png）",
        }),
    );
    // 内部仍可能有 1~2 像素的窄缝，按 8 邻域再补一遍
    let filled_seam = fill_domain_holes(z_mm, &mut label, best_label, dw, dh);
    // 真正用于抽稀/反投影的域掩膜（`label == best_label`，分层与补缝之后）
    {
        let m: Vec<bool> = label.iter().map(|&v| v == best_label).collect();
        crate::trace::stage_mask_raw("step_09_layers", &m, dw, dh);
    }
    println!(
        "[深度] 外轮廓定案：jump {jump_used:.1}mm（配置上限 {jump_cap:.1}）、墙 {n_wall} 像素、\
         域 {n_dom} 个、最大 {best_n} 像素（{:.1}% 全帧）、细缝补 {filled_seam} 像素{}",
        100.0 * best_n as f64 / (dw * dh).max(1) as f64,
        if (jump_used - jump0).abs() > 1e-9 {
            format!("——**已回退**（初值 {jump0:.1}mm 失败）")
        } else {
            String::new()
        }
    );
    // 调试落图：域掩膜（`DSH_DOMAIN_DUMP=<目录>`，格式同 `dump_mask`）
    if std::env::var_os("DSH_DOMAIN_DUMP").is_some() {
        let m: Vec<bool> = label.iter().map(|&l| l == best_label).collect();
        dump_mask_to("DSH_DOMAIN_DUMP", "dom_workface", &m, dw, dh, None);
    }
    WorkDomain {
        label,
        best_label,
        best_n,
        wall: wall_used,
        jump_used,
        jump0,
        jump_cap,
        win,
        n_wall,
    }
}

/// **梯度剔除**：把域内陡变带（垂直侧面投影 + 棱边混合像素）从工作面里剔掉。
///
/// # 与台阶墙的分工
///
/// 台阶墙找的是"每行/列**最外侧**那道墙"，也就是域的**边界**；而方形工件的侧面在高度场上
/// 是一条落在**域内部**的垂直带（1 格宽），台阶墙看不见它——它两侧都有实体，射线扫描会
/// 把整条带都算进域内。梯度剔除补的正是这个缺口。
///
/// # 判据
///
/// `|∇z| > k × P99(|∇z|)`，只在**域内**算。侧面带在 1mm 网格上的 `|∇z| ≈ h/格`（40mm/格），
/// 而顶面自身起伏只有 1~2mm/格、噪声 1mm/格——信噪比 20:1，比逐点法向（Gemini 305 孔间
/// 法向夹角 p50 18.3°）可靠得多。所以这条路线**不违反**"法向永远由拟合面给"的架构决定：
/// 它用的是高度场的梯度，不是逐点法向。
///
/// # 上不上由 `ρ/γ` 决定（见 `cloud.rs`）
///
/// `ρ = D·sinθ / sqrt(域面积/π) > 1` 才可能有可见侧面；小倾角下侧面一个点都没有（实测
/// 15° 档侧面点占比 0.00%），此时剔除纯属误伤。
///
/// # 保护
///
/// 剔完只剩不到 `min_keep × 原面积` 时**放弃**：宁可留着侧面，也不要把工件削掉半块
/// （与 `split_domain_layers` 第 4 道门同思路）。
pub(super) fn cull_steep_band(
    mut dom: WorkDomain,
    h_plane: &[f64],
    w: usize,
    h: usize,
    k: f64,
    min_keep: f64,
) -> (WorkDomain, usize) {
    let area0 = dom.label.iter().filter(|&&l| l == dom.best_label).count();
    if area0 < 400 || k <= 0.0 {
        return (dom, 0);
    }
    // 域内 |∇z|（用中心差分；四邻任一无效则跳过该像素）
    let mut gmap = vec![f64::NAN; w * h];
    let mut grads: Vec<f64> = Vec::new();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            if dom.label[i] != dom.best_label {
                continue;
            }
            let (l, r, u, d) = (i - 1, i + 1, i - w, i + w);
            let ok = [i, l, r, u, d]
                .iter()
                .all(|&j| h_plane[j].is_finite() && h_plane[j].abs() < 1e5);
            if !ok {
                continue;
            }
            let gx = (h_plane[r] - h_plane[l]) * 0.5;
            let gy = (h_plane[d] - h_plane[u]) * 0.5;
            let g = (gx * gx + gy * gy).sqrt();
            gmap[i] = g;
            grads.push(g);
        }
    }
    if grads.len() < 200 {
        return (dom, 0);
    }
    grads.sort_by(cmp_f64);
    let thr = k * quantile_sorted(&grads, 0.99);
    if !(thr > 0.0) {
        return (dom, 0);
    }
    let mut to_cull: Vec<usize> = Vec::new();
    for i in 0..w * h {
        if dom.label[i] == dom.best_label && gmap[i].is_finite() && gmap[i] > thr {
            to_cull.push(i);
        }
    }
    let n_cull = to_cull.len();
    let area1 = area0.saturating_sub(n_cull);
    if (area1 as f64) < min_keep * area0 as f64 {
        // 剔得太多 → 认为"被剔的其实是工件主体"，整体放弃（此时 label 还没动，直接返回）
        println!(
            "[深度] 梯度剔除：阈值 {thr:.1}mm/px 会剔掉 {} px（占 {:.0}%），超过上限 → **放弃剔除**",
            n_cull,
            100.0 * n_cull as f64 / area0 as f64
        );
        return (dom, 0);
    }
    for i in to_cull {
        dom.label[i] = 0;
    }
    dom.best_n = area1;
    println!(
        "[深度] 梯度剔除：阈值 {thr:.1}mm/px（{k:.1}×P99），域 {} → {} px（剔 {n_cull}，{:.1}%）",
        area0,
        area1,
        100.0 * n_cull as f64 / area0 as f64
    );
    (dom, n_cull)
}


/// 一次"台阶判据 + 域选择"尝试的结果（失败回退时并排打印，见调用点）。
struct DomainTry {
    jump: f64,
    n_wall: usize,
    n_inside: usize,
    n_dom: u32,
    best_n: usize,
}

/// 定案的那一次尝试：连通域标签图 + 选中的域。
///
/// `n_dom` 不在这里存：域内分层会重建标签图（只剩一个域），所以域数由
/// [`split_domain_layers`] 的返回值决定，存在调用点的 `n_dom` 里。
struct DomainPick {
    label: Vec<u32>,
    best_label: u32,
    best_n: usize,
}

/// 台阶跳变量的**自适应初值**：`0.4 × (h 的 P2~P98 跨度)`，夹在 6mm 与配置上限之间。
///
/// 为什么取 `0.4`：背景到工件是一个满量程落差 `Δh`，而台阶判据真正要越过的是
/// "背景高度"与"工件边缘高度"之间的过渡；实测 0.4Δh 对 15~30mm 的落差都落在
/// 6~12mm 的合理区间，既不切不出墙，也不会把曲面起伏当台阶。
///
/// 为什么用 P2/P98 而不是 min/max：边缘飞点会把极值拉到几十毫米（现场见过 −598mm），
/// 用极值等于让一个坏像素决定整帧的判据。P2/P98 稳得多，代价是"工件只占画面 2% 以下"
/// 时 P98 仍落在背景上、跨度算不出来——那种情况本来就过不了 5% 面积门槛。
///
/// `cap_mm` 是配置里的 `scan_step_jump_mm`，作为**上限**：现场证明过 15mm 能用的场合，
/// 自适应不该反而往上走。
/// 只看数值的薄封装（生产走 [`adaptive_jump_traced`]，它还要生成日志）。
#[cfg(test)]
pub(super) fn adaptive_jump(h: &[f64], cap_mm: f64) -> f64 {
    adaptive_jump_traced(h, cap_mm).0
}

/// 与 [`adaptive_jump`] 同一条算法，额外返回"这个值是怎么来的"，供日志直接打印。
///
/// 必须把"撞上限"和"真是自适应算出来的"分开报：现场 49mm 的 `h` 跨度会算出 19.6mm，
/// 被上限 15mm 夹住——日志里如果只写 `jump 15.0mm`，读者会以为自适应在起作用，
/// 实际上它一直等于配置值，改了参数也不会变。
fn adaptive_jump_traced(h: &[f64], cap_mm: f64) -> (f64, String) {
    const MIN_MM: f64 = 6.0;
    let cap = cap_mm.max(MIN_MM);
    let mut v: Vec<f64> = h.iter().copied().filter(|&x| x != 0.0).collect();
    if v.len() < 1000 {
        return (cap, format!("有效点只有 {} 个（<1000），不估分位、直接用配置值", v.len()));
    }
    v.sort_by(cmp_f64);
    let (p2, p98) = (quantile_sorted(&v, 0.02), quantile_sorted(&v, 0.98));
    let span = (p98 - p2).abs();
    let raw = 0.4 * span;
    let jump = raw.clamp(MIN_MM, cap);
    let how = if raw > cap {
        format!(
            "h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm **撞上限 {cap:.1}**，取上限"
        )
    } else if raw < MIN_MM {
        format!(
            "h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm **撞下限 {MIN_MM:.1}**，取下限"
        )
    } else {
        format!("h P2..P98 = {p2:.1}..{p98:.1}mm（跨度 {span:.1}）→ 0.4×跨度 {raw:.1}mm")
    };
    (jump, how)
}

/// **四方向射线扫描**：每行取最左/最右的墙、每列取最上/最下的墙，四方向共同约束出内部区域。
///
/// 相比 [`super::skel::fill_enclosed_holes`]：**不要求墙连成闭环**。它只找每条扫描线上**最外侧**的那道墙，
/// 内部区域 = 「各行左右墙之间」∩「各列上下墙之间」。工件表面被噪声切出的碎墙全都在最外侧墙
/// 的内侧，射线根本不看它们——这正是它能在 σ_z 十几毫米的深度图上仍然选出完整域的原因。
///
/// **边界沿外轮廓走**：`left[y]`/`right[y]` 取的是第 y 行的最外侧墙，随行连续变化（实测该工件
/// 的 `left` 从 486 一路走到 463 再回来），不会退化成常数，所以拿到的是轮廓而不是矩形。
/// 噪声只会让边界出现锯齿，不会把形状改掉。
///
/// **唯一的形状失真在凹处**：工件若有凹口，只要该行左右两侧都有实体、该列上下两侧都有实体，
/// 凹口内的点仍会同时满足行、列约束而被包含进来——结果**近似凸包**，凹处被填平。凸形工件则
/// 严格贴轮廓。这个工件接近凸形，实测填充率 0.93 是它本身截面接近方形导致的，不是算法矩形化。
///
/// 某一行/列完全没有墙时，那一行/列不参与判断、整行整列都判为外部——那说明工件没被相机覆盖到，
/// 属于该失败的情形。
///
/// `shrink_frac` 是按**墙的 bbox 边长**向内收缩的比例（0 = 不收缩），见调用点
/// （`domain_shrink_frac`）的说明。
///
/// `geom_px` 是**几何自适应追加的收缩量**（像素，来自 `h·tanθ`，见 `domain_shrink_auto`）：
/// 斜视时工件在**远侧**挡住一片台面，带宽是 `h·tanθ`，固定比例（200mm 边 × 2% = 4mm）
/// 在 40mm 高方块 30° 斜视时只够覆盖 23mm 的 1/6。取 `max(比例像素, geom_px)`。
///
/// 返回值第二项是实际用上的 `[mx, my]`（像素），供日志核对"配置的比例到底落成了几个像素"。
pub(super) fn ray_scan_domain(
    wall: &[bool],
    w: usize,
    h: usize,
    shrink_frac: f64,
    geom_px: usize,
) -> (Vec<bool>, [usize; 2]) {
    // 每行最左/最右的墙；每列最上/最下的墙。`usize::MAX` 表示该行/列没有墙。
    let mut left = vec![usize::MAX; h];
    let mut right = vec![usize::MAX; h];
    let mut top = vec![usize::MAX; w];
    let mut bottom = vec![usize::MAX; w];

    // **射线宽度 5px**（半宽 2）：
    // - 行方向的射线是水平的，宽在垂直方向：行 y 的射线覆盖 y−2..=y+2 共 5 行；
    // - 列方向的射线是竖直的，宽在水平方向：列 x 的射线覆盖 x−2..=x+2 共 5 列。
    // 带内任一像素是墙就算该方向碰到墙——单行的孤立落点/锯齿会被 5 行（列）的带吸收，
    // 边界比"只看 1 行/1 列"更稳；代价是域边界取的是带内最外侧，会比单行版外扩最多 2px。
    const RAY_HALF: usize = 2;
    for y in 0..h {
        let y0 = y.saturating_sub(RAY_HALF);
        let y1 = (y + RAY_HALF).min(h - 1);
        for x in 0..w {
            if (y0..=y1).any(|yy| wall[yy * w + x]) {
                if left[y] == usize::MAX {
                    left[y] = x;
                }
                right[y] = x;
            }
        }
    }
    for x in 0..w {
        let x0 = x.saturating_sub(RAY_HALF);
        let x1 = (x + RAY_HALF).min(w - 1);
        for y in 0..h {
            if (x0..=x1).any(|xx| wall[y * w + xx]) {
                if top[x] == usize::MAX {
                    top[x] = y;
                }
                bottom[x] = y;
            }
        }
    }

    // 墙的 bbox：收缩量按它的边长算（与离线实验"掩膜按 bbox 收缩 5%"同口径）。
    let (mut bx0, mut by0, mut bx1, mut by1) = (w, h, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            if wall[y * w + x] {
                any = true;
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }
    // 一面墙都没有：直接返回空域（调用方按"没围出内部"处理，不再算收缩）
    if !any {
        return (vec![false; w * h], [0, 0]);
    }
    let f = shrink_frac.clamp(0.0, 0.45);
    let (bw, bh) = (bx1 - bx0 + 1, by1 - by0 + 1);
    let frac_x = ((bw as f64) * f).round() as usize;
    let frac_y = ((bh as f64) * f).round() as usize;
    // `geom_px == 0`（老行为 / 自适应关闭）时**逐位不变**：老逻辑允许比例项把域吃没，
    // 再由下面的 build 回退到不收缩。cap 只约束**几何项**——它来自 `h·tanθ`，
    // 在极端形状上可能远大于 bbox，需要挡住（上界 = bbox 边长 1/3，两侧各 1/3 才到中心）。
    let (mx, my) = if geom_px > 0 {
        (
            frac_x.max(geom_px).min((bw / 3).max(1)),
            frac_y.max(geom_px).min((bh / 3).max(1)),
        )
    } else {
        (frac_x, frac_y)
    };

    // 按 `[mx, my]` 生成内部区域：逐行把左右各内缩 `mx`，逐列把上下各内缩 `my`。
    let build = |mx: usize, my: usize| -> Vec<bool> {
        let mut inside = vec![false; w * h];
        for y in 0..h {
            if left[y] == usize::MAX {
                continue;
            }
            // `+1` 是原来"两端墙之间不含墙"的那 1px，再往内收 `mx`
            let lo = left[y].saturating_add(1 + mx);
            let hi = right[y].saturating_sub(mx);
            if lo >= hi {
                continue;
            }
            for x in lo..hi {
                if top[x] == usize::MAX {
                    continue;
                }
                if y > top[x].saturating_add(my) && y < bottom[x].saturating_sub(my) {
                    inside[y * w + x] = true;
                }
            }
        }
        inside
    };

    let inside = build(mx, my);
    if (mx > 0 || my > 0) && !inside.iter().any(|&b| b) {
        // 收缩把域吃没了（工件很小 / 贴边）：宁可多含一圈边缘，也不要在能出域时直接失败。
        // 这只在极小工件上发生，正常工件（域占 20% 左右）收缩 2% 不会到这里。
        println!(
            "[深度] 收缩 {:.1}%（{mx}×{my}px，按墙 bbox {}×{}）把域吃没了 → 本次按不收缩处理",
            100.0 * f,
            bx1 - bx0 + 1,
            by1 - by0 + 1
        );
        return (build(0, 0), [0, 0]);
    }
    (inside, [mx, my])
}

/// 从外轮廓里挑**工件工作面**：面积 ≥ 全帧 5%，且域内 z 均值**最小**（离相机最近）。
///
/// 输入是[`super::skel::fill_enclosed_holes`]填完孔洞的标签图，所以每个候选域已经是完整外轮廓，
/// 内部的沟槽/沉孔不会再把它切开。
///
/// 面积门槛必须够高：1% 时现场选中了 19248px/251.4mm 的小块（标定板/板面凸起），
/// 而真正的白板是 287589px/276.5mm。5%（约 5 万像素）能把这类小块全部滤掉。
/// 剩下多个候选时按 z 均值最小取——工件立在背景上，是画面里离相机最近的那一层。
fn pick_work_domain(label: &[u32], z: &[f64], total: usize, n_dom: u32) -> (u32, usize) {
    let n = n_dom as usize;
    let mut sum = vec![0.0f64; n + 1];
    let mut cnt = vec![0usize; n + 1];
    // 面积按**域内全部像素**算（孔洞填充进来的像素也算面积），z 均值只对真实深度点求
    let mut zc = vec![0usize; n + 1];
    for (idx, &l) in label.iter().enumerate() {
        let l = l as usize;
        if l == 0 {
            continue;
        }
        cnt[l] += 1;
        if z[idx] > 0.0 {
            sum[l] += z[idx];
            zc[l] += 1;
        }
    }
    let mut cands: Vec<(u32, usize, f64)> = (1..=n)
        .filter(|&l| cnt[l] * 20 >= total) // 面积 ≥ 5% 全帧
        .map(|l| {
            let zm = if zc[l] > 0 { sum[l] / zc[l] as f64 } else { f64::INFINITY };
            (l as u32, cnt[l], zm)
        })
        .collect();
    cands.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    if cands.len() > 1 {
        println!(
            "[深度] 候选域（像素/z均值，最近的在前）：{}",
            cands
                .iter()
                .take(5)
                .map(|c| format!("{}px/{:.1}mm", c.1, c.2))
                .collect::<Vec<_>>()
                .join("  ")
        );
    }
    if cands.is_empty() {
        // 没有候选是最难排查的一种：调用方只会拿到 0，看不出"是面积不够还是根本切太碎"。
        // 这里把**实际最大的域**和门槛一起报出来，一眼就能判断差多少。
        let (best_c, best_l) = (1..=n)
            .map(|l| (cnt[l], l))
            .max_by_key(|&(c, _)| c)
            .unwrap_or((0, 0));
        println!(
            "[深度] 无满足面积门槛的域：最大域 {} 像素（{:.2}% 全帧，门槛 {:.2}% = {} 像素），\
             共 {n} 个域；最大域 mean z = {:.1}mm",
            best_c,
            100.0 * best_c as f64 / total.max(1) as f64,
            100.0 * 0.05,
            total / 20,
            if best_l > 0 && zc[best_l] > 0 { sum[best_l] / zc[best_l] as f64 } else { f64::NAN }
        );
    }
    cands.first().map(|c| (c.0, c.1)).unwrap_or((0, 0))
}

/// Otsu 阈值：在 `vals` 的等宽直方图上找**最大类间方差**的分割点。
///
/// 用等宽直方图而不是对所有候选值逐一试：`z` 的有效位数只有 0.1mm，
/// 但取值可达几十万种；256 个 bin 在这个量程上分 bin 宽约 0.2mm，比量化步长还细。
///
/// 全等（`max == min`）时返回该值——调用方靠"两层均值差"判断值不值得分层，
/// 这里不需要为退化情形单独设计。
fn otsu_threshold(vals: &[f64]) -> f64 {
    const BINS: usize = 256;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in vals {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(hi > lo) {
        return lo;
    }
    let scale = (BINS as f64 - 1.0) / (hi - lo);
    let mut hist = vec![0usize; BINS];
    for &v in vals {
        hist[(((v - lo) * scale).round() as usize).min(BINS - 1)] += 1;
    }
    let total = vals.len() as f64;
    let sum_all: f64 = hist.iter().enumerate().map(|(i, &c)| i as f64 * c as f64).sum();
    let (mut w0, mut sum0, mut best_var, mut best_i) = (0.0_f64, 0.0_f64, -1.0_f64, 0usize);
    for (i, &c) in hist.iter().enumerate() {
        w0 += c as f64;
        if w0 == 0.0 {
            continue;
        }
        let w1 = total - w0;
        if w1 <= 0.0 {
            break;
        }
        sum0 += i as f64 * c as f64;
        let (m0, m1) = (sum0 / w0, (sum_all - sum0) / w1);
        let var = w0 * w1 * (m0 - m1) * (m0 - m1);
        if var > best_var {
            best_var = var;
            best_i = i;
        }
    }
    lo + best_i as f64 / scale
}

/// 域内**分层清理**：把混进工作面域的背景/桌面剔出去，只留下离相机最近的那层工件。
///
/// # 为什么需要
///
/// [`ray_scan_domain`] 只保证"每行/列最外侧墙之间"，不保证"墙之间只有工件"。画面里若还有
/// 桌面边缘、反光假墙、画面边界这些**更外侧的墙**，域会一路扩到它们那里，于是域内同时含
/// 工件与桌面两层。离线 5 组实测：域里混进 **20%~34%** 的桌面、两层相差
/// **12.7~18.7mm**。后果是二次面/ NURBS 面对的是"两个面拼一张面"——全场 `rms` 3.3~8.9mm，
/// 而主体 `rms` 只有 1.5mm。**加帧、加控制点密度、收缩、残差剔除都压不掉它**：
/// 收缩只动边缘（污染在域内部），剔除解决不了"两个面拼一张面"。
///
/// # 判据（四道，缺一不可）
///
/// 1. 对域内有效 `z` 做 [`otsu_threshold`]，一分二；
/// 2. 两层**均值差 ≥ `gap_mm`**——否则域内本就单峰，没有可分的；
/// 3. **两层的交界必须落在台阶墙上**（`frac_on_wall ≥ 0.35`）。这是"真两层"与
///    "连续曲面被 Otsu 硬切"的分水岭：工件立在桌面上，两者的交界就是台阶墙本身；
///    而马鞍面/抛物面这类连续曲面，Otsu 会把等值线切在曲面中间，那里根本没有墙。
///
///    **这一条是必须的**：马鞍面工件 z 跨度 19mm、Otsu 两层差 12.6mm，只按 1+2 判
///    就会把工件的远侧一半当成"桌面"剔掉——域从 200×200 缩成 200×130，点云缺一块，
///    配准后误差凭空翻倍。离线实测踩过这个坑。
///
///    统计交界时**无深度像素（`z <= 0`）不参与**：域是按墙几何圈的，里面的空洞/反光
///    失效像素同样属于本域，但它们既不在近层也不在远层，算进分母只会把比例稀释掉。
/// 4. 近层面积 ≥ `min_keep_frac` × 原面积，且只保留**最大连通域**（防反光把工件切碎）。
///
/// # 为什么取"离相机近"的那层
///
/// 这是本链路一直在用的物理先验（[`pick_work_domain`] 按域内 `z` 均值最小选域）：
/// 工件立在桌面上，它的工作面一定比周围的背景更靠近相机。例外是"工件在凹槽里"，
/// 那种场合第 4 条保护会挡住。
///
/// # 为什么不用"相邻像素差"分层
///
/// 台阶过渡带被噪声摊到 5~20px 宽（观测），相邻像素的差只有 1~4mm，
/// 用相邻差当判据永远跨不过那道坎。Otsu 看的是**整域分布**，不受过渡带宽影响。
///
/// 返回 `(新 best, 新面积, 新域数, 诊断说明)`；不做分层时原样返回前三个。
#[allow(clippy::too_many_arguments)]
fn split_domain_layers(
    z: &[f64],
    wall: &[bool],
    label: &mut [u32],
    best: u32,
    w: usize,
    h: usize,
    gap_mm: f64,
    min_keep_frac: f64,
) -> (u32, usize, u32, Option<String>) {
    let count = |label: &[u32], l: u32| label.iter().filter(|&&x| x == l).count();
    let area0 = count(label, best);
    if best == 0 || gap_mm <= 0.0 || area0 == 0 {
        return (best, area0, label.iter().copied().max().unwrap_or(0), None);
    }
    let n_dom_now = label.iter().copied().max().unwrap_or(0);
    // 域内有效的 z
    let mut zv: Vec<f64> = Vec::with_capacity(area0);
    for (i, &l) in label.iter().enumerate() {
        if l == best && z[i] > 0.0 {
            zv.push(z[i]);
        }
    }
    if zv.len() < 100 {
        return (best, area0, n_dom_now, None);
    }
    let thr = otsu_threshold(&zv);
    let (mut n_near, mut s_near, mut n_far, mut s_far) = (0usize, 0.0_f64, 0usize, 0.0_f64);
    for &v in &zv {
        if v <= thr {
            n_near += 1;
            s_near += v;
        } else {
            n_far += 1;
            s_far += v;
        }
    }
    if n_near == 0 || n_far == 0 {
        return (best, area0, n_dom_now, None);
    }
    let (m_near, m_far) = (s_near / n_near as f64, s_far / n_far as f64);
    let gap = m_far - m_near; // z 小 = 离相机近，所以"远层减近层"为正
    if gap.abs() < gap_mm {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm < {gap_mm:.0}mm（近层 {:.1}mm 占 {:.0}%），不分层",
                gap.abs(),
                m_near,
                100.0 * n_near as f64 / zv.len() as f64
            )),
        );
    }
    // 近层 mask
    let near: Vec<bool> = (0..label.len())
        .map(|i| label[i] == best && z[i] > 0.0 && z[i] <= thr)
        .collect();
    // 交界处有多少落在台阶墙上——真两层 vs 连续曲面的分水岭。
    //
    // **无深度像素不参与交界统计**：`label` 是墙几何圈出来的域，域内的空洞、反光失效、
    // 超量程像素（`z <= 0`）同样是 `label == best`，但它们既不在近层也不在远层，只是
    // 没测到。把它们算进分母会让 `frac_on_wall` 按"域内有效率"直接打折（现场有效率
    // 40%~60% → 分母翻倍），0.35 这道门几乎不可能通过，域内分层事实上是关着的。
    // 所以只统计**两端都有深度**的相邻对（近层像素本身已由 `near` 保证 `z > 0`）。
    let (mut n_border, mut n_on_wall) = (0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            if label[i] != best || !near[i] {
                continue;
            }
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let (nx, ny) = (x as isize + dx, y as isize + dy);
                if nx < 0 || ny < 0 || nx >= w as isize || ny >= h as isize {
                    continue;
                }
                let j = ny as usize * w + nx as usize;
                if label[j] != best || near[j] || z[j] <= 0.0 {
                    continue;
                }
                n_border += 1;
                if wall[j] {
                    n_on_wall += 1;
                }
            }
        }
    }
    let frac_on_wall = if n_border > 0 {
        n_on_wall as f64 / n_border as f64
    } else {
        0.0
    };
    if frac_on_wall < 0.35 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm，但交界只有 {:.0}% 落在台阶墙上（{} 像素交界）→ \
                 这是**连续曲面**被 Otsu 硬切（马鞍面/抛物面本身就跨十几毫米），不分层",
                gap.abs(),
                100.0 * frac_on_wall,
                n_border
            )),
        );
    }
    let area_near = near.iter().filter(|&&b| b).count();
    if (area_near as f64) < min_keep_frac * area0 as f64 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!(
                "域内两层差 {:.1}mm 且交界在墙上（{:.0}%），但近层只剩 {:.0}%（<{:.0}% 保护）——\
                 可能工件本身就在远侧，剔近层会删错",
                gap.abs(),
                100.0 * frac_on_wall,
                100.0 * area_near as f64 / area0 as f64,
                100.0 * min_keep_frac
            )),
        );
    }
    let (nl, nl_best, nl_n) = label_components(&near, w, h);
    if nl_best == 0 || nl_n < 9 {
        return (
            best,
            area0,
            n_dom_now,
            Some(format!("域内两层差 {:.1}mm 但近层连通域不足（最大 {nl_n}px），不分层", gap.abs())),
        );
    }
    // 重建 label：只留近层的最大连通域（编号统一成 1，其它域清掉——下游只用 best）
    for (i, &l) in nl.iter().enumerate() {
        label[i] = if l == nl_best { 1 } else { 0 };
    }
    (
        1,
        nl_n,
        1,
        Some(format!(
            "两层差 {:.1}mm（近层 {:.1}mm / 远层 {:.1}mm，阈值 {thr:.1}mm）、\
             交界 {:.0}% 落在台阶墙上 → **剔掉远层**：域 {}px → {}px（保留 {:.0}%），\
             剔掉的 {}px 是背景",
            gap.abs(),
            m_near,
            m_far,
            100.0 * frac_on_wall,
            area0,
            nl_n,
            100.0 * nl_n as f64 / area0 as f64,
            area0 - nl_n
        )),
    )
}
