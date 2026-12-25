//! 展示：终端拟合摘要 + 面片边界叠加到 MJPEG 预览。
//!
//! 这里**不参与任何计算**：改了它不影响拟合结果，只是"同样的数怎么给人看"。
//! 分开的理由就是这个——改打印格式时不该翻拟合代码，反之亦然。
//!
//! 两个函数都刻意只**读** `Surface`：`print_fit` 只打印，`show_patch_borders` 只往
//! overlay 里塞线段。

use crate::kernel::surface::Surface;

/// 打印一次拟合摘要（三来源共用）。
///
/// **必须同时报"全场"与"主体"两个 rms**：深度来源的面，全场 rms 里混着边缘飞点、
/// 主体 rms 才是识别与加工真正拿到的精度，两者能差 3 倍以上（离线实测 5.03 vs 1.54mm）。
/// 只报一个数会让人在两个方向上误判——看到 5mm 以为算法不行，看到 1.5mm 以为已经够用。
pub(crate) fn print_fit(s: &Surface) {
    for (i, p) in s.patches.iter().enumerate() {
        println!(
            "[面] 片{}：{} 点，rms {:.3}mm（**主体 {:.3}**，|e|>{:.0}mm 的占 {:.1}%）、\
             p50 {:.3} / p95 {:.3} / max {:.3}mm，偏置 {:+.3}mm，cond {:.1e}，domain u[{:.0},{:.0}] v[{:.0},{:.0}]",
            i + 1,
            p.fit.n,
            p.fit.rms_mm,
            p.fit.rms_body_mm,
            crate::kernel::surface::REJECT_MM,
            100.0 * p.fit.outlier_frac,
            p.fit.p50_mm,
            p.fit.p95_mm,
            p.fit.max_mm,
            p.fit.mean_signed_mm,
            p.fit.cond,
            p.domain[0],
            p.domain[1],
            p.domain[2],
            p.domain[3]
        );
    }
    // 主体 rms 与全场差 2 倍以上时点一句：这是"面形被坏点淹没"的典型形态，
    // 不是拟合算法的问题，加密度/加帧都压不下去（离线实验的结论）。
    if let Some(p) = s.patches.iter().find(|p| p.fit.rms_mm > 0.0) {
        if p.fit.rms_mm > 2.0 * p.fit.rms_body_mm.max(1e-9) && p.fit.outlier_frac > 0.2 {
            println!(
                "[面] 注意：全场 rms 是主体 rms 的 {:.1} 倍、离群率 {:.0}%——\
                 面形被不可信点主导。这一档加控制点密度 / 加帧都压不下来，\
                 要先解决材质与照明（喷哑光、改入射角），或换视位重拍",
                p.fit.rms_mm / p.fit.rms_body_mm.max(1e-9),
                100.0 * p.fit.outlier_frac
            );
        }
    }
    println!(
        "[面] surface_id={} model_id={}（{}）",
        s.surface_id,
        if s.model_id.is_empty() { "（一次性）" } else { s.model_id.as_str() },
        s.basis
    );
}

/// 把 `surface.patches` 的 `(u,v)` 定义域边界投到实时预览（可选显示件）。
///
/// **位姿用"识别那一刻的当前视位"**：调用方把识别时的控制器法兰位姿（`t_b_f`，mm）传进来；
/// 只有拿不到实时位姿时才退回 `current_state.json` 里最近一次记录（臂挪过会整体偏，仅兜底）。
/// 工件系用 `t_b_p_now()`：换件后自动跟着 `t_b_w_now` 走，不画在建面时的旧位置上。
/// 没内参 / 没手眼时静默返回，不阻断建面。
pub(crate) fn show_patch_borders(
    cfg: &crate::config::AppConfig,
    surface: &Surface,
    t_b_f_mm: Option<&crate::public::geom::Iso>,
) {
    let (Some(intr), Some(f_c)) = (
        cfg.vision.camera.intrinsics.as_ref(),
        cfg.vision.camera.to_flange.as_ref(),
    ) else {
        return;
    };
    let Ok(f_c) = crate::vision::pose7_to_iso(f_c) else { return };
    // 相机位姿：识别时读到的实时法兰位姿优先
    let t_b_f = match t_b_f_mm {
        Some(t) => *t,
        None => {
            let Ok(state) = crate::execution::load_state_file(&cfg.paths.current_state_json) else {
                return;
            };
            // 全 0 的关节角 = "还没读过状态"（不是真的停在零位），按它 FK 出来的框没有意义
            if !state.current.iter().any(|v| v.abs() > 1e-9) {
                return;
            }
            let Ok(mut solver) = crate::public::utils::FkSolver::new() else { return };
            let Ok(fk) = solver.fk(&state.current) else { return };
            crate::vision::iso_from_fk(&fk.translation.vector, fk.rotation)
        }
    };
    // 当前工件位置下的 `p` 系 → 基座（首件 = `t_b_p`，换件后 = `t_b_w_now · t_b_w⁻¹ · t_b_p`）
    let Ok(t_b_p_now) = surface.t_b_p_now() else { return };
    let t_b_p_now = t_b_p_now.into_inner();
    // 局部（= `p`）系 → 相机：`t_ci_b · t_b_p_now`（平移都是 mm，与内参同一口径）。
    //
    // **不要再乘 `patch.frame`**：`frame` 恒等于 `t_b_p`（`Surface::compile` 加载时校验），
    // 而 `t_b_p_now` 已经把"建面时的 p 系"搬到了当前工件位置；再乘一次 frame 等于把 p→b
    // 套两遍，边界会整体飞出视野（这就是"叠加位置对不上"的来源）。
    let t_ci_b = (t_b_f * f_c).inverse();
    let t_ci_local = t_ci_b * t_b_p_now;

    // 边界与网格都取**曲面上的点**（`hit_uv` 给的是 `p` 系米点），不是切平面上的 `(u,v,0)`——
    // 曲面越陡，切平面近似偏得越多。每条线 8mm 一段采样，网格间距 10mm。
    const SAMPLE_MM: f64 = 8.0;
    const GRID_MM: f64 = 10.0;
    const MAX_GRID_LINES: usize = 20; // 每方向上限，避免大面把预览画糊
    /// 相邻采样点允许的屏幕跳变（像素）。8mm 采样在 225mm 视距、fx≈632 下约 22px；
    /// 35px 留 1.5 倍余量，再大就是投影/段命中出了问题——宁可断线，也不要拉一条短而乱的线。
    const MAX_JUMP_PX: f64 = 35.0;

    let mut segments = Vec::new();
    for patch in &surface.patches {
        let project = |u: f64, v: f64| -> Option<[f64; 2]> {
            let (p, _n, _s, _t) = patch.hit_uv(u, v)?;
            let p_mm = p * 1000.0;
            crate::vision::pnp::project(&t_ci_local, &[p_mm.x, p_mm.y, p_mm.z], intr)
        };
        // 沿 (a → b) 采样成折线；投影断掉的地方不连线（别把相机后面的点连进来）。
        // 另外：相邻 8mm 采样点在画面上不可能跳很远——**跳变就断线**，否则一次段命中错位
        // 会在画面上拉出一条贯穿全图的斜线。
        let draw = |segments: &mut Vec<[crate::vision::overlay::Px; 2]>,
                    a: (f64, f64),
                    b: (f64, f64)| {
            let len = (b.0 - a.0).hypot(b.1 - a.1).max(1e-9);
            let n = ((len / SAMPLE_MM).ceil() as usize).clamp(1, 64);
            let mut prev: Option<[f64; 2]> = None;
            for i in 0..=n {
                let t = i as f64 / n as f64;
                match project(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t) {
                    Some(px) => {
                        if let Some(q) = prev {
                            if (px[0] - q[0]).hypot(px[1] - q[1]) <= MAX_JUMP_PX {
                                segments.push([
                                    crate::vision::overlay::Px::new(q[0], q[1]),
                                    crate::vision::overlay::Px::new(px[0], px[1]),
                                ]);
                            }
                        }
                        prev = Some(px);
                    }
                    None => prev = None,
                }
            }
        };
        let [u0, u1, v0, v1] = patch.domain;

        // 1) 定义域边界
        draw(&mut segments, (u0, v0), (u1, v0));
        draw(&mut segments, (u1, v0), (u1, v1));
        draw(&mut segments, (u1, v1), (u0, v1));
        draw(&mut segments, (u0, v1), (u0, v0));

        // 2) 内部曲面网格：u 方向等参线（固定 u，v 走一遍）与 v 方向等参线（固定 v）
        let nu = (((u1 - u0) / GRID_MM).floor() as usize).min(MAX_GRID_LINES);
        for k in 1..=nu {
            let u = u0 + (u1 - u0) * k as f64 / (nu + 1) as f64;
            draw(&mut segments, (u, v0), (u, v1));
        }
        let nv = (((v1 - v0) / GRID_MM).floor() as usize).min(MAX_GRID_LINES);
        for k in 1..=nv {
            let v = v0 + (v1 - v0) * k as f64 / (nv + 1) as f64;
            draw(&mut segments, (u0, v), (u1, v));
        }
    }

    if segments.is_empty() {
        println!("[预览] 面片边界不在当前视野里（定义域覆盖全视野时没有边界可画）");
        return;
    }
    let n_seg = segments.len();
    let mut ov = crate::vision::overlay::Overlay::new();
    ov.segments = segments;
    crate::vision::overlay::set(ov);
    println!(
        "[预览] 面片边界 + 内部网格已叠加到 http://127.0.0.1:8080（{} 片、{n_seg} 段线；按识别时的当前视位）",
        surface.patches.len()
    );
}
