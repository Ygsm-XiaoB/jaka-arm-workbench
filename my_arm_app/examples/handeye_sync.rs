//! 同步性排查（只读诊断程序）。
//!
//! 只读：**不动机械臂、不改 config**。五段：
//! - A) TCP 状态读取 ×40：请求-回执 RTT、相邻帧关节角抖动 dq
//! - B) 取帧 ×40：阻塞等待、帧号跳变、t_host 间隔、亮度、相邻帧灰度差
//! - C) 组合：读状态 → 立刻抓帧，量图像相对 read 完成的偏移
//! - D) 静止 PnP 重复性 ×30：同一姿态连续帧的 `T_c_t` 散布
//! - E) FK 绝对精度：自算（bullet + URDF）vs 控制器上报的法兰位姿
//!
//! 用法：`handeye_sync.exe`（无参数）。
//!
//! 源码位置：本文件（`examples/handeye_sync.rs`，与业务入口一起编，cargo 自动发现，
//! `Cargo.toml` 里没有 `[[example]]` 条目）。构建：
//! `cargo +nightly build --release --example handeye_sync --features vision_cv`；
//! 产物 `target/<profile>/examples/handeye_sync.exe`。
//!
//! 为什么留成独立程序：前四段离不开相机取帧与棋盘格检测、E 段离不开 bullet FK，
//! 只有 Rust 侧能做；两个自动标定流程已并入视觉端（`src/vision/auto_calib.rs`），
//! 诊断入口不宜混进业务菜单。
//!
//! **必须用 release**：debug 下 JPEG 解码只有 1.6fps，B/D 段全部失真。

use std::sync::{Arc, Mutex};

use libjaka::JakaA5;
use my_arm_app::config;
use my_arm_app::execution::read_robot_state;
use my_arm_app::planning::KinematicsSolver;

fn main() -> anyhow::Result<()> {
    let cfg = config::config();
    let robot = Arc::new(Mutex::new(JakaA5::new(&cfg.execution.jaka_ip)));

    let q0 = read_robot_state(&robot)?;
    println!("[状态] 当前关节（deg）：");
    for (i, v) in q0.iter().enumerate() {
        print!("  J{}={:.2}", i + 1, v.to_degrees());
    }
    println!();

    let intr = cfg
        .vision
        .camera
        .intrinsics
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("config 里没有内参，请先做 1 calib"))?;
    println!(
        "[内参] fx={:.2} fy={:.2} cx={:.2} cy={:.2}",
        intr.fx, intr.fy, intr.cx, intr.cy
    );

    let mut src = my_arm_app::vision::open_source(&cfg.vision.camera)?;
    println!("[相机] {}", src.describe());
    // 静止同步性排查：机械臂不动，只量两条链路各自的节拍与时延。
    // A 量 TCP 状态读取的更新节奏（影响 FK 用的 q 有多新）；B 量取帧节奏；
    // C 量"读完状态立刻抓帧"的组合时延（图像相对 FK 的时间差）。
    {
        use std::time::Instant;
        fn stat3(v: &mut [f64]) -> (f64, f64, f64) {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            (v[0], v[v.len() / 2], v[v.len() - 1])
        }

        println!("\n[同步] A) TCP 状态读取 × 40（请求-回执，串行）");
        let mut rtts: Vec<f64> = Vec::new();
        let mut dqs: Vec<f64> = Vec::new();
        let mut prev = q0;
        for i in 0..40 {
            let t0 = Instant::now();
            let q = read_robot_state(&robot)?;
            let rtt = t0.elapsed().as_secs_f64() * 1000.0;
            let dq = q
                .iter()
                .zip(prev.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            rtts.push(rtt);
            dqs.push(dq);
            prev = q;
            if i < 3 || i + 3 >= 40 {
                println!("  #{i:02} rtt={rtt:6.2}ms  dq={dq:.3e} rad");
            }
        }
        let (a0, am, a1) = stat3(&mut rtts);
        let (_, dm, d1) = stat3(&mut dqs);
        println!("  RTT min/med/max = {a0:.2} / {am:.2} / {a1:.2} ms");
        println!("  dq  中位 {dm:.3e} rad，最大 {d1:.3e} rad（{:.4}°）", d1.to_degrees());

        println!("\n[同步] B) 取帧 × 40（阻塞等下一帧）");
        let mut waits: Vec<f64> = Vec::new();
        let mut gaps: Vec<f64> = Vec::new();
        let mut prev_t: Option<Instant> = None;
        let mut prev_seq: Option<u64> = None;
        let mut jump = 0u32;
        let mut none_cnt = 0u32;
        // 顺便量图像本身：亮度低会让自动曝光拉长 → 帧率骤降、
        // 运动时图像带拖影；帧间差则是"静下来没有"的直接证据。
        let mut lum: Vec<f64> = Vec::new();
        let mut img_diff: Vec<f64> = Vec::new();
        let mut prev_gray: Option<Vec<u8>> = None;
        for i in 0..40 {
            let t0 = Instant::now();
            match src.grab()? {
                Some(f) => {
                    let w = t0.elapsed().as_secs_f64() * 1000.0;
                    waits.push(w);
                    // 抽样（每 97 个像素取 1 个）算亮度与帧间差，避免拖慢主循环
                    let m = f.gray.iter().step_by(97).map(|&v| v as f64).sum::<f64>()
                        / f.gray.iter().step_by(97).count() as f64;
                    lum.push(m);
                    if let Some(pg) = &prev_gray {
                        let d = f
                            .gray
                            .iter()
                            .zip(pg.iter())
                            .step_by(97)
                            .map(|(a, b)| (*a as f64 - *b as f64).abs())
                            .sum::<f64>()
                            / f.gray.iter().step_by(97).count() as f64;
                        img_diff.push(d);
                    }
                    prev_gray = Some(f.gray.clone());
                    let gap = prev_t.map(|p| f.t_host.duration_since(p).as_secs_f64() * 1000.0);
                    if let Some(g) = gap {
                        gaps.push(g);
                    }
                    if let Some(ps) = prev_seq {
                        if f.seq != ps + 1 {
                            jump += 1;
                        }
                    }
                    prev_t = Some(f.t_host);
                    prev_seq = Some(f.seq);
                    if i < 3 || i + 3 >= 40 {
                        println!(
                            "  #{i:02} 阻塞 {w:5.1}ms  帧号 {}  t_host 间隔 {}  亮度 {m:5.1}",
                            f.seq,
                            gap
                                .map(|g| format!("{g:5.1}ms"))
                                .unwrap_or_else(|| "   —".into())
                        );
                    }
                }
                None => none_cnt += 1,
            }
        }
        let (b0, bm, b1) = stat3(&mut waits);
        println!("  阻塞 min/med/max = {b0:.1} / {bm:.1} / {b1:.1} ms；无帧 {none_cnt} 次");
        if !gaps.is_empty() {
            let (g0, gm, g1) = stat3(&mut gaps);
            println!("  t_host 间隔 min/med/max = {g0:.1} / {gm:.1} / {g1:.1} ms；跳号 {jump} 次");
        } else {
            println!("  t_host 间隔：样本不足");
        }

        println!("\n[同步] C) 组合：读状态 → 立刻抓帧 × 10");
        let mut comb: Vec<f64> = Vec::new();
        for i in 0..10 {
            let t0 = Instant::now();
            let _ = read_robot_state(&robot)?;
            let tr = t0.elapsed().as_secs_f64() * 1000.0;
            if let Some(f) = src.grab()? {
                // 帧的 t_host 相对「read 完成」的偏移：负 = 图像比 FK 新。
                let dt = f.t_host.duration_since(t0).as_secs_f64() * 1000.0 - tr;
                comb.push(dt);
                if i < 3 || i >= 7 {
                    println!("  #{i:02} read {tr:5.2}ms → 帧 t_host 相对 read 完成 {dt:+6.2}ms");
                }
            }
        }
        if !comb.is_empty() {
            let (c0, cm, c1) = stat3(&mut comb);
            println!("  帧相对 read 完成 min/med/max = {c0:.1} / {cm:.1} / {c1:.1} ms");
        }
        if !lum.is_empty() {
            let avg = lum.iter().sum::<f64>() / lum.len() as f64;
            println!("  图像平均亮度 {avg:.1}/255（暗光会把自动曝光拉长 → 帧率骤降 + 运动拖影）");
        }
        if !img_diff.is_empty() {
            let avg = img_diff.iter().sum::<f64>() / img_diff.len() as f64;
            println!("  相邻帧平均绝对差 {avg:.2} 灰阶（静止时应远小于 1）");
        }

        // D) 静止 PnP 重复性：同一姿态连续 30 帧，看 `T_c_t` 的散布。
        // 判读：静止散布 ≪ 批间散布（5~10mm）→ 问题在运动链；静止就抖 1~2mm → 图像/PnP。
        println!("\n[同步] D) 静止 PnP 重复性 × 30（同一姿态、连续帧）");
        let y_mm = cfg.vision.target.rows as f64 * cfg.vision.target.square_mm;
        let mut pts: Vec<[f64; 3]> = Vec::new();
        let mut quats: Vec<[f64; 4]> = Vec::new();
        let mut rms_v: Vec<f64> = Vec::new();
        let mut fail = 0u32;
        // 诊断"检出率只有 30~50%"：记录每帧亮度 / Otsu 阈值 / 检测规模，
        // 用成功帧与失败帧的对比区分"曝光没稳"（亮度漂移）、"阈值抖动"（otsu 漂移）、
        // "板面反光/遮挡"（blocks 多但 points 少）。
        let mut ok_lum: Vec<f64> = Vec::new();
        let mut ok_otsu: Vec<f64> = Vec::new();
        let mut fail_lum: Vec<f64> = Vec::new();
        let mut fail_otsu: Vec<f64> = Vec::new();
        let mut fail_blocks: Vec<f64> = Vec::new();
        let mut fail_pts: Vec<f64> = Vec::new();
        let mut detail: Vec<String> = Vec::new();
        for i in 0..30 {
            let Some(f) = src.grab()? else {
                fail += 1;
                continue;
            };
            let n = f.gray.len() as f64;
            let lum = f.gray.iter().map(|&v| v as f64).sum::<f64>() / n;
            let otsu = my_arm_app::vision::detect::otsu_threshold(&f.gray) as f64;
            let Ok(mut d) = my_arm_app::vision::detect::detect_board(
                &f.gray,
                f.w as usize,
                f.h as usize,
                &cfg.vision.target,
            ) else {
                fail += 1;
                fail_lum.push(lum);
                fail_otsu.push(otsu);
                fail_blocks.push(0.0);
                fail_pts.push(0.0);
                if i < 12 {
                    detail.push(format!("  #{i:02} 检测 Err              lum={lum:6.1} otsu={otsu:3.0}"));
                }
                continue;
            };
            // 与生产 `detect_and_solve`、`average_observation` 同一套
            // 板坐标系（原点=图像左下黑格、+X 右、+Y 上）。
            my_arm_app::vision::detect::normalize_board_frame(
                &mut d.points,
                &cfg.vision.target,
            );
            let np = d.points.len();
            if np < 40 {
                fail += 1;
                fail_lum.push(lum);
                fail_otsu.push(otsu);
                fail_blocks.push(d.blocks as f64);
                fail_pts.push(np as f64);
                if i < 12 {
                    detail.push(format!(
                        "  #{i:02} 点不足 {np:2} blocks={:3} span={}x{} reject={} lum={lum:6.1} otsu={otsu:3.0}",
                        d.blocks,
                        d.span_i,
                        d.span_j,
                        d.reject.unwrap_or("-")
                    ));
                }
                continue;
            }
            // PnP 选支不看深度（两支几何简并）；
            // 这里仍查一次深度只为打印，便于观察对齐是否正常。
            let npd = d.points.len() as f64;
            let dcu = d.points.iter().map(|p| p.u).sum::<f64>() / npd;
            let dcv = d.points.iter().map(|p| p.v).sum::<f64>() / npd;
            let depth_show = f.depth_at_color_median(dcu, dcv, 2);
            match my_arm_app::vision::pnp::solve_pnp_front_facing(
                &d.points,
                intr,
                cfg.vision.target.board_thickness_mm,
                y_mm,
            ) {
                Ok((iso, rms)) if rms < 3.5 => {
                    // 同一帧**重复解 4 次**：看求解器是否确定性。
                    // 若 4 次完全相同，则不同帧之间的差异全部来自图像/检测；否则是求解器有随机性。
                    if i == 0 {
                        for k in 0..4 {
                            if let Ok((iso2, rms2)) =
                                my_arm_app::vision::pnp::solve_pnp_front_facing(
                                    &d.points,
                                    intr,
                                    cfg.vision.target.board_thickness_mm,
                                    y_mm,
                                )
                            {
                                let t2 = iso2.translation.vector;
                                println!(
                                    "  [重复解 {k}] t=({:.3},{:.3},{:.3}) rms={rms2:.4}",
                                    t2.x, t2.y, t2.z
                                );
                            }
                        }
                    }
                    ok_lum.push(lum);
                    ok_otsu.push(otsu);
                    // 打印每帧的 t 与点数，
                    // 用来定位"静止 30 帧里 x 跳 116mm"到底是哪几帧、是不是缺角帧。
                    {
                        let tv = iso.translation.vector;
                        detail.push(format!(
                            "  #{i:02} OK {np:2} 点 orient={} rms={rms:4.2} t=({:.0},{:.0},{:.0}) |t|={:.1}",
                            d.orient,
                            tv.x, tv.y, tv.z, tv.norm()
                        ));
                        let _ = depth_show;
                    }
                    let t = iso.translation.vector;
                    let q = iso.rotation;
                    pts.push([t.x, t.y, t.z]);
                    quats.push([q.coords.x, q.coords.y, q.coords.z, q.w]);
                    rms_v.push(rms);
                }
                Ok((_, rms)) => {
                    fail += 1;
                    fail_lum.push(lum);
                    fail_otsu.push(otsu);
                    fail_blocks.push(d.blocks as f64);
                    fail_pts.push(np as f64);
                    if i < 12 {
                        detail.push(format!(
                            "  #{i:02} rms 太大 {rms:6.2}   lum={lum:6.1} otsu={otsu:3.0}"
                        ));
                    }
                }
                Err(e) => {
                    fail += 1;
                    fail_lum.push(lum);
                    fail_otsu.push(otsu);
                    fail_blocks.push(d.blocks as f64);
                    fail_pts.push(np as f64);
                    if i < 12 {
                        detail.push(format!("  #{i:02} PnP Err {e} lum={lum:6.1} otsu={otsu:3.0}"));
                    }
                }
            }
        }
        for s in &detail {
            println!("{s}");
        }
        if pts.len() >= 3 {
            let n = pts.len() as f64;
            let mean = [
                pts.iter().map(|p| p[0]).sum::<f64>() / n,
                pts.iter().map(|p| p[1]).sum::<f64>() / n,
                pts.iter().map(|p| p[2]).sum::<f64>() / n,
            ];
            let span = |i: usize| {
                let lo = pts.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min);
                let hi = pts.iter().map(|p| p[i]).fold(f64::NEG_INFINITY, f64::max);
                hi - lo
            };
            let maxdev = pts
                .iter()
                .map(|p| {
                    ((p[0] - mean[0]).powi(2) + (p[1] - mean[1]).powi(2) + (p[2] - mean[2]).powi(2))
                        .sqrt()
                })
                .fold(0.0f64, f64::max);
            let q0q = quats[0];
            let mut max_rot = 0.0f64;
            for q in &quats {
                let dot = (q[0] * q0q[0] + q[1] * q0q[1] + q[2] * q0q[2] + q[3] * q0q[3])
                    .abs()
                    .min(1.0);
                max_rot = max_rot.max(2.0 * dot.acos().to_degrees());
            }
            let (r0, rm, r1) = stat3(&mut rms_v);
            println!(
                "  有效 {} 帧 / 丢弃 {} 帧；rms min/med/max = {r0:.2} / {rm:.2} / {r1:.2} px",
                pts.len(),
                fail
            );
            // 成功帧 / 失败帧的亮度与 Otsu 对比
            if !ok_lum.is_empty() && !fail_lum.is_empty() {
                let (o0, om, o1) = {
                    let mut v = ok_lum.clone();
                    stat3(&mut v)
                };
                let (f0, fm, f1) = {
                    let mut v = fail_lum.clone();
                    stat3(&mut v)
                };
                let (to0, tom, to1) = {
                    let mut v = ok_otsu.clone();
                    stat3(&mut v)
                };
                let (tf0, tfm, tf1) = {
                    let mut v = fail_otsu.clone();
                    stat3(&mut v)
                };
                println!(
                    "  成功帧：亮度 {o0:.1}/{om:.1}/{o1:.1}，Otsu {to0:.0}/{tom:.0}/{to1:.0}"
                );
                println!(
                    "  失败帧：亮度 {f0:.1}/{fm:.1}/{f1:.1}，Otsu {tf0:.0}/{tfm:.0}/{tf1:.0}"
                );
                let (b0, bm, b1) = {
                    let mut v = fail_blocks.clone();
                    stat3(&mut v)
                };
                let (p0, pm, p1) = {
                    let mut v = fail_pts.clone();
                    stat3(&mut v)
                };
                println!(
                    "  失败帧：黑块 {b0:.0}/{bm:.0}/{b1:.0}，检出点 {p0:.0}/{pm:.0}/{p1:.0}"
                );
            }
            println!(
                "  T_c_t 均值 [x={:.2} y={:.2} z={:.2}] mm",
                mean[0], mean[1], mean[2]
            );
            println!(
                "  各轴极差 x={:.2} y={:.2} z={:.2} mm；到均值最大偏离 **{:.2} mm**",
                span(0),
                span(1),
                span(2),
                maxdev
            );
            println!("  姿态相对首帧最大差 **{max_rot:.3}°**");
            println!("  判读：静止散布若 ≪ 5~10mm（批间），瓶颈在运动链；若同量级，瓶颈在图像/PnP。");
        } else {
            println!("  ⚠ 有效帧不足（{} 帧），无法统计", pts.len());
        }

        // E) FK 绝对精度：自算（bullet + URDF）vs 控制器上报的法兰位姿。
        // 手眼只用"相对运动"，但 FK 的绝对偏差会顺着"相机刚性固定在法兰"的假设进入 T_f_c：
        // 控制器用的是厂商 DH，两者之差就是自算 FK 的绝对误差（≈ DH 长度/零点偏差）。
        println!("\n[同步] E) FK 绝对精度：自算 FK vs 控制器上报法兰位姿");
        let mut solver_fk = KinematicsSolver::new()?;
        match my_arm_app::execution::read_flange_pose7(&robot)? {
            Some(p) => {
                let ctrl = my_arm_app::vision::pose7_to_iso(&p)?;
                let fk2 = solver_fk.solve_fk(&q0)?;
                // `solve_fk` 出来是米，控制器口径（pose7_to_iso）是毫米：先统一到 mm。
                let fk_mm = fk2.translation.vector * 1000.0;
                let d = fk_mm - ctrl.translation.vector;
                let da = fk2.rotation.angle_to(&ctrl.rotation).to_degrees();
                println!(
                    "  自算 FK t=[{:.2}, {:.2}, {:.2}] mm",
                    fk_mm.x, fk_mm.y, fk_mm.z
                );
                println!(
                    "  控制器  t=[{:.2}, {:.2}, {:.2}] mm",
                    ctrl.translation.x, ctrl.translation.y, ctrl.translation.z
                );
                println!(
                    "  绝对偏差 |Δt|=**{:.2} mm**，Δθ=**{:.3}°**；分量 Δ=({:+.2}, {:+.2}, {:+.2}) mm",
                    d.norm(),
                    da,
                    d.x,
                    d.y,
                    d.z
                );
            }
            None => println!("  ⚠ 控制器没有返回 flange.meas.pose，跳过"),
        }
        println!("  取帧源状态：{}", src.describe());
        println!("\n[同步] 判读：静止时这些时延不产生误差；它们只在运动/跟随里变成 mm 级滞后。");
    }

    Ok(())
}
