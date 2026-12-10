//! 批量高保真渲染：五类立体标记 → 图像 + 精确像素标签。
//!
//! 用 rsbullet 的 TinyRenderer（3D 几何、材质、光照、阴影、2x 超采样），
//! 与 Python 光栅化数据互补：本工具产出"接近真实环境"的测试集。
//!
//! 用法：
//!   cargo +nightly run --release --example render_bench -- <out_dir> <n> <seed> <profile>
//!   profile ∈ normal/oblique/lowcontrast/glare/blur
//!
//! 输出：img_XXXXX.png（1280x800 灰度）+ img_XXXXX.json（目标 kind/u/v/r_px/axis/poly）。

#![allow(dead_code)]

#[path = "../sim_lab/common.rs"]
mod common;

use anyhow::{Context, Result};
use common::*;
use nalgebra as na;
use rsbullet::*;
use serde_json::json;
use std::path::{Path, PathBuf};

const W: usize = 1280;
const H: usize = 800;
const SS: usize = 2;
const FX: f64 = 646.23;
const FY: f64 = 646.23;
const CX: f64 = (W as f64 - 1.0) / 2.0;
const CY: f64 = (H as f64 - 1.0) / 2.0;
const DEG: f64 = std::f64::consts::PI / 180.0;

/// 工件局部轮廓（mm，以目标中心为原点）。
fn local_poly(kind: &str, r: f64) -> Vec<[f64; 2]> {
    match kind {
        "hole" => {
            let n = 48;
            (0..n)
                .map(|k| {
                    let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                    [r * a.cos(), r * a.sin()]
                })
                .collect()
        }
        "slot" => {
            let (a_len, b) = (r * 2.2, r * 0.75);
            let mut v = Vec::new();
            for k in 0..=24 {
                let th = -std::f64::consts::PI / 2.0
                    + std::f64::consts::PI * k as f64 / 24.0;
                v.push([a_len - b + b * th.cos(), b * th.sin()]);
            }
            for k in 0..=24 {
                let th = std::f64::consts::PI / 2.0
                    + std::f64::consts::PI * k as f64 / 24.0;
                v.push([-(a_len - b) + b * th.cos(), b * th.sin()]);
            }
            v
        }
        "rect" => {
            let (w, h) = (r * 2.4, r * 1.4);
            vec![[-w, -h], [w, -h], [w, h], [-w, h]]
        }
        "hex" => (0..6)
            .map(|k| {
                let a = 2.0 * std::f64::consts::PI * k as f64 / 6.0
                    + std::f64::consts::PI / 6.0;
                [r * a.cos(), r * a.sin()]
            })
            .collect(),
        "cross" => {
            let (arm, wd) = (r * 1.6, r * 0.45);
            vec![
                [-arm, -wd], [-wd, -wd], [-wd, -arm], [wd, -arm],
                [wd, -wd], [arm, -wd], [arm, wd], [wd, wd],
                [wd, arm], [-wd, arm], [-wd, wd], [-arm, wd],
            ]
        }
        _ => Vec::new(),
    }
}

fn add_prism(
    client: &mut PhysicsClient,
    r: f64,
    sides: usize,
    pose_m: &na::Isometry3<f64>,
    h_mm: f64,
    rgba: [f64; 4],
    spec: [f64; 3],
) -> Result<i32> {
    let r = r / 1000.0;
    let h = h_mm / 1000.0;
    let mut verts: Vec<[f64; 3]> = Vec::new();
    for k in 0..sides {
        let a = 2.0 * std::f64::consts::PI * k as f64 / sides as f64;
        verts.push([r * a.cos(), r * a.sin(), 0.0]);
        verts.push([r * a.cos(), r * a.sin(), h]);
    }
    let mut indices: Vec<i32> = Vec::new();
    for k in 1..sides - 1 {
        indices.extend([0, 2 * k as i32, 2 * (k + 1) as i32]);
        indices.extend([1, 2 * (k + 1) as i32 + 1, 2 * k as i32 + 1]);
    }
    for k in 0..sides {
        let a = 2 * k as i32;
        let b = 2 * ((k + 1) % sides) as i32;
        indices.extend([a, b, a + 1, b, b + 1, a + 1]);
    }
    let vis = client.create_visual_shape(
        &VisualGeometry::MeshData {
            vertices: &verts,
            indices: Some(&indices),
            normals: None,
            uvs: None,
            scale: [1.0, 1.0, 1.0],
        },
        Some(VisualShapeOptions { rgba, specular: spec, ..Default::default() }),
    )?;
    let p = *pose_m;
    let body = client.create_multi_body(&MultiBodyCreateOptions {
        base: MultiBodyBase { mass: 0.0, pose: p, visual_shape: VisualId(vis), ..Default::default() },
        ..Default::default()
    })?;
    Ok(body)
}

/// 场景：一块 130x100mm 工件面 + N 个立体标记，整体绕工件原点旋转 R_wc。
fn build_scene(
    client: &mut PhysicsClient,
    rng: &mut Rnd,
    profile: &str,
    r_wc: &na::Rotation3<f64>,
    d_mm: f64,
) -> Result<Vec<serde_json::Value>> {
    let obj_dark = match profile {
        "lowcontrast" => rng.unit() * 0.10 + 0.44, // 0.44~0.54
        _ => 0.0,                                   // 纯黑（TinyRenderer 的高光会把目标提亮，见 sim_lab/imaging）
    };
    let bg_gray = if profile == "lowcontrast" { 0.78 } else { 0.72 };
    // 背景台面（覆盖视场，避免 Otsu 跳到空场景）
    add_vis(
        client,
        &VisualGeometry::Box { half_extents: [1.0, 1.0, 0.01] },
        pose(0.0, 0.0, -0.012),
        [bg_gray, bg_gray, bg_gray, 1.0],
        [0.0, 0.0, 0.0],
    )?;
    // 工件面：顶面 z=-1mm（与目标底面留 1mm，深度缓冲 0.2mm 间隙不够，
    // 会有一部分目标被面盖住，实测每图只有约六成目标可见）
    add_vis(
        client,
        &VisualGeometry::Box { half_extents: [0.065, 0.05, 0.00005] },
        pose(0.0, 0.0, -0.00105),
        [bg_gray + 0.03, bg_gray + 0.03, bg_gray + 0.03, 1.0],
        [0.0, 0.0, 0.0],
    )?;

    let n = 4 + (rng.unit() * 7.0) as usize;
    let kinds = ["hole", "slot", "rect", "hex", "cross"];
    let mut placed: Vec<(f64, f64, f64)> = Vec::new();
    let mut out = Vec::new();
    let mut tries = 0;
    while out.len() < n && tries < 300 {
        tries += 1;
        let x = -40.0 + rng.unit() * 80.0;
        let y = -28.0 + rng.unit() * 56.0;
        let r = 2.2 + rng.unit() * 5.8;
        let kind = kinds[(rng.unit() * 5.0) as usize % 5];
        let yaw = -std::f64::consts::PI + rng.unit() * 2.0 * std::f64::consts::PI;
        // 间距按各类的**最大半尺寸**（rect 半宽 2.4r、slot 2.2r、cross 1.6r），
        // 否则大矩形会把邻近的小孔盖住，标签处就看不到目标。
        let ext = r * 2.6;
        if placed.iter().any(|(px, py, pe)| {
            (x - px).powi(2) + (y - py).powi(2) < (ext + pe + 3.0).powi(2)
        }) {
            continue;
        }
        let rgba = [obj_dark, obj_dark, obj_dark, 1.0];
        let spec = [0.0, 0.0, 0.0];
        let flip = r_wc * na::Rotation3::from_axis_angle(&na::Vector3::z_axis(), yaw);
        let q = na::UnitQuaternion::from_rotation_matrix(&flip);

        match kind {
            "hole" => {
                let mut p = na::Isometry3::identity();
                p.rotation = q;
                p.translation.vector = r_wc * na::Vector3::new(x / 1000.0, y / 1000.0, 0.0);
                add_prism(client, r, 24, &p, 0.25, rgba, spec)?;
            }
            "hex" => {
                let mut p = na::Isometry3::identity();
                p.rotation = q;
                p.translation.vector = r_wc * na::Vector3::new(x / 1000.0, y / 1000.0, 0.0);
                add_prism(client, r, 6, &p, 0.45, rgba, spec)?;
            }
            "rect" => {
                let mut p = na::Isometry3::identity();
                p.rotation = q;
                p.translation.vector = r_wc * na::Vector3::new(x / 1000.0, y / 1000.0, 0.00015);
                add_vis(
                    client,
                    &VisualGeometry::Box { half_extents: [r * 2.4 / 1000.0, r * 1.4 / 1000.0, 0.00015] },
                    p, rgba, spec,
                )?;
            }
            "slot" => {
                let mut p = na::Isometry3::identity();
                p.rotation = q;
                p.translation.vector = r_wc * na::Vector3::new(x / 1000.0, y / 1000.0, 0.00015);
                add_vis(
                    client,
                    &VisualGeometry::Box { half_extents: [r * 2.2 / 1000.0, r * 0.75 / 1000.0, 0.00015] },
                    p, rgba, spec,
                )?;
            }
            "cross" => {
                for (sx, sy) in [((r * 1.6), (r * 0.45)), ((r * 0.45), (r * 1.6))] {
                    let mut p = na::Isometry3::identity();
                    p.rotation = q;
                    p.translation.vector = r_wc * na::Vector3::new(x / 1000.0, y / 1000.0, 0.00012);
                    add_vis(
                        client,
                        &VisualGeometry::Box { half_extents: [sx / 1000.0, sy / 1000.0, 0.00012] },
                        p, rgba, spec,
                    )?;
                }
            }
            _ => {}
        }

        // 标签：3D 轮廓按 R_wc 旋转后解析投影
        let poly3: Vec<na::Vector3<f64>> = local_poly(kind, r)
            .into_iter()
            .map(|[px, py]| r_wc * na::Vector3::new(x + px, y + py, 0.0))
            .collect();
        let mut poly_px = Vec::new();
        let mut area2 = 0.0;
        let (mut sx, mut sy) = (0.0, 0.0);
        for v3 in &poly3 {
            let zc = d_mm - v3.z; // 相机固定 (0,0,d_mm)
            let u = FX * v3.x / zc + CX;
            // 相机系 y 朝上、图像 v 向下：v = cy - fy*Y/Z（符号反了会整体上下错位）
            let v = CY - FY * v3.y / zc;
            poly_px.push([u, v]);
            sx += u;
            sy += v;
        }
        let c = na::Vector3::new(x, y, 0.0);
        let cw = r_wc * c;
        let zc = d_mm - cw.z;
        let center = [FX * cw.x / zc + CX, CY - FY * cw.y / zc];
        let m = poly_px.len();
        for i in 0..m {
            let (x0, y0) = (poly_px[i][0], poly_px[i][1]);
            let (x1, y1) = (poly_px[(i + 1) % m][0], poly_px[(i + 1) % m][1]);
            area2 += x0 * y1 - x1 * y0;
        }
        let area = (area2 / 2.0).abs();
        let r_px = (area / std::f64::consts::PI).sqrt();
        // 主轴
        let (mut m20, mut m02, mut m11) = (0.0, 0.0, 0.0);
        for [u, v] in &poly_px {
            m20 += (u - center[0]).powi(2);
            m02 += (v - center[1]).powi(2);
            m11 += (u - center[0]) * (v - center[1]);
        }
        let axis = 0.5 * (2.0 * m11).atan2(m20 - m02) / DEG;
        out.push(json!({
            "kind": kind,
            "u": center[0],
            "v": center[1],
            "r_px": r_px,
            "area_px": area,
            "axis_deg": axis,
            "r_mm": r,
            "yaw_deg": yaw / DEG,
            "poly": poly_px,
        }));
        placed.push((x, y, ext));
    }
    Ok(out)
}

fn box_downsample(shot: &RawShot, w: usize, h: usize) -> Vec<u8> {
    let (ws, hs) = (w * SS, h * SS);
    let mut gray = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (mut r, mut g, mut b) = (0u64, 0u64, 0u64);
            for sy in 0..SS {
                for sx in 0..SS {
                    let px = (y * SS + sy) * ws + (x * SS + sx);
                    r += shot.rgba[px * 4] as u64;
                    g += shot.rgba[px * 4 + 1] as u64;
                    b += shot.rgba[px * 4 + 2] as u64;
                }
            }
            gray[y * w + x] = ((299 * r + 587 * g + 114 * b) / (1000 * SS * SS) as u64) as u8;
        }
    }
    gray
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().unwrap_or("runs/render_bench".into()));
    let n: usize = args.next().unwrap_or("5".into()).parse()?;
    let seed: u64 = args.next().unwrap_or("1".into()).parse()?;
    let profile = args.next().unwrap_or("normal".into());
    let tag = args.next().unwrap_or("img".into());
    std::fs::create_dir_all(&out)?;
    let mut rng = Rnd::new(seed);

    let t_all = std::time::Instant::now();
    for i in 0..n {
        let t0 = std::time::Instant::now();
        let prof = if profile == "mix" {
            let all = ["normal", "oblique", "lowcontrast", "glare", "blur"];
            all[(rng.unit() * 5.0) as usize % 5].to_string()
        } else {
            profile.clone()
        };
        let d: f64 = 280.0 + rng.unit() * 120.0;
        let (tilt, pan, roll) = match prof.as_str() {
            "oblique" => (15.0 + rng.unit() * 13.0, -24.0 + rng.unit() * 48.0, rng.unit() * 360.0),
            "normal" => (rng.unit() * 8.0, -8.0 + rng.unit() * 16.0, rng.unit() * 360.0),
            _ => (rng.unit() * 16.0, -15.0 + rng.unit() * 30.0, rng.unit() * 360.0),
        };
        let r_wc = na::Rotation3::from_axis_angle(&na::Vector3::x_axis(), tilt * DEG)
            * na::Rotation3::from_axis_angle(&na::Vector3::y_axis(), pan * DEG)
            * na::Rotation3::from_axis_angle(&na::Vector3::z_axis(), roll * DEG);

        let mut ph = physics()?;
        let scene = build_scene(&mut ph.client, &mut rng, &prof, &r_wc, d)?;

        let fov = 2.0 * (H as f64 / (2.0 * FY)).atan() / DEG;
        let view = PhysicsClient::compute_view_matrix(
            [0.0, 0.0, (d / 1000.0) as f32],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        );
        let mut proj = PhysicsClient::compute_projection_matrix_fov(
            fov as f32,
            (W as f64 / H as f64) as f32,
            NEAR,
            5.0,
        );
        let dx = 2.0 * (CX - W as f64 / 2.0) / W as f64;
        let dy = 2.0 * (H as f64 / 2.0 - CY) / H as f64;
        proj[8] += -dx as f32;
        proj[9] += -dy as f32;

        let light = match prof.as_str() {
            "oblique" => Lighting {
                direction: [0.35, 0.18, 0.92],
                ambient: 0.32,
                diffuse: 0.82,
                specular: 0.25,
                shadow: true,
                ..Default::default()
            },
            "lowcontrast" => Lighting {
                direction: [0.1, 0.05, 0.99],
                ambient: 0.55,
                diffuse: 0.55,
                specular: 0.0,
                shadow: false,
                ..Default::default()
            },
            "glare" => Lighting {
                direction: [0.55, 0.25, 0.79],
                ambient: 0.30,
                diffuse: 0.75,
                specular: 0.75,
                shadow: true,
                ..Default::default()
            },
            _ => Lighting {
                direction: [0.0, 0.0, 1.0],
                ambient: 0.45,
                diffuse: 0.75,
                specular: 0.1,
                shadow: false,
                ..Default::default()
            },
        };

        let shot = render_raw(&mut ph.client, (W * SS) as i32, (H * SS) as i32, view, proj, &light)?;
        let mut gray = box_downsample(&shot, W, H);

        // 后处理：PSF + 传感器噪声
        let psf = if prof == "blur" { 1.2 + rng.unit() * 1.2 } else { rng.unit() * 0.5 };
        gray = gauss_blur(&gray, W, H, psf);
        if prof == "glare" {
            // 真实反光：局部高光斑（TinyRenderer 平行光做不到局部镜面，见 sim_lab/imaging）
            let cx0 = rng.unit() * W as f64;
            let cy0 = rng.unit() * H as f64;
            let (sx, sy) = (6.0 + rng.unit() * 26.0, 4.0 + rng.unit() * 22.0);
            let amp = 30.0 + rng.unit() * 80.0;
            for y in 0..H {
                for x in 0..W {
                    let g = (-(((x as f64 - cx0) / sx).powi(2) + ((y as f64 - cy0) / sy).powi(2))).exp();
                    let v = gray[y * W + x] as f64 + amp * g;
                    gray[y * W + x] = v.clamp(0.0, 255.0) as u8;
                }
            }
        }
        let sigma_n = if prof == "blur" { 4.0 + rng.unit() * 5.0 } else { 0.5 + rng.unit() * 2.0 };
        for v in gray.iter_mut() {
            let n = rng.noise(sigma_n);
            *v = (*v as f64 + n).clamp(0.0, 255.0) as u8;
        }

        let name = format!("{tag}_{i:05}");
        save_gray(&out.join(format!("{name}.png")), &gray, W as i32, H as i32)?;
        let doc = json!({
            "file": format!("{name}.png"),
            "profile": format!("bullet_{prof}"),
            "camera": {"tilt": tilt, "pan": pan, "roll": roll, "d": d, "psf": psf, "noise": sigma_n},
            "targets": scene,
        });
        std::fs::write(out.join(format!("{name}.json")), serde_json::to_string(&doc)?)?;
        println!(
            "[{:3}/{}] {}  targets={}  {:.0}ms",
            i + 1,
            n,
            name,
            scene.len(),
            t0.elapsed().as_millis()
        );
    }
    println!("done {} in {:.1}s", n, t_all.elapsed().as_secs_f64());
    let _ = Path::new("");
    Ok(())
}
