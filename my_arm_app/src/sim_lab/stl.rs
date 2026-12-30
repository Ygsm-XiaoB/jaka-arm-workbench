//! STL 导入：三角网格 → 高度场。
//!
//! # 为什么转成高度场而不是直接用网格
//!
//! 整个渲染主路径（A1 轮廓出局 + 相干 + 并行）都建立在"单值高度场"上：
//! 每个 `(x, y)` 只有一个 `z`。STL 是三角面片，含悬垂与侧壁（同一个 `(x, y)`
//! 有多个 `z`）。所以导入时必须做一次显式的降维，并且**把降维损失量化出来**
//! （[`StlField::flatten_frac`]）—— 不然用户会拿一个"看着对、其实被压平了"的
//! 工件去跑批次，还以为结果可信。
//!
//! # 降维规则
//!
//! 从**上方**（+z，即相机方向）看：每个 `(x, y)` 取其所有交点中**最大**的 `z`。
//! 这等价于"相机看到的第一层表面"。侧壁像素的 x/y 投影退化成一条线，几乎不占面积；
//! 悬垂区域则会有一段 z 区间被吃掉 —— 那就是 [`StlField::flatten_frac`] 度量的东西。
//!
//! # 支持两种 STL
//!
//! - **binary**：80 字节头 + `u32` 三角数 + 每面 50 字节（12 个 `f32` + 2 字节属性）；
//! - **ASCII**：`facet normal` / `vertex` / `endfacet`。
//!
//! 判定方式：文件长度正好等于 `84 + 50·n` 就是 binary（`n` 从第 80 字节读），
//! 否则按 ASCII 解。这个判据比"看开头是不是 solid"可靠 —— 很多工具的 binary STL
//! 头部也以 `solid` 开头。

use std::path::Path;

use anyhow::{Context, Result};

/// 栅格默认分辨率（每轴）。512² = 26 万格，覆盖 200 mm 工件约 0.4 mm/格，
/// 与深度码值 0.1 mm 相比略粗，但对"高度场求交"足够（二分到 0.1 mm 后由解析 z 给精确值）。
const GRID_N: usize = 512;

/// 三角面片。
#[derive(Clone, Copy, Debug)]
pub struct Tri {
    pub v: [[f64; 3]; 3],
}

impl Tri {
    /// xy 投影的 bbox
    fn xy_bbox(&self) -> ([f64; 2], [f64; 2]) {
        let mut lo = [f64::MAX; 2];
        let mut hi = [f64::MIN; 2];
        for p in &self.v {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
        }
        (lo, hi)
    }

    /// 在 xy 点处的平面 z。`None` = (x,y) 不在该三角形的投影内。
    fn z_at(&self, x: f64, y: f64) -> Option<f64> {
        let (a, b, c) = (self.v[0], self.v[1], self.v[2]);
        let d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if d.abs() < 1e-12 {
            // 退化三角形，或投影成线段（侧壁）
            return None;
        }
        let l1 = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / d;
        let l2 = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / d;
        let l3 = 1.0 - l1 - l2;
        // 留一点容差：恰落在边上的点会被相邻两个三角形同时覆盖
        let eps = -1e-9;
        if l1 < eps || l2 < eps || l3 < eps {
            return None;
        }
        Some(l1 * a[2] + l2 * b[2] + l3 * c[2])
    }
}

/// STL 转出的高度场。
#[derive(Clone, Debug)]
pub struct StlField {
    pub name: String,
    nx: usize,
    ny: usize,
    /// 栅格原点与步长（mm，**STL 原始坐标**）
    x0: f64,
    y0: f64,
    /// STL 原始坐标的中心（mm）。采样时 `原始 = 居中 + (cx, cy)`，
    /// 这样工件**总是以原点为中心**——渲染、覆盖诊断、视位生成全都假定中心在原点。
    cx: f64,
    cy: f64,
    dx: f64,
    dy: f64,
    /// 高度（mm，与 STL 原始坐标同系）；`NaN` = 该格无面片覆盖
    z: Vec<f64>,
    /// 三角形数
    pub tris: usize,
    /// **压平占比**：同一 `(x,y)` 上有多个明显不同的 z（悬垂/侧壁/内孔）的格子比例。
    /// 这些位置的真实几何无法用高度场表示，批次里会是"被压平"的工件。
    pub flatten_frac: f64,
    /// 原始坐标范围（mm）
    pub z_min: f64,
    pub z_max: f64,
    pub x_range: (f64, f64),
    pub y_range: (f64, f64),
}

impl StlField {
    /// 读一个 STL 文件。
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path)
            .with_context(|| format!("读 STL 失败：{}", path.display()))?;
        let tris = parse(&raw)
            .with_context(|| format!("解析 STL 失败：{}", path.display()))?;
        if tris.is_empty() {
            anyhow::bail!("STL 里没有三角形：{}", path.display());
        }
        let name = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "stl".to_string());
        Ok(Self::from_tris(name, &tris, GRID_N))
    }

    /// 从三角面片建高度场。`n` 是每轴格数。
    pub fn from_tris(name: String, tris: &[Tri], n: usize) -> Self {
        let n = n.max(32);
        let mut lo = [f64::MAX; 2];
        let mut hi = [f64::MIN; 2];
        let (mut zmin, mut zmax) = (f64::MAX, f64::MIN);
        for t in tris {
            let (blo, bhi) = t.xy_bbox();
            for k in 0..2 {
                lo[k] = lo[k].min(blo[k]);
                hi[k] = hi[k].max(bhi[k]);
            }
            for p in &t.v {
                zmin = zmin.min(p[2]);
                zmax = zmax.max(p[2]);
            }
        }
        // 外扩半格，避免边缘面片落在栅格外
        let spanx = (hi[0] - lo[0]).max(1e-6);
        let spany = (hi[1] - lo[1]).max(1e-6);
        let dx = spanx / (n - 1) as f64;
        let dy = spany / (n - 1) as f64;
        let x0 = lo[0];
        let y0 = lo[1];

        // 每格记**最高的两层** z。只记 min 会把封闭实体的底面当成"悬垂被压平"：
        // 长方体同格有 +10（顶）与 −10（底），差 20 mm，用 min 判就 100% 压平。
        // 用"第二层"并只在它位于 z 范围上半部分时才判压平，才对得上下面的含义：
        // 表面之上还压着另一层，那才是真的被抹掉了。
        let mut ztop = vec![f64::NEG_INFINITY; n * n];
        let mut ztop2 = vec![f64::NEG_INFINITY; n * n];

        for t in tris {
            let (blo, bhi) = t.xy_bbox();
            let i0 = (((blo[0] - x0) / dx).floor() as isize).max(0) as usize;
            let i1 = (((bhi[0] - x0) / dx).ceil() as isize).min((n - 1) as isize) as usize;
            let j0 = (((blo[1] - y0) / dy).floor() as isize).max(0) as usize;
            let j1 = (((bhi[1] - y0) / dy).ceil() as isize).min((n - 1) as isize) as usize;
            for j in j0..=j1 {
                let y = y0 + j as f64 * dy;
                for i in i0..=i1 {
                    let x = x0 + i as f64 * dx;
                    if let Some(z) = t.z_at(x, y) {
                        let k = j * n + i;
                        if z > ztop[k] {
                            ztop2[k] = ztop[k];
                            ztop[k] = z;
                        } else if z > ztop2[k] {
                            ztop2[k] = z;
                        }
                    }
                }
            }
        }

        // 压平判据：**同一 (x,y) 在上半部分还有第二层**，且与顶层差 > 1 mm。
        // 只看上半部分是为了放过封闭实体的底面（那是结构，不是缺陷）。
        let mid = (zmin + zmax) * 0.5;
        let mut covered = 0usize;
        let mut flat = 0usize;
        let mut zout = vec![f64::NAN; n * n];
        for k in 0..(n * n) {
            if ztop[k].is_finite() {
                zout[k] = ztop[k];
                covered += 1;
                if ztop2[k].is_finite()
                    && ztop2[k] > mid
                    && (ztop[k] - ztop2[k]).abs() > 1.0
                {
                    flat += 1;
                }
            }
        }
        let flatten_frac = if covered == 0 {
            0.0
        } else {
            flat as f64 / covered as f64
        };

        // 居中：渲染 / 覆盖诊断 / 视位生成都假定工件中心在 (0,0)，
        // 而 STL 的坐标几乎从不在原点（建模软件各有各的基准）
        let cx = (lo[0] + hi[0]) * 0.5;
        let cy = (lo[1] + hi[1]) * 0.5;

        Self {
            name,
            nx: n,
            ny: n,
            x0,
            y0,
            cx,
            cy,
            dx,
            dy,
            z: zout,
            tris: tris.len(),
            flatten_frac,
            z_min: if zmin.is_finite() { zmin } else { 0.0 },
            z_max: if zmax.is_finite() { zmax } else { 0.0 },
            x_range: (-(hi[0] - lo[0]) * 0.5, (hi[0] - lo[0]) * 0.5),
            y_range: (-(hi[1] - lo[1]) * 0.5, (hi[1] - lo[1]) * 0.5),
        }
    }

    /// 双线性采样。`NaN` = 无数据（该 `(x,y)` 不在工件投影内）。
    pub fn sample(&self, x: f64, y: f64) -> f64 {
        // 入参是**居中坐标**（工件中心在原点）；栅格存的是 STL 原始坐标
        let fx = (x + self.cx - self.x0) / self.dx;
        let fy = (y + self.cy - self.y0) / self.dy;
        if fx < 0.0 || fy < 0.0 || fx > (self.nx - 1) as f64 || fy > (self.ny - 1) as f64 {
            return f64::NAN;
        }
        let i0 = fx.floor() as usize;
        let j0 = fy.floor() as usize;
        let i1 = (i0 + 1).min(self.nx - 1);
        let j1 = (j0 + 1).min(self.ny - 1);
        let tx = fx - i0 as f64;
        let ty = fy - j0 as f64;
        let g = |i: usize, j: usize| self.z[j * self.nx + i];
        // 四个角里只要有 NaN，就退化成"最近的有效角"——
        // 双线性遇到 NaN 会污染整片边缘，而边缘正是最需要数据的地方
        let corners = [
            (g(i0, j0), (1.0 - tx) * (1.0 - ty)),
            (g(i1, j0), tx * (1.0 - ty)),
            (g(i0, j1), (1.0 - tx) * ty),
            (g(i1, j1), tx * ty),
        ];
        let mut acc = 0.0;
        let mut wsum = 0.0;
        for (v, w) in corners {
            if v.is_finite() && w > 0.0 {
                acc += v * w;
                wsum += w;
            }
        }
        if wsum > 1e-9 {
            acc / wsum
        } else {
            f64::NAN
        }
    }

    /// 该 `(x, y)` 是否有面片覆盖。
    pub fn inside(&self, x: f64, y: f64) -> bool {
        self.sample(x, y).is_finite()
    }
}

/// 解析 STL（自动判 binary / ASCII）。
pub fn parse(raw: &[u8]) -> Result<Vec<Tri>> {
    if raw.len() >= 84 {
        let n = u32::from_le_bytes([raw[80], raw[81], raw[82], raw[83]]) as usize;
        if n > 0 && raw.len() == 84 + n * 50 {
            return Ok(parse_binary(&raw[84..], n));
        }
    }
    // 不是恰好对齐的 binary，试 ASCII
    let txt = String::from_utf8_lossy(raw);
    if txt.trim_start().starts_with("solid") || txt.contains("facet") {
        let t = parse_ascii(&txt);
        if !t.is_empty() {
            return Ok(t);
        }
    }
    // 最后再试一次 binary 的宽松判据（有些文件尾部多几个字节）
    if raw.len() >= 84 {
        let n = u32::from_le_bytes([raw[80], raw[81], raw[82], raw[83]]) as usize;
        if n > 0 && raw.len() >= 84 + n * 50 {
            return Ok(parse_binary(&raw[84..84 + n * 50], n));
        }
    }
    anyhow::bail!("既不是合法 binary STL，也不是 ASCII STL")
}

fn parse_binary(body: &[u8], n: usize) -> Vec<Tri> {
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let base = k * 50 + 12; // 跳过法向
        let mut v = [[0.0f64; 3]; 3];
        for (i, vv) in v.iter_mut().enumerate() {
            for (j, c) in vv.iter_mut().enumerate() {
                let o = base + i * 12 + j * 4;
                *c = f32::from_le_bytes([body[o], body[o + 1], body[o + 2], body[o + 3]]) as f64;
            }
        }
        out.push(Tri { v });
    }
    out
}

fn parse_ascii(txt: &str) -> Vec<Tri> {
    let mut out = Vec::new();
    let mut cur: Vec<[f64; 3]> = Vec::with_capacity(3);
    for line in txt.lines() {
        let l = line.trim();
        if let Some(rest) = l.strip_prefix("vertex ") {
            let mut it = rest.split_whitespace();
            let x = it.next().and_then(|s| s.parse().ok());
            let y = it.next().and_then(|s| s.parse().ok());
            let z = it.next().and_then(|s| s.parse().ok());
            if let (Some(x), Some(y), Some(z)) = (x, y, z) {
                cur.push([x, y, z]);
            }
        } else if l.starts_with("endfacet") {
            if cur.len() >= 3 {
                out.push(Tri {
                    v: [cur[0], cur[1], cur[2]],
                });
            }
            cur.clear();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 一个 10×10 的正方形平板（两个三角形），z 恒为 3。
    fn plate() -> Vec<Tri> {
        vec![
            Tri {
                v: [[0.0, 0.0, 3.0], [10.0, 0.0, 3.0], [10.0, 10.0, 3.0]],
            },
            Tri {
                v: [[0.0, 0.0, 3.0], [10.0, 10.0, 3.0], [0.0, 10.0, 3.0]],
            },
        ]
    }

    #[test]
    fn 平板高度场恒等于三() {
        let f = StlField::from_tris("plate".into(), &plate(), 64);
        assert_eq!(f.tris, 2);
        assert!((f.sample(5.0, 5.0) - 3.0).abs() < 1e-9);
        // 内部无压平（单值）
        assert!(f.flatten_frac < 1e-9);
        assert!(f.z_max - f.z_min < 1e-9);
    }

    #[test]
    fn 上半部分叠加第二层时计入压平占比() {
        // 三层同 xy 堆叠：顶 z=3、中 z=-2、底 z=-10。z 范围 [-10, 3] 的中点是 -3.5，
        // 第二层 -2 落在上半部分且与顶层相差 5mm > 1mm → 现行判据判为压平。
        let mut t = plate();
        for dz in [-5.0, -13.0] {
            t.extend(plate().into_iter().map(|mut tri| {
                for p in &mut tri.v {
                    p[2] += dz;
                }
                tri
            }));
        }
        let f = StlField::from_tris("stack3".into(), &t, 64);
        // 顶部留下的是 z=3
        assert!((f.sample(5.0, 5.0) - 3.0).abs() < 1e-9);
        // z 的原始范围是 -10~3
        assert!((f.z_min + 10.0).abs() < 1e-9);
        // 且大部分格子被判为压平
        assert!(f.flatten_frac > 0.5, "flatten_frac={}", f.flatten_frac);
    }

    /// 封闭实体只有顶 + 底两层时，底面位于 z 范围的下半部分，是结构而不是
    /// “悬垂被压平”：现行判据不计入 flatten_frac（过去把底面算进去会把长方体判 100% 压平）。
    #[test]
    fn 封闭实体的底面不计入压平() {
        let mut t = plate();
        let lower: Vec<Tri> = plate()
            .into_iter()
            .map(|mut tri| {
                for p in &mut tri.v {
                    p[2] -= 5.0;
                }
                tri
            })
            .collect();
        t.extend(lower);
        let f = StlField::from_tris("solid_slab".into(), &t, 64);
        // 顶部留下的是 z=3，z 的原始范围是 -2~3
        assert!((f.sample(5.0, 5.0) - 3.0).abs() < 1e-9);
        assert!((f.z_min + 2.0).abs() < 1e-9);
        // 第二层（-2）在 [-2, 3] 的下半部分 → 不计压平
        assert!(
            f.flatten_frac < 1e-9,
            "封闭体底面不应计为压平：flatten_frac={}",
            f.flatten_frac
        );
    }

    #[test]
    fn ascii_能解() {
        let txt = "solid s\nfacet normal 0 0 1\nouter loop\n\
                   vertex 0 0 1\nvertex 2 0 1\nvertex 0 2 1\n\
                   endloop\nendfacet\nendsolid s\n";
        let t = parse_ascii(txt);
        assert_eq!(t.len(), 1);
        assert!((t[0].v[1][0] - 2.0).abs() < 1e-9);
    }
}
