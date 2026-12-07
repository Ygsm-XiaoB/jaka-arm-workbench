//! 2D / 3D 两张图共用的中文字体选择与 PNG 落盘。

/// 中文字体名（取自 `analysis.font`）。
/// plotters 找不到字体时不会报错，只会把字画成空白/方块，导致"图看着有数据但标题全没了"。
/// Windows 上 SimHei 一般都在；Linux/CI 可在配置里覆盖成 Noto Sans CJK。
///
/// 结果缓存成 `'static`：每张图每个子图都要问一次，而 `Box::leak` 每问一次就漏一个
/// `String`（一张总图有几十个子图）。代价是**改了 `analysis.font` 要重启进程才生效**
/// —— 字体不参与任何计算，这个取舍比每次泄漏内存划算。
pub(crate) fn font_name() -> &'static str {
    static FONT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    FONT.get_or_init(|| crate::config::config().analysis.font.clone())
}

/// 把 RGB 像素缓冲写成 PNG。
///
/// 为什么不用 plotters 自己存：`BitMapBackend::new(filename)` 的存盘走
/// `image::DynamicImage::save`，实测（8000×8000 线图）压出来 2.29 MB，
/// 而用 `CompressionType::Default + FilterType::Paeth` 只有 0.80 MB（**-63%**），
/// 逐像素**完全一致**（PIL 逐像素比较 max_diff=0，PNG 无损）；dev 下编码 13.7s → 8.3s。
/// 三张图统一用 `BitMapBackend::with_buffer` + 这里手工落盘。
///
/// 速度/体积开关：`analysis.png_fast = true` 改用 `Fast + Paeth`——编码再快 3~6 倍
/// （release 下 18000×8000 从 0.66s → 0.11s），代价是体积回到与 plotters 自存同级。
///
/// 返回 `Ok` 表示**缓冲已全部落到磁盘**：编码错误与 flush 错误都会带回给调用方。
/// `BufWriter` 在 Drop 时会吞掉写盘错误，不显式 flush 就可能报"出图完成"而文件被截断。
pub(crate) fn save_png_rgb(
    buf: &[u8],
    width: u32,
    height: u32,
    filename: &str,
) -> anyhow::Result<()> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::ImageEncoder;
    use std::io::Write;
    // 压缩策略读 `analysis.png_fast`
    let fast = crate::config::config().analysis.png_fast;
    let compression = if fast {
        CompressionType::Fast
    } else {
        CompressionType::Default
    };
    let f = std::fs::File::create(filename)
        .map_err(|e| anyhow::anyhow!("创建图片文件失败 {filename}: {e}"))?;
    let mut w = std::io::BufWriter::new(f);
    PngEncoder::new_with_quality(&mut w, compression, FilterType::Paeth)
        .write_image(buf, width, height, image::ExtendedColorType::Rgb8)
        .map_err(|e| anyhow::anyhow!("写 PNG 失败 {filename}: {e}"))?;
    // BufWriter 的 Drop 会吞掉最后的写盘错误（磁盘满、目标被占用、句柄失效），
    // 那样调用方会拿到 Ok，终端打印"出图完成"，磁盘上却是一张截断的 PNG。
    // 这里显式 flush 并把错误交回调用方，让"写成功"与"文件完整"是同一件事。
    w.flush()
        .map_err(|e| anyhow::anyhow!("图片落盘失败 {filename}: {e}"))?;
    Ok(())
}
