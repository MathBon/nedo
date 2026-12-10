"""Render a saved rollout to an MP4 video from a single fixed view (requires PyVista)."""
# 模块职责：读取 infer.py 生成的 rollout 目录，用 PyVista 离屏逐帧渲染，
# 再通过 imageio-ffmpeg 提供的 ffmpeg 可执行文件，把原始 RGB 帧经标准输入管道编码为 H.264 MP4。
# 位于推理流程下游：输入目录需包含 rollout.npz 与 plan.yaml，plan 的 render 段控制视角与分辨率。
import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import pyvista as pv
import yaml

# 布料各部件的固定调色板（十六进制颜色）；按 component id 对调色板长度取模循环取色。
_PALETTE = [
    "#dda849", "#277da8", "#a061a8", "#409c7d", "#da715e", "#758abd", "#bfad78",
    "#c58d68", "#639cad", "#b98095", "#8da36a", "#be8752", "#8c83a4", "#b5b0a0",
]


# 计算某帧的相机注视点：
#   若 render 配置显式给出 center，则始终使用该固定点；
#   否则取该帧 framing 顶点（躯体或布料）包围盒的中心。
def _frame_center(render: dict, framing: np.ndarray, index: int) -> np.ndarray:
    if "center" in render:
        return np.asarray(render["center"])
    return (framing[index].min(0) + framing[index].max(0)) / 2


# 渲染入口：读取数据与配置 -> 建立各部件网格与相机 -> 逐帧更新顶点并抓取截图 -> 写入 ffmpeg。
def main():
    # 位置参数 folder 为 rollout 输出目录；--output 缺省时写到 <folder>/rollout.mp4。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Rollout output directory containing rollout.npz")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (default: <folder>/rollout.mp4)")
    args = parser.parse_args()

    # 读取逐帧数据与 plan；render 段缺失时按空字典处理，全部使用默认视角。
    data = np.load(args.folder / "rollout.npz")
    plan = yaml.safe_load((args.folder / "plan.yaml").read_text()) or {}
    render = plan.get("render") or {}

    # positions: (帧数, 布料顶点数, 3)；body_positions: (帧数, 躯体顶点数, 3)；
    # faces/body_faces 为三角面索引；component_id 为每个布料顶点的部件编号。
    cloth = data["positions"]
    body = data["body_positions"]
    faces = data["faces"]
    body_faces = data["body_faces"]
    components = data["component_id"]

    # direction 是相机相对注视点的偏移向量；resolution 为 (宽, 高)。
    direction = np.array(render.get("direction", [0.0, 0.0, 3.0]))
    width, height = render.get("resolution", [1080, 1080])
    # 离屏绘图器，白底；framing 优先用躯体（若有顶点）作为取景依据，否则用布料。
    plot = pv.Plotter(window_size=(width, height), off_screen=True)
    plot.set_background("#ffffff")
    framing = body if body.shape[1] else cloth

    # 躯体用统一灰色；布料按部件分组，每个部件一种颜色。
    surfaces = [(body, body_faces, "#b8bfc7")] if len(body_faces) else []
    # 新格式用 face_component_id 直接给出每个面的部件；
    # 旧格式回退为取该面第一个顶点的 component_id。
    face_components = data["face_component_id"] if "face_component_id" in data else components[faces[:, 0]]
    # 为每个部件收集属于它的三角面；component id 可能不连续，用取模映射到调色板。
    for comp in np.unique(face_components):
        comp_faces = faces[face_components == comp]
        surfaces.append((cloth, comp_faces, _PALETTE[int(comp) % len(_PALETTE)]))

    # 每个表面单独建一个 mesh，并记录其全局顶点 id 映射，便于逐帧更新点坐标。
    items = []
    for verts, triangles, color in surfaces:
        # 只提取该表面用到的顶点并做局部重编号，减少每帧更新量。
        ids, local = np.unique(triangles, return_inverse=True)
        # PyVista 单元格式：每个三角形前写顶点数 3，再把顶点编号展平。
        cells = np.column_stack([np.full(len(triangles), 3), local.reshape(-1, 3)]).ravel()
        # 初始点坐标取第 0 帧；法线按点法线计算，供后续 phong 插值着色。
        mesh = pv.PolyData(verts[0, ids], cells)
        mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
        # smooth_shading=False 保持平面几何，但插值设为 phong 以获得更平滑的光照过渡。
        actor = plot.add_mesh(mesh, color=color, smooth_shading=False, ambient=0.35, specular=0.1)
        actor.prop.interpolation = "phong"
        items.append((mesh, verts, ids))

    # 设置相机：位置 = 注视点 + direction，up 取 +Y；使用正交投影，parallel_scale 控制视野大小。
    center = _frame_center(render, framing, 0)
    plot.camera_position = [center + direction, center, (0, 1, 0)]
    plot.enable_parallel_projection()
    # 正交投影的缩放以首帧垂直方向范围估算，render 可显式覆盖。
    default_scale = max(float(np.ptp(framing[0, :, 1])) * 0.65, 0.1)
    plot.camera.parallel_scale = render.get("parallel_scale", default_scale)
    # 使用 SSAA 超采样抗锯齿，提升边缘质量。
    plot.enable_anti_aliasing("ssaa")

    # 缺省输出到输入目录下的 rollout.mp4；帧率由相邻保存帧的时间间隔 dt 决定。
    output_path = args.output or (args.folder / "rollout.mp4")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = 1.0 / float(data["dt"])
    # 启动 ffmpeg：从标准输入读取 rawvideo（rgb24），编码 H.264（yuv420p，CRF 18）。
    #   -y 覆盖输出；-loglevel error 只报错误；-s 指定原始帧尺寸；-r 指定帧率；
    #   -an 无音频；-preset fast / -crf 18 在速度与质量间折中。
    process = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-pix_fmt", "yuv420p", str(output_path),
        ],
        stdin=subprocess.PIPE,
    )
    # failed 用于区分"渲染阶段自身异常"和"编码器返回非零"，避免在异常传播时再次抛错。
    failed = False
    try:
        # 逐帧更新每个 mesh 的顶点坐标，并清除旧点数据后重算法线。
        for index in range(len(cloth)):
            for mesh, verts, ids in items:
                mesh.points = verts[index, ids]
                mesh.clear_point_data()
                mesh.compute_normals(cell_normals=False, consistent_normals=False, inplace=True)
            # 相机跟随当前帧的注视点移动（若 render 给出了固定 center 则保持不变）。
            center = _frame_center(render, framing, index)
            plot.camera_position = [center + direction, center, (0, 1, 0)]
            # 顶点大幅移动后重置裁剪范围，防止模型被近/远平面裁掉。
            plot.reset_camera_clipping_range()
            plot.render()
            # screenshot 默认返回 RGB（本脚本未开启透明背景）；切片仅防御性保证 3 通道，并转为连续内存。
            frame = np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3])
            process.stdin.write(frame.tobytes())
    # 任何异常（含 KeyboardInterrupt）都先标记 failed，再原样抛出。
    except BaseException:
        failed = True
        raise
    finally:
        # 关闭管道并等待编码器结束；仅在正常渲染却编码失败时补抛错误。
        process.stdin.close()
        returncode = process.wait()
        plot.close()
        if not failed and returncode != 0:
            raise RuntimeError("video encoder failed")
    # 输出汇总信息：路径、帧数、分辨率与帧率。
    print(f"Saved {output_path} ({len(cloth)} frames, {width}x{height} @ {fps:.1f} fps)", flush=True)


if __name__ == "__main__":
    main()
