import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ===================== 全局绘图样式（对齐Zemax） =====================
rcParams['font.family'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.edgecolor'] = 'black'
rcParams['grid.color'] = '#d0d0d0'
rcParams['grid.linestyle'] = '-'
rcParams['grid.linewidth'] = 0.8
rcParams['figure.facecolor'] = 'white'
rcParams['axes.facecolor'] = 'white'

# ===================== 系统固定参数 =====================
D_APERTURE = 30.0          # 通光孔径 mm
R_APERTURE = D_APERTURE / 2# 半孔径 mm
EFL_TARGET = 115.0         # 目标有效焦距 mm
T_LENS = 7.4               # 单透镜厚度 mm
T_LENS1 = 7.2              # 分离透镜单透镜厚度 mm
D_GAP = 1.0                # 分离透镜空气间隔 mm
N_AIR = 1.0                # 空气折射率
N_D_F2 = 1.62004           # F2玻璃d光折射率
N_F_F2 = 1.63208           # F2玻璃F光折射率

# Zemax点列图采样配置
NUM_RINGS = 6               # 环带数
NUM_ANGLES_PER_RING = 16    # 单环带光线数

# ===================== 核心光学函数（矢量折射） =====================
def snell_law(k1, n, n1, n2):
    """
    2D矢量形式斯涅尔定律，严格遵循光学公式
    k1: 入射光线单位向量 (dy, dz)
    n: 法线单位向量 (dy, dz)，指向入射介质
    n1: 入射介质折射率
    n2: 出射介质折射率
    return: 折射光线单位向量 k2
    """
    # 计算入射角余弦（保证为正）
    cos_theta1 = -np.dot(k1, n)
    cos_theta1 = np.clip(cos_theta1, 0, 1)  # 数值稳定性
    sin_theta1 = np.sqrt(1 - cos_theta1**2)
    
    # 折射角计算
    sin_theta2 = (n1 / n2) * sin_theta1
    sin_theta2 = np.clip(sin_theta2, 0, 1)  # 避免全反射数值溢出
    cos_theta2 = np.sqrt(1 - sin_theta2**2)
    
    # 正确的矢量斯涅尔定律公式
    k2 = (n1 * k1 + (n1 * cos_theta1 - n2 * cos_theta2) * n) / n2
    return k2 / np.linalg.norm(k2)  # 单位化消除数值误差

def ray_sphere_intersection(y0, z0, k, C, vertex_z):
    """计算光线与球面/平面的交点，严格遵循笛卡尔符号规则"""
    dy, dz = k
    if C == 0:
        # 平面交点计算
        s = (vertex_z - z0) / dz
        y = y0 + dy * s
        z = vertex_z
        return y, z, s
    
    # 球面二次方程求解
    a = dy**2 + dz**2
    b = 2 * (dy * y0 + dz * (z0 - vertex_z - 1/C))
    c = y0**2 + (z0 - vertex_z - 1/C)**2 - (1/C)**2
    
    # 求解并取光线传播方向的最小正根
    delta = b**2 - 4*a*c
    delta = np.clip(delta, 0, None)  # 数值稳定性
    s1 = (-b - np.sqrt(delta)) / (2*a)
    s2 = (-b + np.sqrt(delta)) / (2*a)
    s = s1 if s1 > 1e-8 else s2
    
    y = y0 + dy * s
    z = z0 + dz * s
    return y, z, s

def get_normal(y, z, C, vertex_z, k_incident):
    """自动计算并校正法线方向，保证指向入射介质，且入射角余弦为正"""
    if C == 0:
        # 平面法线固定指向入射侧（Z负方向）
        return np.array([0.0, -1.0])
    else:
        # 球面法线计算
        center_z = vertex_z + 1/C
        n_vec = np.array([y - 0.0, z - center_z])
        n_vec = n_vec / np.linalg.norm(n_vec)
        # 强制法线指向入射介质：与入射光线点积必须<0
        if np.dot(k_incident, n_vec) > 0:
            n_vec = -n_vec
        return n_vec

def trace_single_lens(C1, C2, t_lens, n, BFL, y_list):
    """单透镜系统光线追迹，返回各入射高度对应的像面径向偏移"""
    img_plane_z = t_lens + BFL
    delta_r_list = []
    
    for y0 in y_list:
        # 初始光线：平行于光轴，沿Z正方向
        k1 = np.array([0.0, 1.0])
        
        # 1. 前表面追迹与折射
        y1, z1, s1 = ray_sphere_intersection(y0, 0.0, k1, C1, 0.0)
        n1_vec = get_normal(y1, z1, C1, 0.0, k1)
        k2 = snell_law(k1, n1_vec, N_AIR, n)
        
        # 2. 后表面追迹与折射
        y2, z2, s2 = ray_sphere_intersection(y1, z1, k2, C2, t_lens)
        n2_vec = get_normal(y2, z2, C2, t_lens, k2)
        k3 = snell_law(k2, n2_vec, n, N_AIR)
        
        # 3. 追迹到高斯像面，计算径向偏移
        s_img = (img_plane_z - z2) / k3[1]
        y_img = y2 + k3[0] * s_img
        delta_r_list.append(y_img)
    
    return np.array(delta_r_list)

def trace_split_lens(C1, n, y_list):
    """分离透镜系统光线追迹，返回像面径向偏移与系统参数"""
    Phi_target = 1 / EFL_TARGET
    # 双透镜光焦度分配，以115mm为目标
    phi1 = (n - N_AIR) * C1
    phi2 = (Phi_target - phi1) / (1 - D_GAP * phi1)
    C3 = phi2 / (n - N_AIR)
    
    # 近轴光线追迹计算BFL与像面位置
    y0_parax = 1.0
    u0_parax = 0.0
    u1 = u0_parax - y0_parax * C1 * (n - N_AIR)
    y1 = y0_parax + u1 * T_LENS1 / n
    u2 = u1
    y2 = y1 + u2 * D_GAP / N_AIR
    u3 = u2 - y2 * C3 * (n - N_AIR)
    y3 = y2 + u3 * T_LENS1 / n
    u4 = u3
    BFL_split = -y3 / u4
    img_plane_z = 2*T_LENS1 + D_GAP + BFL_split
    
    # 精确光线追迹
    delta_r_list = []
    for y0 in y_list:
        k = np.array([0.0, 1.0])
        # 第一透镜前表面
        y1, z1, s1 = ray_sphere_intersection(y0, 0.0, k, C1, 0.0)
        n1_vec = get_normal(y1, z1, C1, 0.0, k)
        k2 = snell_law(k, n1_vec, N_AIR, n)
        # 第一透镜后表面
        y2, z2, s2 = ray_sphere_intersection(y1, z1, k2, 0.0, T_LENS1)
        n2_vec = get_normal(y2, z2, 0.0, T_LENS1, k2)
        k3 = snell_law(k2, n2_vec, n, N_AIR)
        # 空气间隔
        s_gap = (T_LENS1 + D_GAP - z2) / k3[1]
        y3 = y2 + k3[0] * s_gap
        z3 = T_LENS1 + D_GAP
        # 第二透镜前表面
        y4, z4, s4 = ray_sphere_intersection(y3, z3, k3, C3, z3)
        n3_vec = get_normal(y4, z4, C3, z3, k3)
        k4 = snell_law(k3, n3_vec, N_AIR, n)
        # 第二透镜后表面
        y5, z5, s5 = ray_sphere_intersection(y4, z4, k4, 0.0, 2*T_LENS1 + D_GAP)
        n4_vec = get_normal(y5, z5, 0.0, 2*T_LENS1 + D_GAP, k4)
        k5 = snell_law(k4, n4_vec, n, N_AIR)
        # 追迹到高斯像面
        s_img = (img_plane_z - z5) / k5[1]
        y_img = y5 + k5[0] * s_img
        delta_r_list.append(y_img)
    
    return np.array(delta_r_list), img_plane_z, C3, BFL_split

def generate_zemax_spot(delta_r_list, ray_heights, img_plane_z, title_suffix="", geo_radius=None, rms_radius=None):
    """生成旋转对称点列图"""
    x_all = []
    y_all = []
    angles = np.linspace(0, 2*np.pi, NUM_ANGLES_PER_RING, endpoint=False)
    
    # 利用旋转对称性生成环形点列
    for delta_r, h in zip(delta_r_list, ray_heights):
        if h < 1e-6:
            x_all.append(0)
            y_all.append(0)
            continue
        delta_r_um = delta_r * 1000
        x = delta_r_um * np.cos(angles)
        y = delta_r_um * np.sin(angles)
        x_all.extend(x)
        y_all.extend(y)
    
    x_all = np.array(x_all)
    y_all = np.array(y_all)
    
    # 优先使用传入的精确GEO/RMS值
    if geo_radius is None:
        geo_radius = np.max(np.sqrt(x_all**2 + y_all**2))
    if rms_radius is None:
        rms_radius = np.sqrt(np.mean(x_all**2 + y_all**2))
    
    # 绘图
    plt.figure(figsize=(8, 8), dpi=100)
    ax = plt.gca()
    ax.scatter(x_all, y_all, marker='x', color='#0000ff', s=12, linewidth=0.8)
    
    # 绘制GEO半径参考圆
    theta_circle = np.linspace(0, 2*np.pi, 100)
    ax.plot(geo_radius*np.cos(theta_circle), geo_radius*np.sin(theta_circle), 
            'r--', linewidth=1.5, label=f'GEO Radius: {geo_radius:.3f} μm')
    
    # 坐标轴与网格设置
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, which='both')
    max_range = geo_radius * 1.1
    ax.set_xlim(-max_range, max_range)
    ax.set_ylim(-max_range, max_range)
    
    # 标题与标注（完全对齐Zemax）
    ax.set_title(f'物面: 0.0000 (度) {title_suffix}', fontsize=18, pad=20)
    ax.set_xlabel('X (μm)', fontsize=12)
    ax.set_ylabel('Y (μm)', fontsize=12)
    plt.figtext(0.5, 0.03, f'像面: {img_plane_z:.3f} mm', ha='center', fontsize=18)
    
    # 左下角参数标注
    info_text = f'RMS Radius: {rms_radius:.3f} μm\nGEO Radius: {geo_radius:.3f} μm'
    plt.figtext(0.12, 0.06, info_text, ha='left', fontsize=10, 
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.9))
    
    ax.legend(loc='upper right', fontsize=10)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(f"results/spot_{plt.gcf().number}.png", dpi=130)
    
    return geo_radius, rms_radius


if __name__ == "__main__":
    ray_heights_sparse = np.linspace(0, R_APERTURE, NUM_RINGS+1)  # 点列图采样
    ray_heights_dense = np.linspace(-R_APERTURE, R_APERTURE, 200)  # 精确GEO计算

    # ===================== 任务1：平凸透镜（C2=0） =====================
    print("="*60)
    print("任务1：平凸透镜（C2=0，凸面朝向入射光）")
    C1_duty1 = 1 / (EFL_TARGET * (N_D_F2 - N_AIR))
    BFL_duty1 = EFL_TARGET - T_LENS / N_D_F2
    img_plane_z1 = T_LENS + BFL_duty1
    print(f"前表面曲率C1: {C1_duty1:.6f} mm⁻¹, 曲率半径R1: {1/C1_duty1:.3f} mm")
    print(f"后焦距BFL: {BFL_duty1:.3f} mm")
    print(f"高斯像面位置: {img_plane_z1:.3f} mm")

    # 精确计算GEO/RMS
    delta_r_dense_duty1 = trace_single_lens(C1_duty1, 0.0, T_LENS, N_D_F2, BFL_duty1, ray_heights_dense)
    geo1 = np.max(np.abs(delta_r_dense_duty1)) * 1000
    rms1 = np.sqrt(np.mean(delta_r_dense_duty1**2)) * 1000

    # 生成点列图
    delta_r_sparse_duty1 = trace_single_lens(C1_duty1, 0.0, T_LENS, N_D_F2, BFL_duty1, ray_heights_sparse)
    geo1, rms1 = generate_zemax_spot(delta_r_sparse_duty1, ray_heights_sparse, img_plane_z1, 
                                       title_suffix="(d-line 平凸透镜)", geo_radius=geo1, rms_radius=rms1)

    print(f"GEO几何半径: {geo1:.3f} μm")
    print(f"RMS半径: {rms1:.3f} μm")

    # ===================== 任务2：反向凸平透镜（C1=0） =====================
    print("="*60)
    print("任务2：反向凸平透镜（C1=0，平面朝向入射光）")
    C2_duty2 = -1 / (EFL_TARGET * (N_D_F2 - N_AIR))
    BFL_duty2 = EFL_TARGET
    img_plane_z2 = T_LENS + BFL_duty2
    print(f"后表面曲率C2: {C2_duty2:.6f} mm⁻¹, 曲率半径R2: {1/C2_duty2:.3f} mm")
    print(f"后焦距BFL: {BFL_duty2:.3f} mm")
    print(f"高斯像面位置: {img_plane_z2:.3f} mm")

    delta_r_duty2 = trace_single_lens(0.0, C2_duty2, T_LENS, N_D_F2, BFL_duty2, ray_heights_sparse)
    geo2, rms2 = generate_zemax_spot(delta_r_duty2, ray_heights_sparse, img_plane_z2, title_suffix="(d-line 凸平透镜)")
    print(f"GEO几何半径: {geo2:.3f} μm")
    print(f"RMS半径: {rms2:.3f} μm")

    # ===================== 任务3：凸平透镜F光照明 =====================
    print("="*60)
    print("任务3：反向凸平透镜（F光照明）")
    C2_duty3 = C2_duty2
    EFL_duty3 = -1 / (C2_duty3 * (N_F_F2 - N_AIR))
    BFL_duty3 = EFL_duty3
    img_plane_z3 = T_LENS + BFL_duty3
    print(f"F光下有效焦距EFL: {EFL_duty3:.3f} mm")
    print(f"后焦距BFL: {BFL_duty3:.3f} mm")
    print(f"高斯像面位置: {img_plane_z3:.3f} mm")
    print(f"相对d光轴向焦移: {EFL_duty3 - EFL_TARGET:.3f} mm")

    delta_r_duty3 = trace_single_lens(0.0, C2_duty3, T_LENS, N_F_F2, BFL_duty3, ray_heights_sparse)
    geo3, rms3 = generate_zemax_spot(delta_r_duty3, ray_heights_sparse, img_plane_z3, title_suffix="(F-line 凸平透镜)")
    print(f"GEO几何半径: {geo3:.3f} μm")
    print(f"RMS半径: {rms3:.3f} μm")

    # ===================== 任务4：分离透镜优化 =====================
    print("="*60)
    print("任务4：分离透镜优化（最小化GEO半径）")
    # 遍历搜索最优C1
    C1_range = np.linspace(0.006, 0.0075, 800)
    geo_list = []
    for C1 in C1_range:
        delta_r, _, _, _ = trace_split_lens(C1, N_D_F2, ray_heights_dense)
        geo = np.max(np.abs(delta_r)) * 1000
        geo_list.append(geo)

    # 提取最优参数
    opt_idx = np.argmin(geo_list)
    C1_opt = C1_range[opt_idx]
    delta_r_opt, img_plane_z4, C3_opt, BFL_opt = trace_split_lens(C1_opt, N_D_F2, ray_heights_sparse)
    delta_r_opt_dense, _, _, _ = trace_split_lens(C1_opt, N_D_F2, ray_heights_dense)
    geo4 = np.max(np.abs(delta_r_opt_dense)) * 1000
    rms4 = np.sqrt(np.mean(delta_r_opt_dense**2)) * 1000

    print(f"最优第一透镜曲率C1: {C1_opt:.6f} mm⁻¹, 曲率半径R1: {1/C1_opt:.3f} mm")
    print(f"最优第二透镜曲率C3: {C3_opt:.6f} mm⁻¹, 曲率半径R3: {1/C3_opt:.3f} mm")
    print(f"后焦距BFL: {BFL_opt:.3f} mm")
    print(f"高斯像面位置: {img_plane_z4:.3f} mm")

    geo4, rms4 = generate_zemax_spot(delta_r_opt, ray_heights_sparse, img_plane_z4, 
                                       title_suffix="(d-line 优化分离透镜)", geo_radius=geo4, rms_radius=rms4)
    print(f"优化后d光GEO几何半径: {geo4:.3f} μm")
    print(f"优化后d光RMS半径: {rms4:.3f} μm")

    # F光下性能
    delta_r_F, img_plane_z4_F, _, _ = trace_split_lens(C1_opt, N_F_F2, ray_heights_sparse)
    delta_r_F_dense, _, _, _ = trace_split_lens(C1_opt, N_F_F2, ray_heights_dense)
    geo4_F = np.max(np.abs(delta_r_F_dense)) * 1000
    rms4_F = np.sqrt(np.mean(delta_r_F_dense**2)) * 1000

    geo4_F, rms4_F = generate_zemax_spot(delta_r_F, ray_heights_sparse, img_plane_z4_F, 
                                           title_suffix="(F-line 优化分离透镜)", geo_radius=geo4_F, rms_radius=rms4_F)
    print(f"重新分配曲率后F光GEO几何半径: {geo4_F:.3f} μm")
    print("="*60)
