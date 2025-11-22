import taichi as ti
import torch
import numpy as np
import time
import matplotlib.pyplot as plt

# ==========================================
# 0. CONFIGURATION
# ==========================================
RES_X, RES_Y = 800, 600
SAMPLES = 4
MAX_DEPTH = 3 

# Scene 1 (Simple)
S1_SPHERE_C = [0.0, 0.0, -1.0]
S1_SPHERE_R = 0.5

# Scene 2 (Complex)
S2_ORANGE_C = [1.2, 0.0, -2.0]
S2_MIRROR_C = [-1.2, 0.0, -2.0]
S2_FLOOR_C  = [0.0, -101.0, -2.0]
S2_SPHERE_R = 1.0
S2_FLOOR_R  = 100.0

# Shared Geometry (Fix for NameErrors)
FLOOR_C = S2_FLOOR_C
FLOOR_R = S2_FLOOR_R

# Colors (Fix for NameErrors)
COL_ORANGE = [1.0, 0.6, 0.2]
COL_MIRROR = [0.9, 0.9, 0.9]
COL_FLOOR  = [0.8, 0.8, 0.8]
COL_SKY_1  = [1.0, 1.0, 1.0] 
COL_SKY_2  = [0.5, 0.7, 1.0]

# ==========================================
# 1. TAICHI SETUP (GPU)
# ==========================================
ti.init(arch=ti.cuda)

# Field for AoS (Array of Structures)
pixels_aos = ti.Vector.field(3, dtype=float, shape=(RES_X, RES_Y))

# Fields for SoA (Structure of Arrays)
pixel_r = ti.field(float, shape=(RES_X, RES_Y))
pixel_g = ti.field(float, shape=(RES_X, RES_Y))
pixel_b = ti.field(float, shape=(RES_X, RES_Y))

@ti.func
def ray_sphere_intersect(ro, rd, center, radius):
    oc = ro - center
    a = rd.dot(rd)
    b = 2.0 * oc.dot(rd)
    c = oc.dot(oc) - radius * radius
    disc = b * b - 4 * a * c
    t = -1.0
    if disc > 0: t = (-b - ti.sqrt(disc)) / (2.0 * a)
    return t

@ti.func
def random_in_unit_sphere():
    p = ti.Vector([0.0, 0.0, 0.0])
    while True:
        p = 2.0 * ti.Vector([ti.random(), ti.random(), ti.random()]) - ti.Vector([1.0, 1.0, 1.0])
        if p.norm_sqr() < 1.0: break
    return p

@ti.func
def reflect(v, n):
    return v - 2.0 * v.dot(n) * n

# ==========================================
# 2. SCENE 1 KERNELS (SIMPLE)
# ==========================================
@ti.kernel
def render_s1_aos():
    for i, j in pixels_aos:
        col = ti.Vector([0.0, 0.0, 0.0])
        for s in range(SAMPLES):
            u = (i + ti.random()) / RES_X * 2 - 1
            v = (j + ti.random()) / RES_Y * 2 - 1
            u *= RES_X / RES_Y
            
            ro = ti.Vector([0.0, 0.0, 0.0])
            rd = ti.Vector([u, v, -1.4]).normalized()
            thru = ti.Vector([1.0, 1.0, 1.0])
            
            for depth in range(MAX_DEPTH):
                t_sph = ray_sphere_intersect(ro, rd, ti.Vector(S1_SPHERE_C), S1_SPHERE_R)
                t_flr = ray_sphere_intersect(ro, rd, ti.Vector(FLOOR_C), FLOOR_R)
                
                t_min = 1e9
                mat = 0 
                if t_sph > 0.001 and t_sph < t_min: t_min, mat = t_sph, 1
                if t_flr > 0.001 and t_flr < t_min: t_min, mat = t_flr, 2
                
                if mat > 0:
                    p = ro + t_min * rd
                    n = ti.Vector([0.0, 0.0, 0.0])
                    if mat == 1:
                        n = (p - ti.Vector(S1_SPHERE_C)).normalized()
                        thru *= ti.Vector(COL_ORANGE)
                    elif mat == 2:
                        n = (p - ti.Vector(FLOOR_C)).normalized()
                        thru *= ti.Vector(COL_FLOOR)
                    
                    rd = (p + n + random_in_unit_sphere() - p).normalized()
                    ro = p + rd * 0.001
                else:
                    t_sky = 0.5 * (rd.normalized().y + 1.0)
                    sky = (1.0 - t_sky) * ti.Vector(COL_SKY_1) + t_sky * ti.Vector(COL_SKY_2)
                    col += thru * sky
                    break
        pixels_aos[i, j] = col / SAMPLES

@ti.kernel
def render_s1_soa():
    for i, j in pixel_r:
        col = ti.Vector([0.0, 0.0, 0.0])
        for s in range(SAMPLES):
            u = (i + ti.random()) / RES_X * 2 - 1
            v = (j + ti.random()) / RES_Y * 2 - 1
            u *= RES_X / RES_Y
            
            ro = ti.Vector([0.0, 0.0, 0.0])
            rd = ti.Vector([u, v, -1.4]).normalized()
            thru = ti.Vector([1.0, 1.0, 1.0])
            
            for depth in range(MAX_DEPTH):
                t_sph = ray_sphere_intersect(ro, rd, ti.Vector(S1_SPHERE_C), S1_SPHERE_R)
                t_flr = ray_sphere_intersect(ro, rd, ti.Vector(FLOOR_C), FLOOR_R)
                
                t_min = 1e9
                mat = 0 
                if t_sph > 0.001 and t_sph < t_min: t_min, mat = t_sph, 1
                if t_flr > 0.001 and t_flr < t_min: t_min, mat = t_flr, 2
                
                if mat > 0:
                    p = ro + t_min * rd
                    n = ti.Vector([0.0, 0.0, 0.0])
                    if mat == 1:
                        n = (p - ti.Vector(S1_SPHERE_C)).normalized()
                        thru *= ti.Vector(COL_ORANGE)
                    elif mat == 2:
                        n = (p - ti.Vector(FLOOR_C)).normalized()
                        thru *= ti.Vector(COL_FLOOR)
                    
                    rd = (p + n + random_in_unit_sphere() - p).normalized()
                    ro = p + rd * 0.001
                else:
                    t_sky = 0.5 * (rd.normalized().y + 1.0)
                    sky = (1.0 - t_sky) * ti.Vector(COL_SKY_1) + t_sky * ti.Vector(COL_SKY_2)
                    col += thru * sky
                    break
        pixel_r[i, j] = col[0] / SAMPLES
        pixel_g[i, j] = col[1] / SAMPLES
        pixel_b[i, j] = col[2] / SAMPLES

# ==========================================
# 3. SCENE 2 KERNELS (COMPLEX)
# ==========================================
@ti.kernel
def render_s2_aos():
    for i, j in pixels_aos:
        col = ti.Vector([0.0, 0.0, 0.0])
        for s in range(SAMPLES):
            u = (i + ti.random()) / RES_X * 2 - 1
            v = (j + ti.random()) / RES_Y * 2 - 1
            u *= RES_X / RES_Y
            ro = ti.Vector([0.0, 0.0, 1.0])
            rd = ti.Vector([u, v, -2.0]).normalized()
            thru = ti.Vector([1.0, 1.0, 1.0])
            
            for depth in range(MAX_DEPTH):
                t1 = ray_sphere_intersect(ro, rd, ti.Vector(S2_ORANGE_C), S2_SPHERE_R)
                t2 = ray_sphere_intersect(ro, rd, ti.Vector(S2_MIRROR_C), S2_SPHERE_R)
                t3 = ray_sphere_intersect(ro, rd, ti.Vector(S2_FLOOR_C), S2_FLOOR_R)
                
                t_min, mat = 1e9, 0
                if t1>0.001 and t1<t_min: t_min, mat = t1, 1
                if t2>0.001 and t2<t_min: t_min, mat = t2, 2
                if t3>0.001 and t3<t_min: t_min, mat = t3, 3
                
                if mat > 0:
                    p = ro + t_min * rd
                    n = ti.Vector([0.0,0.0,0.0])
                    if mat == 1:
                        n = (p - ti.Vector(S2_ORANGE_C)).normalized()
                        thru *= ti.Vector(COL_ORANGE)
                        rd = (p + n + random_in_unit_sphere() - p).normalized()
                    elif mat == 2:
                        n = (p - ti.Vector(S2_MIRROR_C)).normalized()
                        thru *= ti.Vector(COL_MIRROR)
                        rd = reflect(rd, n)
                    elif mat == 3:
                        n = (p - ti.Vector(S2_FLOOR_C)).normalized()
                        thru *= ti.Vector(COL_FLOOR)
                        rd = (p + n + random_in_unit_sphere() - p).normalized()
                    ro = p + rd * 0.001
                else:
                    t_sky = 0.5 * (rd.normalized().y + 1.0)
                    sky = (1.0-t_sky)*ti.Vector(COL_SKY_1) + t_sky*ti.Vector(COL_SKY_2)
                    col += thru * sky
                    break
        pixels_aos[i, j] = col / SAMPLES

@ti.kernel
def render_s2_soa():
    for i, j in pixel_r:
        col = ti.Vector([0.0, 0.0, 0.0])
        for s in range(SAMPLES):
            u = (i + ti.random()) / RES_X * 2 - 1
            v = (j + ti.random()) / RES_Y * 2 - 1
            u *= RES_X / RES_Y
            ro = ti.Vector([0.0, 0.0, 1.0])
            rd = ti.Vector([u, v, -2.0]).normalized()
            thru = ti.Vector([1.0, 1.0, 1.0])
            
            for depth in range(MAX_DEPTH):
                t1 = ray_sphere_intersect(ro, rd, ti.Vector(S2_ORANGE_C), S2_SPHERE_R)
                t2 = ray_sphere_intersect(ro, rd, ti.Vector(S2_MIRROR_C), S2_SPHERE_R)
                t3 = ray_sphere_intersect(ro, rd, ti.Vector(S2_FLOOR_C), S2_FLOOR_R)
                
                t_min, mat = 1e9, 0
                if t1>0.001 and t1<t_min: t_min, mat = t1, 1
                if t2>0.001 and t2<t_min: t_min, mat = t2, 2
                if t3>0.001 and t3<t_min: t_min, mat = t3, 3
                
                if mat > 0:
                    p = ro + t_min * rd
                    n = ti.Vector([0.0,0.0,0.0])
                    if mat == 1:
                        n = (p - ti.Vector(S2_ORANGE_C)).normalized()
                        thru *= ti.Vector(COL_ORANGE)
                        rd = (p + n + random_in_unit_sphere() - p).normalized()
                    elif mat == 2:
                        n = (p - ti.Vector(S2_MIRROR_C)).normalized()
                        thru *= ti.Vector(COL_MIRROR)
                        rd = reflect(rd, n)
                    elif mat == 3:
                        n = (p - ti.Vector(S2_FLOOR_C)).normalized()
                        thru *= ti.Vector(COL_FLOOR)
                        rd = (p + n + random_in_unit_sphere() - p).normalized()
                    ro = p + rd * 0.001
                else:
                    t_sky = 0.5 * (rd.normalized().y + 1.0)
                    sky = (1.0-t_sky)*ti.Vector(COL_SKY_1) + t_sky*ti.Vector(COL_SKY_2)
                    col += thru * sky
                    break
        pixel_r[i, j] = col[0] / SAMPLES
        pixel_g[i, j] = col[1] / SAMPLES
        pixel_b[i, j] = col[2] / SAMPLES

# ==========================================
# 4. PYTORCH ENGINE (CPU)
# ==========================================
def render_pytorch(scene_id):
    device = torch.device("cpu")
    # Setup Camera Rays
    x = torch.linspace(-1, 1, RES_X, device=device) * (RES_X/RES_Y)
    y = torch.linspace(-1, 1, RES_Y, device=device)
    xv, yv = torch.meshgrid(x, y, indexing='xy')
    
    if scene_id == 1:
        origins = torch.zeros((RES_X * RES_Y, 3), device=device)
        dirs = torch.stack([xv, yv, torch.full_like(xv, -1.4)], -1).reshape(-1,3)
    else:
        origins = torch.tensor([0.,0.,1.], device=device).expand(RES_X*RES_Y, 3).clone()
        dirs = torch.stack([xv, yv, torch.full_like(xv, -2.0)], -1).reshape(-1,3)
    
    dirs = dirs / torch.norm(dirs, dim=-1, keepdim=True)
    final_col = torch.zeros_like(origins)

    for s in range(SAMPLES):
        curr_org = origins.clone()
        curr_dir = dirs.clone()
        curr_thru = torch.ones_like(curr_org)
        mask = torch.ones(RES_X*RES_Y, dtype=torch.bool, device=device)
        
        for d in range(MAX_DEPTH):
            if not mask.any(): break
            
            def get_t(ro, rd, c, r):
                oc = ro - c
                b = 2.0 * (rd * oc).sum(-1)
                c_val = (oc**2).sum(-1) - r**2
                disc = b**2 - 4*c_val
                hit = disc > 0
                t = torch.where(hit, (-b - torch.sqrt(torch.relu(disc)))/2.0, torch.tensor(1e9))
                return t
            
            t_min = torch.tensor(1e9, device=device).expand(mask.sum())
            mat = torch.zeros(mask.sum(), dtype=torch.int, device=device)
            ro, rd = curr_org[mask], curr_dir[mask]
            
            if scene_id == 1:
                t1 = get_t(ro, rd, torch.tensor(S1_SPHERE_C), S1_SPHERE_R)
                t2 = get_t(ro, rd, torch.tensor(FLOOR_C), FLOOR_R)
                hit1 = (t1 > 0.001); hit2 = (t2 > 0.001)
                t_min = torch.where(hit1, t1, t_min); mat[hit1] = 1
                better2 = hit2 & (t2 < t_min); t_min = torch.where(better2, t2, t_min); mat[better2] = 3
            else:
                t1 = get_t(ro, rd, torch.tensor(S2_ORANGE_C), S2_SPHERE_R)
                t2 = get_t(ro, rd, torch.tensor(S2_MIRROR_C), S2_SPHERE_R)
                t3 = get_t(ro, rd, torch.tensor(S2_FLOOR_C), S2_FLOOR_R)
                hits1 = (t1 > 0.001); hits2 = (t2 > 0.001); hits3 = (t3 > 0.001)
                t_min = torch.where(hits1, t1, t_min); mat[hits1] = 1
                better2 = hits2 & (t2 < t_min); t_min = torch.where(better2, t2, t_min); mat[better2] = 2
                better3 = hits3 & (t3 < t_min); t_min = torch.where(better3, t3, t_min); mat[better3] = 3

            has_hit = mat > 0
            if has_hit.any():
                hit_idx = torch.nonzero(mask).flatten()[has_hit]
                p = ro[has_hit] + t_min[has_hit].unsqueeze(1) * rd[has_hit]
                m_vals = mat[has_hit]
                
                # Material 1: Orange
                is_1 = m_vals == 1
                if is_1.any():
                    idx = hit_idx[is_1]
                    c = torch.tensor(S1_SPHERE_C if scene_id==1 else S2_ORANGE_C)
                    n = (p[is_1] - c); n = n/torch.norm(n,dim=-1,keepdim=True)
                    curr_thru[idx] *= torch.tensor(COL_ORANGE)
                    rand = torch.randn_like(n); rand/=torch.norm(rand,dim=-1,keepdim=True)
                    curr_dir[idx] = (n+rand); curr_dir[idx]/=torch.norm(curr_dir[idx],dim=-1,keepdim=True)
                    curr_org[idx] = p[is_1] + curr_dir[idx]*0.001

                # Material 2: Mirror (Scene 2 only)
                is_2 = m_vals == 2
                if is_2.any():
                    idx = hit_idx[is_2]
                    n = (p[is_2] - torch.tensor(S2_MIRROR_C)); n = n/torch.norm(n,dim=-1,keepdim=True)
                    curr_thru[idx] *= torch.tensor(COL_MIRROR)
                    d = curr_dir[idx]
                    curr_dir[idx] = d - 2*(d*n).sum(-1,keepdim=True)*n
                    curr_org[idx] = p[is_2] + curr_dir[idx]*0.001

                # Material 3: Floor (Both Scenes)
                is_3 = m_vals == 3
                if is_3.any():
                    idx = hit_idx[is_3]
                    n = (p[is_3] - torch.tensor(FLOOR_C if scene_id==1 else S2_FLOOR_C))
                    n = n/torch.norm(n,dim=-1,keepdim=True)
                    curr_thru[idx] *= torch.tensor(COL_FLOOR)
                    rand = torch.randn_like(n); rand/=torch.norm(rand,dim=-1,keepdim=True)
                    curr_dir[idx] = (n+rand); curr_dir[idx]/=torch.norm(curr_dir[idx],dim=-1,keepdim=True)
                    curr_org[idx] = p[is_3] + curr_dir[idx]*0.001

            miss = ~has_hit
            if miss.any():
                idx = torch.nonzero(mask).flatten()[miss]
                d = rd[miss]
                t_sky = 0.5 * (d[:,1]+1.0).unsqueeze(1)
                sky = (1.0-t_sky)*torch.tensor(COL_SKY_1) + t_sky*torch.tensor(COL_SKY_2)
                final_col[idx] += curr_thru[idx] * sky
                mask[idx] = False

    return final_col.reshape(RES_Y, RES_X, 3).flip(0).cpu().numpy()

# ==========================================
# 5. EXECUTION & UTILS
# ==========================================
def save_taichi(field_obj, name, is_soa=False):
    if is_soa:
        r = pixel_r.to_numpy()
        g = pixel_g.to_numpy()
        b = pixel_b.to_numpy()
        img = np.stack([r, g, b], axis=-1)
    else:
        img = field_obj.to_numpy()
    img = img.transpose(1, 0, 2)[::-1, :, :]
    plt.imsave(name, np.clip(img, 0, 1))

def benchmark(kernel, name, n_iter=1000):
    kernel() # Warmup
    ti.sync()
    t0 = time.time()
    for _ in range(n_iter):
        kernel()
        ti.sync()
    t = (time.time() - t0) / n_iter
    fps = 1.0 / t
    print(f"{name:<20} | {t*1000:.3f} ms | {fps:.2f} FPS")
    return fps

if __name__ == "__main__":
    print(f"--- MASTER BENCHMARK ---")
    
    # --- SCENE 1 ---
    print("\n[SCENE 1: SIMPLE (Memory Bound Check)]")
    t0 = time.time(); img_pt = render_pytorch(1); t_pt = time.time()-t0
    print(f"{'PyTorch (CPU)':<20} | {t_pt:.3f} s  | {(1.0/t_pt):.4f} FPS")
    plt.imsave("S1_pytorch.png", np.clip(img_pt, 0, 1))
    
    s1_aos = benchmark(render_s1_aos, "Taichi AoS")
    save_taichi(pixels_aos, "S1_aos.png", False)
    
    s1_soa = benchmark(render_s1_soa, "Taichi SoA")
    save_taichi(None, "S1_soa.png", True)
    
    # --- SCENE 2 ---
    print("\n[SCENE 2: COMPLEX (Compute Bound Check)]")
    t0 = time.time(); img_pt = render_pytorch(2); t_pt = time.time()-t0
    print(f"{'PyTorch (CPU)':<20} | {t_pt:.3f} s  | {(1.0/t_pt):.4f} FPS")
    plt.imsave("S2_pytorch.png", np.clip(img_pt, 0, 1))
    
    s2_aos = benchmark(render_s2_aos, "Taichi AoS")
    save_taichi(pixels_aos, "S2_aos.png", False)
    
    s2_soa = benchmark(render_s2_soa, "Taichi SoA")
    save_taichi(None, "S2_soa.png", True)
    
    print("\n--- RESULTS SUMMARY ---")
    print(f"Scene 1 SoA Impact: {((s1_soa/s1_aos)-1)*100:.2f}%")
    print(f"Scene 2 SoA Impact: {((s2_soa/s2_aos)-1)*100:.2f}%")