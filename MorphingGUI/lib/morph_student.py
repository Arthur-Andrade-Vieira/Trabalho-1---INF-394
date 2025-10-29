import numpy as np
from .morph_core import indices_delaunay  # os alunos podem reutilizar

# ------------------------- Funções a implementar pelos estudantes -------------------------

def pontos_medios(pA, pB):
    return (pA + pB) * 0.5

def indices_pontos_medios(pA, pB):
    mid_points = pontos_medios(pA, pB)
    return indices_delaunay(mid_points)

# Interpoladoras
def linear(t, a=1.0, b=0.0):
    return a * t + b

def sigmoide(t, k):
    x_t = k * (t - 0.5)
    s_t = 1.0 / (1.0 + np.exp(-x_t))

    x_0 = k * (0.0 - 0.5)
    s_0 = 1.0 / (1.0 + np.exp(-x_0))

    x_1 = k * (1.0 - 0.5)
    s_1 = 1.0 / (1.0 + np.exp(-x_1))

    if abs(s_1 - s_0) < 1e-9:
        return t 

    return (s_t - s_0) / (s_1 - s_0)

def dummy(t):
    return 0.5

# Geometria / warping por triângulos
def _det3(a, b, c):
    return a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])

def _transf_baricentrica(pt, tri):
    v1, v2, v3 = tri[0], tri[1], tri[2]

    area_total = _det3(v1, v2, v3)

    if abs(area_total) < 1e-9:  
        return -1.0, -1.0, -1.0
    
    inv_area = 1.0 / area_total
    w1 = _det3(pt, v2, v3) * inv_area
    w2 = _det3(v1, pt, v3) * inv_area
    w3 = 1.0 - w1 - w2

    return w1, w2, w3

def _check_bari(w1, w2, w3, eps=1e-6):
    return (w1 >= -eps) and (w2 >= -eps) and (w3 >= -eps)

def _tri_bbox(tri, W, H):
    xmin_f = np.min(tri[:, 0])
    xmax_f = np.max(tri[:, 0])
    ymin_f = np.min(tri[:, 1])
    ymax_f = np.max(tri[:, 1])

    xmin = int(np.floor(xmin_f))
    xmax = int(np.ceil(xmax_f))
    ymin = int(np.floor(ymin_f))
    ymax = int(np.ceil(ymax_f))

    xmin_c = max(0, xmin)
    xmax_c = min(W - 1, xmax)
    ymin_c = max(0, ymin)
    ymax_c = min(H - 1, ymax)

    return xmin_c, xmax_c, ymin_c, ymax_c

def _amostra_bilinear(img_float, x, y):
    H, W = img_float.shape[:2]

    x_floor = int(x)
    y_floor = int(y)
    x_ceil = x_floor + 1
    y_ceil = y_floor + 1

    dx = x - x_floor
    dy = y - y_floor

    x_f_c = np.clip(x_floor, 0, W - 1)
    x_c_c = np.clip(x_ceil,  0, W - 1)
    y_f_c = np.clip(y_floor, 0, H - 1)
    y_c_c = np.clip(y_ceil,  0, H - 1)

    p00 = img_float[y_f_c, x_f_c, :]
    p10 = img_float[y_f_c, x_c_c, :]
    p01 = img_float[y_c_c, x_f_c, :]
    p11 = img_float[y_c_c, x_c_c, :]

    top_inter = (1.0 - dx) * p00 + dx * p10
    bot_inter = (1.0 - dx) * p01 + dx * p11

    final_color = (1.0 - dy) * top_inter + dy * bot_inter
    
    return final_color

def gera_frame(A, B, pA, pB, triangles, alfa, beta):
    H, W = A.shape[:2]
    frame_out = np.zeros_like(A)

    p_dst = (1.0 - alfa) * pA + alfa * pB

    for tri_indices in triangles:
        tri_A = pA[tri_indices]
        tri_B = pB[tri_indices]
        tri_dst = p_dst[tri_indices]

        xmin, xmax, ymin, ymax = _tri_bbox(tri_dst, W, H)

        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                pt_dst_pixel = np.array([x, y], dtype=np.float32)

                w1, w2, w3 = _transf_baricentrica(pt_dst_pixel, tri_dst)

                if _check_bari(w1, w2, w3):
                    pt_A_x = w1 * tri_A[0, 0] + w2 * tri_A[1, 0] + w3 * tri_A[2, 0]
                    pt_A_y = w1 * tri_A[0, 1] + w2 * tri_A[1, 1] + w3 * tri_A[2, 1]
                    
                    pt_B_x = w1 * tri_B[0, 0] + w2 * tri_B[1, 0] + w3 * tri_B[2, 0]
                    pt_B_y = w1 * tri_B[0, 1] + w2 * tri_B[1, 1] + w3 * tri_B[2, 1]

                    color_A = _amostra_bilinear(A, pt_A_x, pt_A_y)
                    color_B = _amostra_bilinear(B, pt_B_x, pt_B_y)

                    color_final = (1.0 - beta) * color_A + beta * color_B

                    frame_out[y, x, :] = color_final
    
    return frame_out