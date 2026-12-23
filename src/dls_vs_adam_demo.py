"""
DLS (Damped Least Squares, Levenberg-Marquardt) vs. Adam 최적화 수렴 비교 데모

광학 설계의 좁고 깊은 협곡(Narrow Valley) 지형을 모사한 2D Rosenbrock 함수에서
1차 미분 기반 Adam과 근사 2차 미분 기반 DLS의 수렴 경로와 속도를 비교합니다.
"""

import numpy as np
import matplotlib.pyplot as plt


def residuals(x, a=1.0, b=100.0):
    """Rosenbrock 잔차 벡터 f(x): 목적함수 Phi(x) = 0.5 * ||f(x)||^2"""
    f1 = a - x[0]
    f2 = np.sqrt(b) * (x[1] - x[0] ** 2)
    return np.array([f1, f2], dtype=float)


def jacobian(x, a=1.0, b=100.0):
    """잔차 벡터 f(x)의 야코비안 행렬 J"""
    return np.array([
        [-1.0, 0.0],
        [-2.0 * np.sqrt(b) * x[0], np.sqrt(b)],
    ], dtype=float)


def merit_function(x):
    r = residuals(x)
    return 0.5 * np.dot(r, r)


def optimize_dls(x0, max_iter=100, tol=1e-10, lambda_0=1e-2):
    """CODE V 스타일 DLS (Levenberg-Marquardt 변형) 최적화"""
    x = np.array(x0, dtype=float)
    lam = lambda_0
    path = [x.copy()]

    for _ in range(max_iter):
        f_val = residuals(x)
        J = jacobian(x)
        H_approx = J.T @ J
        grad = J.T @ f_val

        if np.linalg.norm(grad) < tol:
            break

        # Damping (Trust-Region 역할)
        damping = lam * np.diag(np.diag(H_approx) + 1e-12)
        delta_x = np.linalg.solve(H_approx + damping, -grad)

        x_new = x + delta_x
        if merit_function(x_new) < merit_function(x):
            x = x_new
            lam = max(lam * 0.1, 1e-7)  # 수렴 가속 (Gauss-Newton 모드)
            path.append(x.copy())
        else:
            lam = min(lam * 10.0, 1e7)  # 보수적 스텝 (Gradient Descent 모드)

    return np.array(path)


def optimize_adam(x0, max_iter=3000, lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8):
    """딥러닝 표준 Adam Optimizer"""
    x = np.array(x0, dtype=float)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    path = [x.copy()]

    for t in range(1, max_iter + 1):
        f_val = residuals(x)
        J = jacobian(x)
        grad = J.T @ f_val

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad ** 2)

        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)

        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(x.copy())

        if np.linalg.norm(grad) < 1e-6:
            break

    return np.array(path)


def plot_comparison(dls_path, adam_path):
    x1 = np.linspace(-1.5, 1.5, 300)
    x2 = np.linspace(-0.5, 2.5, 300)
    X1, X2 = np.meshgrid(x1, x2)
    Z = 0.5 * ((1.0 - X1) ** 2 + 100.0 * (X2 - X1 ** 2) ** 2)

    plt.figure(figsize=(10, 6))
    levels = np.logspace(-1, 3.5, 25)
    plt.contour(X1, X2, Z, levels=levels, cmap="Blues", alpha=0.7)

    plt.plot(adam_path[:, 0], adam_path[:, 1], color="#f97316", linewidth=1.8, label=f"Adam ({len(adam_path)-1} steps)")
    plt.plot(dls_path[:, 0], dls_path[:, 1], "o-", color="#0284c7", linewidth=2.2, markersize=4, label=f"DLS ({len(dls_path)-1} steps)")

    plt.scatter([1.0], [1.0], color="#dc2626", s=120, marker="*", zorder=5, label="Global Optimum (1, 1)")
    plt.scatter([dls_path[0, 0]], [dls_path[0, 1]], color="#111827", s=60, zorder=5, label="Start (-1.2, 1.0)")

    plt.title("DLS (CODE V Style) vs. Adam on Narrow Valley (Rosenbrock Function)")
    plt.xlabel("x1 (e.g., Lens Curvature)")
    plt.ylabel("x2 (e.g., Air Thickness)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig("dls_vs_adam_comparison.png", dpi=150)
    print("Saved plot to dls_vs_adam_comparison.png")


if __name__ == "__main__":
    start_point = [-1.2, 1.0]

    dls_path = optimize_dls(start_point)
    adam_path = optimize_adam(start_point)

    print(f"DLS  final: {dls_path[-1]}, Merit: {merit_function(dls_path[-1]):.3e}, Steps: {len(dls_path)-1}")
    print(f"Adam final: {adam_path[-1]}, Merit: {merit_function(adam_path[-1]):.3e}, Steps: {len(adam_path)-1}")

    plot_comparison(dls_path, adam_path)
