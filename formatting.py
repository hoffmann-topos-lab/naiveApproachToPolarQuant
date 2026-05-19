from __future__ import annotations
import math
import numpy as np


def format_bytes(n: int) -> str:
    """Converte um número de bytes em string legível (B, KB, MB, GB, TB)."""
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(n)
    for unit in units:
        if x < 1024.0 or unit == units[-1]:
            return f"{x:.2f} {unit}"
        x /= 1024.0
    return f"{n} B"


def print_compression_report(original_bytes: int, compressed_bytes: int) -> None:
    """Imprime um relatório de compressão com taxa, fator e percentual de redução."""
    ratio = compressed_bytes / original_bytes
    gain = original_bytes / compressed_bytes if compressed_bytes > 0 else float("inf")
    reduction = (1.0 - ratio) * 100.0

    print("=== COMPRESSÃO ===")
    print(f"Tamanho original    : {original_bytes} bytes ({format_bytes(original_bytes)})")
    print(f"Tamanho comprimido  : {compressed_bytes} bytes ({format_bytes(compressed_bytes)})")
    print(f"Taxa final          : {ratio:.6f}")
    print(f"Fator compressão    : {gain:.6f}x")
    print(f"Redução             : {reduction:.2f}%")
    print()


def print_reconstruction_report(x: np.ndarray, x_hat: np.ndarray) -> None:
    """Imprime métricas de erro da reconstrução: MSE, RMSE, MSE relativo e erro absoluto máximo."""
    mse = float(np.mean((x - x_hat) ** 2))
    rmse = math.sqrt(mse)
    rel_mse = mse / (float(np.mean(x ** 2)) + 1e-12)
    max_abs = float(np.max(np.abs(x - x_hat)))

    print("=== RECONSTRUÇÃO ===")
    print(f"MSE                 : {mse:.10f}")
    print(f"RMSE                : {rmse:.10f}")
    print(f"MSE relativo        : {rel_mse:.10f}")
    print(f"Erro absoluto máx.  : {max_abs:.10f}")
    print()
